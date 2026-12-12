"""本机 llama.cpp 服务的一次性检查（转换完、第一次启动服务后跑一次，约 1 分钟；服务要开着）：
  & D:\\venvs\\ft\\Scripts\\python.exe -m agent.check_llama --tok D:\\models\\foodmind-s2
查三件事：
  1. 词表一致：取 20 段真实训练对话（中文、工具调用、工具结果、特殊标记都有），
     本地分词器切出的字元编号 == 服务 /tokenize 切出的编号。一致 = 服务里的模型和本地分词器用的是同一套编号
     （客户端直接把本地切好的编号发给服务，这一条成立，模型读到的就和训练时一模一样）
  2. 服务接受“直接发字元编号”：发一段真实对话的编号，能正常生成（顺便看一眼开头写了什么）
  3. 服务的上下文上限（/props 的 n_ctx）：不小于 16384（评测时的设置）
全部通过，最后一行打印“全部通过”。"""
import argparse, json, sys, urllib.request


def _req(url, path, body=None, timeout=120):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def server_ids(url, text):
    """服务切出的编号（特殊标记按特殊标记切，不额外加开头标记）。"""
    out = _req(url, "/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]
    return [t["id"] if isinstance(t, dict) else t for t in out]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def sample_rows(path, n):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    step = max(1, len(rows) // n)
    return rows[::step][:n]


def check_vocab(tok, url, rows, render):
    """返回 (通过几段, 总字元数, 第一个不一致的说明或 None)。"""
    ok, total, bad = 0, 0, None
    for r in rows:
        text = render(tok, r["messages"], r["tools"])
        mine = tok(text).input_ids
        theirs = server_ids(url, text)
        total += len(mine)
        i = first_diff(mine, theirs)
        if i is None:
            ok += 1
        elif bad is None:
            show = lambda ids: repr(tok.decode(ids[max(0, i - 5):i + 5]))
            bad = (f"{r.get('task_id', '?')}：第 {i} 个字元开始不一样（本地 {len(mine)} 个，服务 {len(theirs)} 个）\n"
                   f"    本地：{mine[max(0, i - 5):i + 5]} {show(mine)}\n    服务：{theirs[max(0, i - 5):i + 5]} {show(theirs)}")
    return ok, total, bad


def check_generate(tok, url, row, render):
    """发编号（不是文字）给服务，生成一小段。返回生成的文字。"""
    msgs = row["messages"]
    k = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")   # 第一次该模型回答的地方
    ids = tok(render(tok, msgs[:k], row["tools"], add_generation_prompt=True)).input_ids
    out = _req(url, "/completion", {"prompt": ids, "n_predict": 48, "temperature": 0.0, "cache_prompt": False,
                                    "stop": ["<|im_end|>", "<|endoftext|>"]}, timeout=300)
    return out.get("content", ""), len(ids), out.get("tokens_evaluated")


def server_ctx(url):
    j = _req(url, "/props", timeout=10)
    return int((j.get("default_generation_settings") or {}).get("n_ctx") or j.get("n_ctx") or 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", required=True, help="分词器目录（合并后的模型目录，例如 D:\\models\\foodmind-s2）")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--data", default="data/train/sft2_all.jsonl", help="取真实对话的训练数据")
    ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    from .train_sft import render
    tok = AutoTokenizer.from_pretrained(a.tok)
    url = a.url.rstrip("/")
    try:
        _req(url, "/health", timeout=5)
    except Exception as e:
        sys.exit(f"连不上 llama.cpp 服务（{url}）：先运行 start_local.ps1。原因：{e}")
    rows = sample_rows(a.data, a.n)
    passed = []

    ok, total, bad = check_vocab(tok, url, rows, render)
    good = ok == len(rows)
    print(f"1. 词表一致：{ok}/{len(rows)} 段对话一模一样（共 {total} 个字元）{'✅' if good else '❌'}")
    if bad:
        print("   " + bad)
    passed.append(good)

    try:
        text, n_in, n_eval = check_generate(tok, url, rows[0], render)
        good = n_eval in (None, n_in) and bool(text.strip())
        print(f"2. 直接发字元编号：发了 {n_in} 个，服务读了 {n_eval} 个，生成开头：{text[:60]!r} {'✅' if good else '❌'}")
    except Exception as e:
        good = False
        print(f"2. 直接发字元编号：失败 ❌（{e}）")
    passed.append(good)

    n_ctx = server_ctx(url)
    good = n_ctx >= 16384
    print(f"3. 服务的上下文上限：{n_ctx}（要 ≥ 16384）{'✅' if good else '❌ 看 start_local.ps1 里的 -c'}")
    passed.append(good)

    print("全部通过" if all(passed) else "有没通过的项：把上面的输出贴给我")
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
