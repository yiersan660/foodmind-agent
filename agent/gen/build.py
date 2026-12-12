"""第二阶段造数据 ⑥⑦：拼训练数据 + 格式检查。
  python -m agent.gen.build --name main_v2,boost --tokenizer D:\\models\\Qwen2.5-1.5B-Instruct
产出：
  data/train/sft2_250.jsonl / sft2_500.jsonl / sft2_1000.jsonl（前一份是后一份的一部分；都混同样的约 450 条旧数据，旧数据转成 v2 交卷方式）
  data/gen/<名字>/build.md：各份数据的各类轮数（vs 配额 300）、长度分布、超过 8192 的条数
  data/gen/<名字>/rendered_samples.txt：3 条数据按聊天模板拼出来、实际喂给模型的文字（逐字检查用；【学】标出参与训练的部分）
每段对话截到最后一轮要学的为止；哪些轮学、哪些只留在记录里不学，见 select.py（和报告、评审同一套）。
被检查退回的那次回答和退回说明会删掉（网页上程序也会删：训练时看到的历史要和用的时候一样）。"""
import argparse, collections, json, random
from pathlib import Path
from .common import GEN, read_jsonl
from .plan import CLASSES, TURN_QUOTA
from .select import verdicts, statuses
from ..local_llm import to_hf_messages, to_hf_tools

TRAIN = Path("data/train")
SIZES = (250, 500, 1000)


# ---------------- 旧数据（第一阶段 947 条）→ v2 交卷方式
def convert_v2(row):
    from ..prompts import RULE6_V1, RULE6_V2, NUDGE, NUDGE_V2, FINAL_DESC_V1, FINAL_DESC_V2
    row = json.loads(json.dumps(row))
    tools = []
    for t in row["tools"]:
        f = t["function"]
        if f["name"] == "final_answer":
            f["parameters"]["properties"].pop("message", None)
            f["parameters"]["required"] = []
            d = f["description"].replace("在 message 里", "在回答里")
            f["description"] = d.replace(FINAL_DESC_V1, FINAL_DESC_V2) if d.startswith(FINAL_DESC_V1) else \
                d + " 先用文字写出给用户的回答，再调用本工具（不要在这里重复回答）。"
        tools.append(t)
    msgs = []
    for m in row["messages"]:
        m = dict(m)
        c = m.get("content")
        if m["role"] == "system" and isinstance(c, str):
            c = c.replace(RULE6_V1, RULE6_V2).replace("要在 message 里如实告诉用户", "要在回答里如实告诉用户")
        elif m["role"] in ("user", "tool") and isinstance(c, str):
            c = c.replace(NUDGE, NUDGE_V2).replace("message 填“同上”，", "").replace("（不能只写“同上”）", "")
        if m["role"] == "assistant":
            calls = []
            for call in m.get("tool_calls") or []:
                call = json.loads(json.dumps(call))
                fn = call["function"]
                if fn["name"] == "final_answer":
                    args = fn["arguments"] if isinstance(fn["arguments"], dict) else json.loads(fn["arguments"])
                    said = (args.pop("message", "") or "").strip()
                    if said and said not in ("同上", "同上。") and not (c or "").strip():
                        c = said                                         # 第一阶段“按食材推荐”题：回答写在 message 里 → 挪到文字
                    fn["arguments"] = args
                calls.append(call)
            if calls:
                m["tool_calls"] = calls
        m["content"] = c
        msgs.append(m)
    row["tools"], row["messages"] = tools, msgs
    return row


def old_sample(n, seed=0):
    rows = read_jsonl(TRAIN / "sft.jsonl")
    if not rows:
        print("  ⚠️ 没有找到第一阶段的 data/train/sft.jsonl：不混旧数据")
        return []
    by = collections.defaultdict(list)
    for r in rows:
        by[r.get("type", "recommend")].append(r)
    rng, out = random.Random(seed), []
    for ty, rs in sorted(by.items()):                                  # 按题型等比例抽
        k = round(n * len(rs) / len(rows))
        out += rng.sample(rs, min(k, len(rs)))
    return [dict(convert_v2(r), source="stage1") for r in out[:n]]


# ---------------- 新数据
def _rejection(m):
    """检查退回老师的那条消息（final_answer 的结果是 "ok": false，或“（系统检查：…）”）。"""
    return m["role"] == "user" and isinstance(m["content"], list) and any(
        (isinstance(b, dict) and b.get("type") == "tool_result" and '"ok": false' in str(b.get("content", ""))) or
        (isinstance(b, dict) and b.get("type") == "text" and str(b.get("text", "")).startswith("（系统检查：")) for b in m["content"])


def tidy(seg):
    """去掉被检查退回的那次回答和退回说明（网页上程序也会把它们从历史里删掉：训练时看到的历史要和用的时候一样）。"""
    out = []
    for m in seg:
        if _rejection(m) and out and out[-1]["role"] == "assistant":
            out.pop()
            continue
        out.append(m)
    return out


def conv_row(c, sts):
    """一段对话 → 一条训练数据：截到最后一轮要学的为止；每轮的助手消息按状态标 train（只学 keep）。没有要学的返回 None。"""
    if "keep" not in sts:
        return None
    ts, msgs_all = c["turns"], c["messages"]
    bounds = [t["msg_start"] for t in ts] + [len(msgs_all)]
    last = max(k for k, s in enumerate(sts) if s == "keep")
    msgs = []
    for k in range(last + 1):
        seg = tidy([dict(m) for m in msgs_all[bounds[k]:bounds[k + 1]]])
        for m in seg:
            if m["role"] == "assistant":
                m["train"] = sts[k] == "keep"
        msgs += seg
    while msgs and msgs[-1]["role"] != "assistant":
        msgs.pop()
    hf = to_hf_messages(c["system"], [])
    for m in msgs:
        for x in to_hf_messages(None, [m]):
            if x["role"] == "assistant":
                x["train"] = m.get("train", True)
            hf.append(x)
    return {"task_id": c["id"], "tree": f"{c.get('_src', '')}{c['tree']}", "type": "mt2", "source": "stage2",
            "classes": [t["cls"] for t, s in zip(ts, sts) if s == "keep"], "sonnet_user": c.get("sonnet_user", False),
            "tools": to_hf_tools(c["tools"]), "messages": hf}


def conv_rows(names):
    rows = []
    for name in names.split(","):
        ver = verdicts(read_jsonl(GEN / name / "judge.jsonl"))
        for c in read_jsonl(GEN / name / "convs.jsonl"):
            c["_src"] = name + ":"
            r = conv_row(c, statuses(c, ver))
            if r:
                rows.append(r)
    return rows


def subsets(rows, sizes=SIZES, seed=0):
    """按“树”打乱后依次取：同一棵树的分支放在一起（同一个开头不会一部分在 250、一部分不在）。"""
    trees = sorted({r["tree"] for r in rows})
    random.Random(seed).shuffle(trees)
    order = {t: i for i, t in enumerate(trees)}
    rows = sorted(rows, key=lambda r: (order[r["tree"]], r["task_id"]))
    return {n: rows[:n] for n in sizes if n <= len(rows) or n == sizes[0]} | {"all": rows}


def lengths(rows, tok):
    from ..train_sft import render
    out = []
    for r in rows:
        out.append(len(tok(render(tok, r["messages"], r["tools"]), add_special_tokens=False).input_ids) if tok else
                   int(len(json.dumps(r, ensure_ascii=False)) * 0.7))
    return out


def rendered(rows, tok, path, k=3):
    from ..train_sft import assistant_spans
    out = []
    for r in rows[:k]:
        if tok is None:
            out.append(json.dumps(r, ensure_ascii=False, indent=1))
            continue
        full, spans = assistant_spans(tok, r["tools"], r["messages"])
        s, last = [], 0
        for a, b in spans:
            s += [full[last:a], "【学】", full[a:b], "【/学】"]
            last = b
        s.append(full[last:])
        out.append(f"===== {r.get('task_id')}（{r.get('source')}）=====\n" + "".join(s))
    Path(path).write_text("\n\n".join(out), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main_v2,boost", help="哪几批造好的数据（逗号分开）")
    ap.add_argument("--old", type=int, default=450, help="混多少条第一阶段的旧数据（转成 v2）")
    ap.add_argument("--tokenizer", default=None, help="原模型目录（统计真实长度、拼出喂给模型的文字）；不给就按字数粗估")
    ap.add_argument("--max-len", type=int, default=8192)
    a = ap.parse_args(argv)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    new = conv_rows(a.name)
    old = old_sample(a.old)
    if any("同上" in json.dumps(r, ensure_ascii=False) and '"message"' in json.dumps(r["tools"], ensure_ascii=False) for r in old):
        raise SystemExit("旧数据转换后还有 message / 同上，停下检查")
    subs = subsets(new)
    TRAIN.mkdir(parents=True, exist_ok=True)
    L = [f"# 训练数据（{a.name}）\n", f"新的多轮对话 {len(new)} 段 + 旧数据 {len(old)} 条（第一阶段，转成 v2 交卷方式）\n",
         "| 文件 | 新对话 | 旧数据 | " + " | ".join(CLASSES) + " |", "|---|---|---|" + "---|" * len(CLASSES)]
    for n, rs in subs.items():
        cnt = collections.Counter(c for r in rs for c in r["classes"])
        p = TRAIN / f"sft2_{n}.jsonl"
        with open(p, "w", encoding="utf-8") as f:
            for r in rs + old:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        L.append(f"| {p.name} | {len(rs)} | {len(old)} | " + " | ".join(f"{cnt[c]}{'' if cnt[c] >= TURN_QUOTA or n != 'all' else ' ⚠️'}" for c in CLASSES) + " |")
    allrows = subs["all"] + old
    ln = sorted(lengths(allrows, tok))
    over = sum(1 for x in ln if x > a.max_len)
    q = lambda f: ln[min(len(ln) - 1, int(len(ln) * f))] if ln else 0
    L += [f"\n每类至少约 {TURN_QUOTA} 轮（⚠️ = 全部数据里还不够）\n",
          f"## 长度（{'真实 token' if tok else '按字数粗估'}）\n",
          f"中位数 {q(0.5)}，90% {q(0.9)}，99% {q(0.99)}，最长 {ln[-1] if ln else 0}；**超过 {a.max_len} 的 {over} 条**（训练时会被跳过）"]
    d = GEN / a.name.split(",")[0]
    rendered(subs["all"][:2] + old[:1], tok, d / "rendered_samples.txt")
    (d / "build.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n拼好的样子：{d / 'rendered_samples.txt'}（【学】…【/学】是参与训练的部分）")


if __name__ == "__main__":
    main()
