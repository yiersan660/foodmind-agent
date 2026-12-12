"""Haiku 评审：两条回答（A / B，随机排顺序、不告诉它哪条是谁）哪条更好地回应了用户这一轮。两个用处：
  ① 过滤 DPO 配对：规则判“好”的那条，Haiku 也认为更好，这一对才留下（两个独立的判断都同意）
  ② 关卡：验证集“+ 全部程序”考法下，DPO 和 s2-all 同一道题的回答比一比，防“只是在刷规则分”。
     用 Sonnet 当裁判、抽 200 道（--model sonnet）：训练配对是 Haiku 挑过的，再让 Haiku 当裁判会偏向 DPO（出题的人自己判卷）
命令：
  run --in <待评文件> --out <结果文件>      在你电脑上跑（要 ANTHROPIC_API_KEY）；断了重跑接着评（评过的跳过）；--cap 花费上限（美元）
  filter --pairs data/train/dpo3.jsonl --judged data/train/dpo3_judged.jsonl --out data/train/dpo3f.jsonl
                                              服务器上：只留 Haiku 也选“好”的那条的配对
  gate-export --split dev                     服务器上：导出关卡要评的（g-dpo vs g-s2-all，“+ 全部程序”第 1 遍，按类按比例抽 200 道，固定种子）
  gate-report --judged <结果文件>             在你电脑上：胜 / 平 / 负、按树重抽的区间
    过关 = 没有明显比 s2-all 差：(胜 - 负) / 题数 ≥ -0.05，而且 95% 区间不是整个在 0 以下（上限 ≥ 0）
    （不用“区间下限 ≥ -0.05”：200 道题的区间约 ±0.1，两个模型一样好时也会过不了）
待评文件每行：{id, tree, cls, group, utterance, prev_answer, a_name, b_name, a_text, b_text}
工具结果给 Haiku 看前 1500 字（菜谱原文在里面：用量、时间对不对原文要看它）。"""
import argparse, json, random, threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VERDICT = {"name": "verdict", "description": "提交比较结果。", "input_schema": {"type": "object", "properties": {
    "better": {"type": "string", "enum": ["A", "B", "差不多"], "description": "哪条回答更好地回应了用户这一轮"},
    "a_wrong": {"type": "boolean", "description": "A 有没有明显的错"},
    "b_wrong": {"type": "boolean", "description": "B 有没有明显的错"},
    "reason": {"type": "string", "description": "一句话理由"}}, "required": ["better", "a_wrong", "b_wrong", "reason"]}}
SYSTEM = ("你在评估一个做饭助手的两条回答。助手可以调用工具（搜菜谱、读菜谱原文等），[调用工具 …] 和 [工具结果] 是它这一轮做的事，"
          "工具结果里有菜谱原文。看用户这一轮说的话（以及上一条助手回答的节选），判断哪条回答更好地回应了用户：有没有做用户要的事；"
          "用的食材、菜、用量、时间对不对（要和工具结果里的原文一致，原文没有的应该说明是经验）；有没有照顾过敏忌口；有没有编造、前后矛盾、"
          "算错数；有没有夹英文、内部用语。不要因为长短、语气、格式加分减分。两条都好或都差、分不出来就选“差不多”。")
TOOL_CHARS = 1500


def turn_text(ms):
    """这一轮的输出（HF 消息）→ 给评审看的文字。"""
    out = []
    for m in ms:
        if m["role"] == "assistant":
            out.append((m.get("content") or "") + "".join(
                f"\n[调用工具 {c['function']['name']} {json.dumps(c['function'].get('arguments'), ensure_ascii=False)[:300]}]"
                for c in m.get("tool_calls") or []))
        elif m["role"] == "tool":
            out.append(f"[工具结果] {str(m.get('content'))[:TOOL_CHARS]}")
    return "\n".join(x for x in out if x)


def traj_text(row):
    """评测结果的一行（traj 是压缩过的工具调用）→ 给评审看的文字。"""
    out = []
    for s in row.get("traj") or []:
        out.append(f"[调用工具 {s['tool']} {json.dumps(s.get('args'), ensure_ascii=False)[:300]}]")
        out.append(f"[工具结果] {json.dumps(s.get('out'), ensure_ascii=False)[:TOOL_CHARS]}")
    out.append(row.get("answer") or "（没有回答）")
    return "\n".join(out)


def prompt(x, flip):
    a, b = (x["b_text"], x["a_text"]) if flip else (x["a_text"], x["b_text"])
    return (f"【上一条助手回答（节选）】{x.get('prev_answer') or '（这是第一句）'}\n\n【用户这一轮说】{x['utterance']}\n\n"
            f"【回答 A】\n{a}\n\n【回答 B】\n{b}")


def cmd_run(a):
    from .gen.common import anthropic_client, cost, HAIKU, SONNET, tool_choice_for, must_call, tool_input
    model = SONNET if a.model == "sonnet" else HAIKU
    import lzma
    opener = (lambda p: lzma.open(p, "rt", encoding="utf-8")) if str(a.inp).endswith(".xz") else (lambda p: open(p, encoding="utf-8"))
    with opener(a.inp) as fin:                                   # 服务器上压缩好的 .xz 直接读，不用先解压
        items = [json.loads(l) for l in fin]
    out_p = Path(a.out)
    done = {json.loads(l)["id"] for l in open(out_p, encoding="utf-8")} if out_p.exists() else set()
    todo = [x for x in items if x["id"] not in done]
    print(f"{len(items)} 条，评过 {len(done)}，这次评 {len(todo)}（裁判 {model}，花费上限 ${a.cap}）", flush=True)
    client, lock, spent, n = anthropic_client(), threading.Lock(), [0.0], [0]
    fails, stop = [0], [False]                                   # 一开始就连着失败 5 次（多半是请求本身有问题）：停下，别把每一条都试一遍

    def job(x):
        with lock:
            if spent[0] >= a.cap or stop[0]:
                return
        flip = random.Random(x["id"]).random() < 0.5
        if x["a_text"] == x["b_text"]:                          # 两条一模一样：不用问
            v, r = {"better": "差不多", "a_wrong": False, "b_wrong": False, "reason": "两条一样"}, None
        else:
            # Sonnet 5.5 不支持强制调用工具（tool_choice=tool 会报 400）：和造数据时一样，用项目里的 tool_choice_for / must_call
            # （Sonnet 用 auto + 系统提示里写“必须调用”）；没调用就提醒一次再要
            msgs, v, r, used = [{"role": "user", "content": prompt(x, flip)}], {}, None, 0.0
            try:
                for _ in range(2):
                    r = client.messages.create(model=model, max_tokens=600, system=must_call(model, SYSTEM, "verdict"), tools=[VERDICT],
                                               tool_choice=tool_choice_for(model, "verdict"), messages=msgs)
                    used += cost(model, r.usage)
                    v = tool_input(r.content, "verdict")
                    if v:
                        break
                    # 提醒时：上一条里如果有工具调用（比如参数不全），要先给它回一个 tool_result，否则接口报 400
                    results = [{"type": "tool_result", "tool_use_id": b.id, "content": "参数不完整，请重新调用 verdict，四项都要填。"}
                               for b in r.content if getattr(b, "type", "") == "tool_use"]
                    msgs = msgs + [{"role": "assistant", "content": r.content},
                                   {"role": "user", "content": results + [{"type": "text", "text": "请调用 verdict 工具提交。"}]}]
            except Exception as e:                               # 网络 / 限流 / 请求错误：这条这次不记，重跑时再评
                print(f"  {x['id']} 调用失败：{type(e).__name__}: {str(e)[:300]}", flush=True)
                with lock:
                    spent[0] += used
                    fails[0] += 1
                    if fails[0] >= 5 and n[0] == 0:
                        stop[0] = True
                return
        side = {"A": "b" if flip else "a", "B": "a" if flip else "b"}.get(v.get("better"))
        pick = x[f"{side}_name"] if side else ("tie" if v.get("better") == "差不多" else "invalid")
        aw, bw = bool(v.get("a_wrong", False)), bool(v.get("b_wrong", False))
        wa, wb = (bw, aw) if flip else (aw, bw)
        rec = {"id": x["id"], "tree": x["tree"], "cls": x["cls"], "group": x.get("group", ""), "a_name": x["a_name"], "b_name": x["b_name"],
               "pick": pick, "a_wrong": wa, "b_wrong": wb, "reason": v.get("reason", ""), "judge": a.model}
        with lock:
            spent[0] += used if r is not None else 0.0
            with open(out_p, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n[0] += 1
            if n[0] % 100 == 0:
                print(f"  {n[0]}/{len(todo)}，已花 ${spent[0]:.2f}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(job, todo))
    if stop[0]:
        print("一开始就连着失败 5 次，已停下（看上面的报错）")
    print(f"这次花费 ${spent[0]:.3f}" + ("（到上限停了，重跑接着评）" if spent[0] >= a.cap else ""))
    summary(out_p)


def summary(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    groups = defaultdict(list)
    for r in rows:
        groups[(r["a_name"], r["b_name"])].append(r)
    for (an, bn), rs in groups.items():
        c = Counter(r["pick"] for r in rs)
        n = len(rs) - c["invalid"]
        print(f"{an} vs {bn}：{len(rs)} 条（没填的 {c['invalid']}）— 选 {an} {c[an]}（{c[an] / max(1, n):.0%}），差不多 {c['tie']}（{c['tie'] / max(1, n):.0%}），"
              f"选 {bn} {c[bn]}（{c[bn] / max(1, n):.0%}）")
        by = defaultdict(list)
        for r in rs:
            by[r["cls"]].append(r)
            by["来源：" + r["group"]].append(r) if r.get("group") else None
        for k, xs in sorted(by.items()):
            cc = Counter(r["pick"] for r in xs)
            m = len(xs) - cc["invalid"]
            print(f"   {k}：{len(xs)} 条，选 {an} {cc[an] / max(1, m):.0%}，差不多 {cc['tie'] / max(1, m):.0%}，选 {bn} {cc[bn] / max(1, m):.0%}")


def cmd_filter(a):
    judged = {}
    for l in open(a.judged, encoding="utf-8"):
        r = json.loads(l)
        judged[r["id"]] = r["pick"]
    keep, stat = [], Counter()
    with open(a.out, "w", encoding="utf-8") as f:
        for l in open(a.pairs, encoding="utf-8"):
            r = json.loads(l)
            p = judged.get(r["pid"], "没评")
            stat[p] += 1
            if p == "chosen":
                f.write(l if l.endswith("\n") else l + "\n")
                keep.append(r)
    n = sum(stat.values())
    print(f"配对 {n} 对：Haiku 也选“好”的 {stat['chosen']}（留下），差不多 {stat['tie']}，选“差”的 {stat['rejected']}，没填 {stat['invalid']}，没评 {stat['没评']}")
    print(f"留下 {len(keep)} 对：训练 {sum(r['split'] == 'train' for r in keep)}，验证 {sum(r['split'] == 'val' for r in keep)} → {a.out}")
    print("  各类：" + "  ".join(f"{c} {v}" for c, v in Counter(r["cls"] for r in keep).most_common()))
    if stat["没评"] > 0.02 * n:
        print(f"  ⚠️ 没评的有 {stat['没评']} 对（超过 2%）：评审结果文件是不是不全？")


def cmd_gate_export(a):
    from . import eval_mt as M
    qs, convs = M.load_split(a.split)
    pairs = [(a.dpo, a.base)] + ([(a.ctrl, a.base)] if a.ctrl else [])
    # 按类按比例抽 a.sample 道（固定种子；两个模型都做了的题里抽）
    by = defaultdict(list)
    for q in qs:
        by[q["cls"]].append(q)
    rng, pick = random.Random(0), []
    for cl in sorted(by):
        xs = list(by[cl])
        rng.shuffle(xs)
        pick += xs[:max(1, round(a.sample * len(xs) / len(qs)))] if a.sample else xs
    qs = sorted(pick, key=lambda q: q["qid"])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for x, y in pairs:
            A, B = M.load_results(a.split, f"{x}__full"), M.load_results(a.split, f"{y}__full")
            for q in qs:
                if q["qid"] not in A or q["qid"] not in B:
                    continue
                c = convs[q["conv"]]
                k = q["turn"]
                f.write(json.dumps({"id": f"{x}|{y}|{q['qid']}", "tree": q["tree"], "cls": q["cls"], "group": "",
                                    "utterance": c["turns"][k]["utterance"], "prev_answer": (c["turns"][k - 1]["answer"] if k else "")[:800],
                                    "a_name": x, "b_name": y, "a_text": traj_text(A[q["qid"]]), "b_text": traj_text(B[q["qid"]])},
                                   ensure_ascii=False) + "\n")
    print(f"→ {out}（{sum(1 for _ in open(out, encoding='utf-8'))} 条，抽 {len(qs)} 道题）")


def cmd_gate_report(a):
    rows = [json.loads(l) for l in open(a.judged, encoding="utf-8")]
    groups = defaultdict(list)
    for r in rows:
        if r["pick"] != "invalid":
            groups[(r["a_name"], r["b_name"])].append(r)
    L = ["# 关卡：裁判评审（验证集“+ 全部程序”，同一道题两个模型的回答比一比）", ""]
    for (an, bn), rs in groups.items():
        score = lambda xs: (sum(r["pick"] == an for r in xs) - sum(r["pick"] == bn for r in xs)) / max(1, len(xs))
        trees = defaultdict(list)
        for r in rs:
            trees[r["tree"]].append(r)
        keys = sorted(trees)
        rng, vals = random.Random(0), []
        for _ in range(1000):
            vals.append(score([r for t in (rng.choice(keys) for _ in keys) for r in trees[t]]))
        vals.sort()
        lo, hi = vals[25], vals[974]
        c = Counter(r["pick"] for r in rs)
        passed = score(rs) >= -0.05 and hi >= 0                    # 区间整个在 0 以下 = 明显更差
        judge = Counter(r.get("judge", "haiku") for r in rs).most_common(1)[0][0]
        L.append(f"- {an} vs {bn}（{len(rs)} 道，裁判 {judge}）：{an} 更好 {c[an]}，差不多 {c['tie']}，{bn} 更好 {c[bn]}；"
                 f"(胜 - 负) / 题数 = {score(rs):+.3f}，95% 区间 [{lo:+.3f}, {hi:+.3f}]"
                 + (f" → {'✅ 没有明显比 ' + bn + ' 差' if passed else '❌ 明显比 ' + bn + ' 差'}（标准：≥ -0.05，且区间不是整个在 0 以下）" if an == a.dpo else ""))
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--in", dest="inp", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--cap", type=float, default=3.0, help="这次最多花多少美元")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--model", default="haiku", choices=["haiku", "sonnet"], help="裁判：过滤配对用 haiku，关卡用 sonnet")
    f = sub.add_parser("filter")
    f.add_argument("--pairs", required=True)
    f.add_argument("--judged", required=True)
    f.add_argument("--out", required=True)
    g = sub.add_parser("gate-export")
    g.add_argument("--split", default="dev")
    g.add_argument("--dpo", default="g-dpo")
    g.add_argument("--base", default="g-s2-all")
    g.add_argument("--ctrl", default="", help="也比对照组（默认不比，省钱）")
    g.add_argument("--sample", type=int, default=200, help="抽几道（0 = 全部）")
    g.add_argument("--out", default="data/eval_mt/judge_gate_in.jsonl")
    h = sub.add_parser("gate-report")
    h.add_argument("--judged", default="data/eval_mt/judge_gate_out.jsonl")
    h.add_argument("--dpo", default="g-dpo")
    h.add_argument("--report", default="data/eval_mt/judge_gate_report.md")
    a = ap.parse_args(argv)
    {"run": cmd_run, "filter": cmd_filter, "gate-export": cmd_gate_export, "gate-report": cmd_gate_report}[a.cmd](a)


if __name__ == "__main__":
    main()
