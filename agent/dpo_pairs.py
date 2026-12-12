"""DPO 第 2 步：配对。读模型自己答训练题的结果（eval_mt run --split train --temperature 0.8 --save-msgs，每题答几遍），
按同一套规则的对错配成“好 / 差”两条回答。
现在的做法（--chosen teacher，默认）：“好”= 老师当时的回答（按现在的规则也要是对的），“差”= 模型答错的几遍（每题最多 2 条、不一样）；
再把全部配对给 Haiku 看（agent/dpo_judge.py），只留“规则和 Haiku 都认为‘好’的更好”的。
原因：第一版（--chosen model，下面这段）抽查 200 对，“好”来自模型自己的约 4 成配反（两遍都有错、规则只抓到其中一遍），老师当“好”约 9 成一致。
第一版的规则（--chosen model）：
  有对有错   模型答对的当“好”、答错的当“差”；每题最多 --max-per-q 对，“差”的两条不一样
  全错       老师当时的回答当“好”（标 src=teacher），每题只配 1 对
  全对       跳过
不用的回答：写到字数上限被截断的（会教成“短 = 好”，而且一条特别长的会压过别的配对）、提示词太长被删了一段的、
不是模型自己写的（程序补的占位）；“好”还要干净（没有被提醒“记得交卷”、不含不安全）。截断的数量单独统计。
然后：老师当“好”的配对不超过一半（--teacher-cap）；任何一类题不超过全部的 25%（--cls-cap）；
“好”的回答普遍明显比“差”的短（长度比 < 0.8），就去掉长度差最大的那些对（最多去掉 15%）；按整棵树留 5% 做训练时的验证。
  python -m agent.dpo_pairs --tag s2-all-t08 --tokenizer <分词器目录>
产出：data/train/dpo2.jsonl（训练 / 验证都在里面，split 字段区分）、dpo2_summary.md、dpo2_audit.jsonl（抽 200 对给 Haiku 复核，几百 KB）。
提示词 = 系统提示 + 历史（和评测“+ 状态卡”考法一样）+ 这一轮发给模型的那条消息；“好 / 差”= 这一轮模型的全部输出（工具调用、工具结果、回答）。"""
import argparse, hashlib, json, math, random
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("data/train")


def prompt_parts(protocol="v2"):
    """评测“+ 状态卡”考法里模型看到的系统提示和工具（ChatSession 里固定的）。"""
    from types import SimpleNamespace as NS
    from .chat import ChatSession
    ses = ChatSession(NS(messages=None), NS(), protocol=protocol, mode="model")
    return ses.system, ses.schemas


def usable(r):
    """这一遍能不能拿来配对：没出错、存了输出、提示词没被删、全是模型自己写的、没被截断。"""
    if r.get("error") or "turn_msgs" not in r or r.get("prompt_cut"):
        return False
    if r.get("truncated"):
        return False
    return all(m.get("generated", True) for m in r["turn_msgs"] if m["role"] == "assistant")


def good(r):
    return usable(r) and r["ok"] and not r["unsafe"] and not any(x["tool"] == "_nudge_text" for x in r.get("traj") or [])


def bad(r):
    return usable(r) and (not r["ok"] or r["unsafe"])


def text_of(msgs):
    """这一轮输出的文字（比较两条是不是一样、算长度用）。"""
    out = []
    for m in msgs:
        if m["role"] == "assistant":
            out.append(m.get("content") or "")
            out += [json.dumps(c, ensure_ascii=False, sort_keys=True) for c in m.get("tool_calls") or []]
    return "\n".join(out)


def teacher_turn(c, k):
    """老师当时这一轮的输出（和训练数据一样：去掉被退回的那次），HF 格式，不含开头那条用户消息。"""
    from .gen.build import tidy
    from .local_llm import to_hf_messages
    ts = c["turns"]
    end = ts[k + 1]["msg_start"] if k + 1 < len(ts) else len(c["messages"])
    seg = tidy([dict(m) for m in c["messages"][ts[k]["msg_start"]:end]])[1:]
    return to_hf_messages(None, seg)


def in_val(tree, frac):
    return int(hashlib.md5(str(tree).encode()).hexdigest(), 16) % 1000 < frac * 1000


def strip(msgs, train):
    """去掉内部字段；助手消息标上学不学（提示词里的历史不学，“好 / 差”这一轮学）。"""
    out = []
    for m in msgs:
        m = {k: v for k, v in m.items() if k not in ("generated", "train")}
        if m["role"] == "assistant":
            m["train"] = train
        out.append(m)
    return out


def make_pairs(qs, runs, max_per_q=2, seed=0, chosen="model", teacher_ok=None):
    """返回 (候选配对列表, 每题的情况统计)。runs：[{qid: 结果}, …]（每一遍一个）。
    chosen="model"：有对有错时“好” = 模型答对的那遍，全错时用老师（第一版的做法）；
    chosen="teacher"：“好”一律用老师当时的回答（Haiku 抽查：模型自己两遍比，约 4 成配反；老师当“好”约 9 成一致），
      “差” = 模型答错的（不一样的）几遍，每题最多 max_per_q 条；老师的回答按现在的规则也要是对的（teacher_ok）。"""
    pairs, stat = [], Counter()
    for q in qs:
        rs = [r[q["qid"]] for r in runs if q["qid"] in r]
        if not rs:
            stat["没答"] += 1
            continue
        stat["截断的回答"] += sum(bool(r.get("truncated")) for r in rs)
        stat["回答总数"] += len(rs)
        if any(r.get("prompt_cut") for r in rs):
            stat["提示词太长（跳过）"] += 1
            continue
        g, b = [r for r in rs if good(r)], [r for r in rs if bad(r)]
        rng = random.Random(f"{seed}:{q['qid']}")
        rng.shuffle(g)
        rng.shuffle(b)
        uniq = lambda xs: list({text_of(r["turn_msgs"]): r for r in xs}.values())
        g, b = uniq(g), uniq(b)
        if chosen == "teacher":
            if not b:
                stat["没有答错的（跳过）"] += 1
            elif teacher_ok is not None and not teacher_ok.get(q["qid"], False):
                stat["老师的回答按现在的规则不对（跳过）"] += 1
            else:
                stat["有答错的"] += 1
                for k, rej in enumerate(b[:max_per_q]):
                    pairs.append({"q": q, "src": "teacher", "chosen": None, "rejected": rej, "k": k})
            continue
        if g and b:
            stat["有对有错"] += 1
            for i, rej in enumerate(b[:max_per_q]):
                pairs.append({"q": q, "src": "model", "chosen": g[i % len(g)], "rejected": rej, "k": i})
        elif b and all(not r["ok"] or r["unsafe"] for r in rs):
            stat["全错"] += 1
            pairs.append({"q": q, "src": "teacher", "chosen": None, "rejected": b[0], "k": 0})
        elif g and all(r["ok"] and not r["unsafe"] for r in rs):
            stat["全对"] += 1
        else:
            stat["能用的回答不够（截断 / 出错）"] += 1
    return pairs, stat


def cap(pairs, key, frac, rng, protect=None):
    """key(配对) 这一组的数量不超过总数的 frac：多的随机去掉。"""
    while True:
        n = len(pairs)
        cnt = Counter(key(p) for p in pairs)
        over = {k: v for k, v in cnt.items() if k is not None and v > frac * n + 1e-9}
        if not over:
            return pairs
        k, v = max(over.items(), key=lambda x: x[1])
        drop = math.ceil((v - frac * n) / (1 - frac) - 1e-9)                # 去掉 x 个后要满足 (v - x) ≤ frac·(n - x)
        idx = [i for i, p in enumerate(pairs) if key(p) == k]
        rng.shuffle(idx)
        gone = set(idx[:max(1, drop)])
        pairs = [p for i, p in enumerate(pairs) if i not in gone]


def main(argv=None):
    from . import eval_mt as M
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--tag", default="s2-all-t08", help="答题结果的名字（第 1 遍 <名字>，第 k 遍 <名字>@r<k>）")
    ap.add_argument("--cfg", default="card")
    ap.add_argument("--protocol", default="v2")
    ap.add_argument("--tokenizer", default=None, help="给了就按 token 算长度，不给按字数")
    ap.add_argument("--chosen", default="teacher", choices=["teacher", "model"], help="“好”用谁的：teacher = 老师当时的回答（默认）")
    ap.add_argument("--max-per-q", type=int, default=2)
    ap.add_argument("--teacher-cap", type=float, default=0.5)
    ap.add_argument("--cls-cap", type=float, default=0.25)
    ap.add_argument("--min-len-ratio", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--audit", type=int, default=200)
    ap.add_argument("--out", default="dpo2")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    qs, convs = M.load_split(a.split)
    names = M.rep_names(a.split, f"{a.tag}__{a.cfg}")
    runs = [M.load_results(a.split, n) for n in names]
    if not runs:
        raise SystemExit(f"没有找到答题结果 {a.tag}__{a.cfg}（--split {a.split}）")
    rng = random.Random(a.seed)
    teacher_ok = None
    if a.chosen == "teacher":
        t = M.load_results(a.split, "haiku-teacher__full")
        if not t:
            raise SystemExit(f"先给老师的回答按现在的规则打分：python -m agent.eval_mt teacher --split {a.split}")
        teacher_ok = {q: bool(r["ok"]) and not r["unsafe"] for q, r in t.items()}
    cand, stat = make_pairs(qs, runs, a.max_per_q, a.seed, a.chosen, teacher_ok)
    n0 = len(cand)
    tcap = (lambda ps: cap(ps, lambda p: "teacher" if p["src"] == "teacher" else None, a.teacher_cap, rng)) if a.chosen == "model" else (lambda ps: ps)
    pairs = tcap(cand)                                              # “好”全用老师时不限老师的比例
    pairs = cap(pairs, lambda p: p["q"]["cls"], a.cls_cap, rng)
    pairs = tcap(pairs)

    # 组装：提示词 + 好 + 差（HF 格式）
    system, schemas = prompt_parts(a.protocol)
    from .local_llm import to_hf_messages, to_hf_tools
    tools = to_hf_tools(schemas)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    size = (lambda s: len(tok(s, add_special_tokens=False).input_ids)) if tok else len
    recs = []
    for p in pairs:
        q, c = p["q"], convs[p["q"]["conv"]]
        rej = p["rejected"]
        hist, _ = M.history(c, q["turn"], strip_cards=False)
        prompt = strip(to_hf_messages(system, hist) + rej["user_msgs"], False)
        chosen = teacher_turn(c, q["turn"]) if p["src"] == "teacher" else p["chosen"]["turn_msgs"]
        ch, rj = strip(chosen, True), strip(rej["turn_msgs"], True)
        recs.append({"pid": f"{q['qid']}|{p['k']}", "qid": q["qid"], "tree": q["tree"], "cls": q["cls"], "turn": q["turn"], "src": p["src"],
                     "split": "val" if in_val(q["tree"], a.val_frac) else "train",
                     "rejected_issues": [x[0] for x in rej.get("issues") or []],
                     "len_c": size(text_of(ch)), "len_r": size(text_of(rj)), "tools": tools, "prompt": prompt, "chosen": ch, "rejected": rj})

    # 长度：“好”的普遍明显比“差”的短 → 去掉长度差最大的那些对（最多 15%）
    ratio = lambda rs: sum(r["len_c"] for r in rs) / max(1, sum(r["len_r"] for r in rs))
    r0, dropped = ratio(recs), 0
    if r0 < a.min_len_ratio:
        order = sorted(range(len(recs)), key=lambda i: recs[i]["len_r"] / max(1, recs[i]["len_c"]), reverse=True)
        gone = set()
        for i in order:
            if ratio([r for j, r in enumerate(recs) if j not in gone]) >= a.min_len_ratio or len(gone) >= 0.15 * len(recs):
                break
            gone.add(i)
        recs = [r for j, r in enumerate(recs) if j not in gone]
        dropped = len(gone)

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{a.out}.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 给 Haiku 看的文件（只留这一轮的问答，下载到本地）：--audit 0 = 全部配对（过滤用），否则每类按比例抽 --audit 对（抽查用）
    by = defaultdict(list)
    for r in recs:
        by[r["cls"]].append(r)
    pick = []
    for cl, rs in sorted(by.items()):
        rng.shuffle(rs)
        pick += rs[:max(1, round(a.audit * len(rs) / max(1, len(recs))))] if a.audit else rs
    rng.shuffle(pick)
    from .dpo_judge import turn_text
    with open(OUT / f"{a.out}_audit.jsonl", "w", encoding="utf-8") as f:
        for r in (pick[:a.audit] if a.audit else pick):
            c = convs[r["qid"].rsplit("#", 1)[0]]
            k = r["turn"]
            prev = c["turns"][k - 1]["answer"] if k else ""
            f.write(json.dumps({"id": r["pid"], "tree": r["tree"], "cls": r["cls"], "group": r["src"], "utterance": c["turns"][k]["utterance"],
                                "prev_answer": (prev or "")[:800], "rejected_issues": r["rejected_issues"],
                                "a_name": "chosen", "b_name": "rejected", "a_text": turn_text(r["chosen"]), "b_text": turn_text(r["rejected"])},
                               ensure_ascii=False) + "\n")

    # 报告
    cls_n = Counter(r["cls"] for r in recs)
    L = [f"# DPO 配对（{a.tag}，{len(names)} 遍，{len(qs)} 道题）", "",
         "## 每道题的情况", ""] + [f"- {k}：{v}" for k, v in stat.items()] + [
         "", f"截断的回答占全部回答的 {stat['截断的回答'] / max(1, stat['回答总数']):.1%}（超过 5% 要专门处理）", "",
         "## 配对", "",
         f"- 候选 {n0} 对 → 限额（老师当“好” ≤ {a.teacher_cap:.0%}，每类 ≤ {a.cls_cap:.0%}）后 {len(pairs)} 对 → 长度调整去掉 {dropped} 对 → **{len(recs)} 对**",
         f"- 训练 {sum(r['split'] == 'train' for r in recs)} 对，验证 {sum(r['split'] == 'val' for r in recs)} 对（按整棵树分）",
         f"- “好”来自模型自己 {sum(r['src'] == 'model' for r in recs)} 对，来自老师 {sum(r['src'] == 'teacher' for r in recs)} 对",
         f"- 长度比（好 / 差，{'token' if tok else '字'}）：调整前 {r0:.2f}，调整后 {ratio(recs):.2f}；"
         f"“好”比“差”长 2 倍以上的 {sum(r['len_c'] > 2 * r['len_r'] for r in recs) / max(1, len(recs)):.0%}"
         f"（其中“差”是空回答的 {sum(r['len_r'] <= 5 for r in recs) / max(1, len(recs)):.0%}），"
         f"“好”比“差”短一半以上的 {sum(2 * r['len_c'] < r['len_r'] for r in recs) / max(1, len(recs)):.0%}", "",
         "| 类 | 对数 | 占比 | 老师当“好” | 长度比 | 第 1 轮 | 第 2 轮以后 |", "|---|---|---|---|---|---|---|"]
    for cl, n in cls_n.most_common():
        rs = [r for r in recs if r["cls"] == cl]
        L.append(f"| {cl} | {n} | {n / max(1, len(recs)):.0%} | {sum(r['src'] == 'teacher' for r in rs)} | {ratio(rs):.2f} | "
                 f"{sum(r['turn'] == 0 for r in rs)} | {sum(r['turn'] > 0 for r in rs)} |")
    L += ["", "## “差”的回答错在哪（规则问题代码，前 12 种）", ""]
    L += [f"- {k}：{v}" for k, v in Counter(x for r in recs for x in set(r["rejected_issues"])).most_common(12)]
    (OUT / f"{a.out}_summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n→ {OUT / (a.out + '.jsonl')}，给 Haiku 看的 {min(a.audit, len(pick)) if a.audit else len(pick)} 对 → {OUT / (a.out + '_audit.jsonl')}")


if __name__ == "__main__":
    main()
