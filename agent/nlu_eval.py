"""输入理解考题打分（不调大模型、不花钱）：python -m agent.nlu_eval [--system rules] [--out logs/nlu_rules_v1.md]
考题：data/nlu_test/test_v1.jsonl（agent/gen/nlu_cases.py 生成，冻结）。答案的定义见 data/nlu_test/README.md。
看五样：意图（改 / 问 / 其它）、要不要完整做法、每个食材的态度（有 / 没有 / 不要 / 问到 / 菜名）、口味（喜欢辣 / 少辣 / 不辣 / 没说）、过敏和忌口。
关卡（定稿方案第 1 步）：“态度 + 意图 + 完整做法 + 口味”的错误率 ≥ 5% → 做输入理解小模型；食材没认出来单独算（那是词表的问题）。"""
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path

TEST = Path("data/nlu_test/test_v1.jsonl")


def load(path=TEST):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def predict_rules(case, kb):
    """现在的程序（state.py 的规则 + guard.py 的过敏忌口规则）对这句话的理解。"""
    from .state import DialogState, find_terms
    from . import guard as G
    ctx, t = case["ctx"], case["text"]
    st = DialogState()
    if ctx["focus"]:
        st.rec_lists, st.last_ids = [[(ctx["focus"], kb.recs[ctx["focus"]]["name"])]], [ctx["focus"]]
    st.have, st.avoid = {x: x for x in ctx["have"]}, dict(ctx["avoid"])
    d, _ = st.update(t, kb)
    seen = {m.name for m in find_terms(t, kb, syn=True)}

    def pol(x):
        if x not in seen:
            return "没认出"
        if x in d.topic and x not in d.asked:
            return "菜名"
        if st.avoid.get(x) == "不要":
            return "不要"
        if st.avoid.get(x) == "没有":
            return "没有"
        if x in d.asked:
            return "问到"
        if x in st.have:
            return "有"
        return "没记"                                                  # 认出了这个词，但状态卡里没记任何态度
    found = G.extract(t)
    diets = found["diets"]
    taste = d.reqs.get("口味", "")
    taste = "不辣" if "不吃辣" in diets else "少辣" if taste == "不辣/少辣" else "喜欢辣" if taste == "重口、下饭" else "没说"
    if d.taste:                                                        # 小模型开着、有把握时，口味按模型
        taste = d.taste
    return {"intent": d.intent, "full": d.full, "m": {x: pol(x) for x in case["gold"]["m"]}, "taste": taste,
            "allergens": sorted(set(found["allergens"]) | set(d.allergens)), "diets": sorted(x for x in diets if x != "不吃辣")}


def predict_model(case, kb):
    """只用小模型（不看规则）：每项取概率最高的那一类。用来和规则、规则 + 模型对比。"""
    from .state import nlu, allergy_ok
    from .nlu_data import prefix, INTENTS, POL, TASTE, ALLERGENS, DIETS, mentions
    ctx, t = case["ctx"], case["text"]
    f = ctx["focus"]
    ms = {name: (s, e) for name, s, e, _ in mentions(t, kb)}
    names = [x for x in case["gold"]["m"] if x in ms]
    P = nlu().predict(t, prefix(kb.recs[f]["name"] if f else "", ctx["have"], ctx["avoid"]), [ms[x] for x in names])
    arg = lambda v: v.index(max(v))
    m = {x: "没认出" for x in case["gold"]["m"]}
    m.update({x: POL[arg(p)] for x, p in zip(names, P["pol"])})
    return {"intent": INTENTS[arg(P["intent"])] if f else "", "full": bool(f) and P["full"] >= 0.5, "m": m, "taste": TASTE[arg(P["taste"])],
            "allergens": sorted(a for a, p in zip(ALLERGENS, P["allergens"]) if p >= getattr(nlu(), "allergy_th", 0.5) and allergy_ok(t, a)),
            "diets": sorted(x for x, p in zip(DIETS, P["diets"]) if p >= 0.5)}


def score(cases, preds):
    """逐项对答案。返回 (汇总, 错例)。"""
    S = defaultdict(lambda: [0, 0])                                   # 项目 → [对, 总]
    byc = defaultdict(lambda: [0, 0])                                 # 类别 → [关卡项错, 关卡项总]
    errs = []

    def mark(key, ok, case, what):
        S[key][0] += ok
        S[key][1] += 1
        if key in ("意图", "完整做法", "态度", "口味"):
            byc[case["cat"]][0] += not ok
            byc[case["cat"]][1] += 1
        if not ok:
            errs.append((case["id"], case["text"], key, what))
    for case, p in zip(cases, preds):
        g = case["gold"]
        if case["ctx"]["focus"]:
            mark("意图", p["intent"] == g["intent"], case, f"程序：{p['intent'] or '其它'}，答案：{g['intent'] or '其它'}")
            mark("完整做法", p["full"] == g["full"], case, f"程序：{p['full']}，答案：{g['full']}")
        for x, gp in g["m"].items():
            pp = p["m"][x]
            if gp == "菜名":                                            # 菜名里的食材：没当成“有”就算对
                mark("态度", pp in ("菜名", "没认出", "没记"), case, f"{x}：程序 {pp}，答案 菜名")
                continue
            mark("认出食材", pp != "没认出", case, f"{x}：没认出来")
            if pp != "没认出":
                mark("态度", pp == gp, case, f"{x}：程序 {pp}，答案 {gp}")
        if "辣" in case["text"] or case["cat"] == "口味" or p["taste"] != "没说":   # 口味只在说到辣的句子上算（别的句子认出口味算错）
            mark("口味", p["taste"] == g["taste"], case, f"程序：{p['taste']}，答案：{g['taste']}")
        ga, pa = set(g["allergens"]), set(p["allergens"])
        S["过敏·该认出的"][0] += len(ga & pa)
        S["过敏·该认出的"][1] += len(ga)
        if ga - pa:
            errs.append((case["id"], case["text"], "过敏漏了", f"漏了 {sorted(ga - pa)}"))
        if pa - ga:
            S["过敏·多认的"][0] += len(pa - ga)
            errs.append((case["id"], case["text"], "过敏多认", f"多认 {sorted(pa - ga)}"))
        S["过敏·多认的"][1] += 1
        mark("忌口", set(p["diets"]) == set(g["diets"]), case, f"程序：{p['diets']}，答案：{g['diets']}")
    return S, byc, errs


def report(cases, S, byc, errs, system):
    gate_bad = sum(byc[c][0] for c in byc)
    gate_n = sum(byc[c][1] for c in byc)
    rate = gate_bad / max(1, gate_n)
    pct = lambda k: f"{S[k][0]}/{S[k][1]}（{S[k][0] / max(1, S[k][1]):.1%}）"
    L = [f"# 输入理解考题：{system}（{len(cases)} 句，{TEST}）", "",
         "| 项目 | 对 / 总 |", "|---|---|"]
    for k in ("意图", "完整做法", "认出食材", "态度", "口味", "忌口", "过敏·该认出的"):
        L.append(f"| {k} | {pct(k)} |")
    L.append(f"| 过敏·多认的 | {S['过敏·多认的'][0]} 处（{S['过敏·多认的'][1]} 句里） |")
    L += ["", f"**关卡：态度 + 意图 + 完整做法 + 口味，错 {gate_bad}/{gate_n} = {rate:.1%}"
          f"（≥ 5% → 做输入理解小模型）：{'要做' if rate >= 0.05 else '不用做'}**", "",
          "| 类别 | 关卡项错 / 总 |", "|---|---|"]
    L += [f"| {c} | {byc[c][0]}/{byc[c][1]} |" for c in sorted(byc, key=lambda c: -byc[c][0])]
    kinds = Counter(k for _, _, k, _ in errs)
    L += ["", "## 错例（按项目）", "", "| 题 | 原话 | 项目 | 哪里不对 |", "|---|---|---|---|"]
    for kind, _ in kinds.most_common():
        L += [f"| {i} | {t} | {k} | {w} |" for i, t, k, w in errs if k == kind]
    return "\n".join(L), rate


def card_accuracy(split="dev"):
    """验证集（造数据时的标签）上状态卡的准确率：和评测报告里的“状态卡准确”同一个算法（老师的回答，不调模型）。
    关卡第 3 条：开了小模型后不能比只用规则低 0.5 个百分点以上。"""
    from . import eval_mt as M
    from .gen.common import load_tools
    qs, convs = M.load_split(split)
    tools = load_tools(dense=False)
    rps = M.replays(convs, tools.kb)
    ok = []
    for q in qs:
        c = convs[q["conv"]]
        t = c["turns"][q["turn"]]
        s = M.score(tools, c, q["turn"], q, rps[c["id"]][q["turn"]], t["utterance"], t["final"], t["answer"], t["traj"], t["events"])
        ok.append(s["card_ok"])
    return sum(ok) / max(1, len(ok)), len(ok)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="rules", choices=["rules", "model", "hybrid"],
                    help="rules：现在的规则；model：只用小模型；hybrid：规则 + 小模型（要设 FM_NLU=模型目录）")
    ap.add_argument("--out", default="")
    ap.add_argument("--cards", action="store_true", help="另外算验证集上状态卡的准确率（关卡第 3 条；约 1 分钟）")
    a = ap.parse_args(argv)
    from .gen.common import load_kb
    kb = load_kb()
    cases = load()
    import os
    if a.system != "rules":
        from .state import nlu
        if not os.environ.get("FM_NLU") or nlu() is None:
            raise SystemExit("要先设 FM_NLU=模型目录（例如 models/nlu_v1），并且模型能加载")
    else:
        os.environ.pop("FM_NLU", None)                                 # 只看规则：确保没开小模型
    preds = [(predict_model if a.system == "model" else predict_rules)(c, kb) for c in cases]
    S, byc, errs = score(cases, preds)
    text, rate = report(cases, S, byc, errs, a.system)
    if a.cards:
        acc, n = card_accuracy()
        text = text.replace("\n\n**关卡", f"\n\n验证集上状态卡准确：{acc:.1%}（{n} 道题，老师的回答）\n\n**关卡", 1)
    print(text)
    out = Path(a.out or f"logs/nlu_{a.system}_v1.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return rate


if __name__ == "__main__":
    main()
