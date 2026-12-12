"""检索压力测试评测（离线，不花钱）：原来 3 类 + 5 类“脏”查询 + 2 类应拒答的查询。
- 所有分数只在“测试集”（按查询文本哈希分的一半）上报；拒答阈值只在“开发集”上选。
- 消融：逐个去掉 错字纠正 / 精确菜名通道 / 自适应权重，看各自贡献。
用法（项目根目录）：python -m agent.eval_stress data\\processed\\kb_merged.jsonl [--dense] [-o 输出.txt]"""
import sys, json, time, zlib
from pathlib import Path
from .retrieval import BM25, SearchEngine
from .eval_retrieval import build_queries
from .stress import build_stress

KINDS = ["名称", "改写", "描述", "打错字", "口语噪声", "长句", "简称", "长尾菜名"]
REJECT = ["库外菜", "无关问题"]


class Memo:
    """检索结果缓存：不同的方案常常查同一句话，算一次就够。"""
    def __init__(self, fn):
        self.fn, self.c = fn, {}

    def search(self, q, k=10):
        key = (q, k)
        if key not in self.c:
            self.c[key] = self.fn(q, k)
        return self.c[key]


def run(engine, Q):
    """返回每条查询的（类型，命中位置或 None，置信度，是否精确命中）。"""
    out = []
    for kind, q, rel in Q:
        ranked = [rid for rid, _ in engine.search(q, 10)]
        pos = next((i for i, rid in enumerate(ranked) if rid in rel), None) if rel else None
        last = getattr(engine, "last", {}) or {}
        out.append((kind, pos, last.get("confidence"), last.get("exact", False), last.get("level")))
    return out


def table(res, kinds):
    cells = []
    for kind in kinds:
        rows = [r for r in res if r[0] == kind]
        if not rows:
            continue
        r10 = sum(r[1] is not None for r in rows) / len(rows)
        mrr = sum(1 / (r[1] + 1) for r in rows if r[1] is not None) / len(rows)
        cells.append(f"{kind} {r10:.0%}/{mrr:.2f}")
    return " | ".join(cells)


def main():
    args = sys.argv[1:]
    outf = None
    use_dense = "--dense" in args
    args = [x for x in args if x != "--dense"]
    if "-o" in args:
        k = args.index("-o")
        outf, args = Path(args[k + 1]), args[:k] + args[k + 2:]
    recs = [json.loads(l) for l in open(args[0], encoding="utf-8") if l.strip()]
    lines = []
    P = lines.append
    t0 = time.time()
    bm = Memo(BM25(recs).search)
    dn = None
    if use_dense:
        from .dense import Dense
        dn = Memo(Dense(recs, cache_dir=str(Path(args[0]).parent)).search)
    Q = build_queries(recs) + build_stress(recs)
    dev = [q for q in Q if zlib.crc32(q[1].encode()) % 2 == 0]
    test = [q for q in Q if zlib.crc32(q[1].encode()) % 2 == 1]
    from collections import Counter
    P(f"知识库 {len(recs)} 道菜 | 查询 {len(Q)} 条（开发 {len(dev)} / 测试 {len(test)}）| 准备 {time.time() - t0:.0f} 秒")
    P("各类测试集条数：" + "  ".join(f"{k} {v}" for k, v in Counter(q[0] for q in test).items()))
    P("\n格式：类型 Recall@10/MRR@10（只在测试集上）")

    class Raw:                     # 不做任何处理的单路检索（对照）
        def __init__(self, s): self.s = s; self.last = {}
        def search(self, q, k=10): return self.s.search(q, k)

    systems = [("BM25（原始）", Raw(bm))]
    if dn:
        from .dense import rrf
        class RRF10:
            last = {}
            def search(self, q, k=10): return rrf(bm.search(q, 50), dn.search(q, 50), k=k, weights=[1.0, 10.0])
        systems += [("向量（原始）", Raw(dn)), ("加权 RRF w=10（原始）", RRF10())]
    full = SearchEngine(recs, bm, dn)
    systems += [("完整引擎", full),
                ("  去掉错字纠正", SearchEngine(recs, bm, dn, use_typo=False)),
                ("  去掉精确菜名通道", SearchEngine(recs, bm, dn, use_exact=False))]
    if dn:
        systems += [("  加上自适应权重（已默认关闭）", SearchEngine(recs, bm, dn, adaptive=True)),
                    ("  不用向量（BM25+纠错+精确）", SearchEngine(recs, bm, None))]
    for label, eng in systems:
        t0 = time.time()
        res = run(eng, [q for q in test if q[0] in KINDS])
        P(f"\n[{label}]  ({(time.time() - t0) / max(1, len(res)) * 1000:.0f} 毫秒/条)")
        P("  " + table(res, KINDS[:4]))
        P("  " + table(res, KINDS[4:]))

    # ---- 拒答：库外菜 / 无关问题 应该说“没有”；可检索的不应该被误拒
    P("\n—— 拒答（完整引擎）——")
    dres = run(full, dev)
    ans = [r for r in dres if r[0] in KINDS]
    rej = [r for r in dres if r[0] in REJECT]
    cands = sorted({r[2] for r in dres if r[2] is not None})
    def bal(th):
        keep = sum(1 for r in ans if r[3] or (r[2] or 0) >= th) / max(1, len(ans))
        refuse = sum(1 for r in rej if not r[3] and (r[2] or 0) < th) / max(1, len(rej))
        return (keep + refuse) / 2, keep, refuse
    best = max(cands, key=lambda th: bal(th)[0]) if cands else 0.0
    full.threshold = best
    tres = run(full, test)
    ans = [r for r in tres if r[0] in KINDS]
    keep = sum(1 for r in ans if r[3] or (r[2] or 0) >= best) / max(1, len(ans))
    P(f"阈值（开发集上选，最大化“可答保留率”和“应拒拒答率”的平均）= {best:.3f}")
    P(f"测试集：可检索的查询保留 {keep:.1%}")
    for kind in REJECT:
        rows = [r for r in tres if r[0] == kind]
        if rows:
            ok = sum(1 for r in rows if not r[3] and (r[2] or 0) < best) / len(rows)
            P(f"测试集：{kind} 正确拒答 {ok:.0%}（{len(rows)} 条）")
    # 三档：找到了 / 只有相近的 / 拒答
    P("\n—— 三档判断（测试集，每类各占多少）——")
    for kind in KINDS + REJECT:
        rows = [r for r in tres if r[0] == kind]
        if rows:
            c = Counter(r[4] for r in rows)
            P(f"  {kind}（{len(rows)}）：" + "  ".join(f"{lv} {c.get(lv, 0) / len(rows):.0%}" for lv in ("找到了", "只有相近的", "库里没有", "无关")))
    ok_out = [r for r in tres if r[0] == "库外菜"]
    ok_off = [r for r in tres if r[0] == "无关问题"]
    ans = [r for r in tres if r[0] in KINDS]
    P(f"\n小结：可答的判成“找到了/只有相近的” {sum(r[4] in ('找到了', '只有相近的') for r in ans) / max(1, len(ans)):.1%}"
      f" | 库外菜判成“只有相近的/库里没有” {sum(r[4] in ('只有相近的', '库里没有') for r in ok_out) / max(1, len(ok_out)):.0%}"
      f" | 无关问题判成“无关” {sum(r[4] == '无关' for r in ok_off) / max(1, len(ok_off)):.0%}")
    P("\n库外菜 / 无关问题 逐条（测试集）：")
    names = {r["id"]: r.get("name", "") for r in recs}
    for kind, q, rel in test:
        if kind in REJECT:
            top = full.search(q, 3)
            P(f"  [{kind}] {q} -> {full.last['level']}（相似度 {full.last['confidence'] or 0:.2f}）| 第一名：{names.get(top[0][0], '') if top else '无'}")
    text = "\n".join(lines)
    if outf:
        outf.write_text(text, encoding="utf-8")
        print(f"已写入 {outf}（UTF-8）")
    else:
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
        print(text)


if __name__ == "__main__":
    main()
