"""F1 检索的离线评测（不调 API、不花钱）。
用 HowToCook 的菜自动造三类查询，正确答案 = 这道 HowToCook 菜 + 知识库里菜名包含同一菜名的菜：
  名称：  “红烧排骨怎么做”
  改写：  “排骨红烧怎么做”（菜名前后两半调换——用户说法和菜名不完全一样）
  描述：  菜谱简介的第一句，去掉菜名（用户只记得特点、不记得名字）
指标：Recall@10（前 10 个里有没有正确答案）、MRR@10（第一个正确答案排第几，取倒数再平均；越接近 1 越好）。
用法（项目根目录）：python -m agent.eval_retrieval data\\processed\\kb_merged.jsonl [-o 输出.txt] [--dense]
  --dense：加上向量检索和 BM25+向量（RRF 融合）两组（需要 pip install sentence-transformers）"""
import sys, json, re, time, random
from pathlib import Path
from .normalize import canon
from .retrieval import BM25, name_substring_search


def first_sentence(desc, name):
    d = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", desc or "").strip()
    d = re.split(r"[。！!？?\n]", d)[0]
    for n in {name, canon(name)}:
        d = d.replace(n, "")
    d = re.sub(r"^(这是|是)?一道", "", d.strip("，, "))
    return d if len(d) >= 8 else ""


def build_queries(recs):
    by_name = {}
    for r in recs:
        by_name.setdefault(canon(r.get("name") or ""), []).append(r["id"])
    names = list(by_name)
    Q = []
    for r in recs:
        if r.get("source") != "howtocook":
            continue
        n = canon(r.get("name") or "")
        if len(n) < 2:
            continue
        rel = {r["id"]} | {i for nm in names if n in nm for i in by_name[nm]}
        Q.append(("名称", f"{r['name']}怎么做", rel))
        if len(n) >= 4:
            h = len(n) // 2
            Q.append(("改写", f"{n[h:]}{n[:h]}怎么做", rel))
        d = first_sentence(r.get("description"), r.get("name") or "")
        if d:
            Q.append(("描述", d, rel))
    return Q


def evaluate(search, Q, k=10):
    out = {}
    for kind in ("名称", "改写", "描述"):
        qs = [q for q in Q if q[0] == kind]
        hit = mrr = 0.0
        for _, q, rel in qs:
            ranked = [rid for rid, _ in search(q, k)]
            pos = next((i for i, rid in enumerate(ranked) if rid in rel), None)
            hit += pos is not None
            mrr += 1 / (pos + 1) if pos is not None else 0
        out[kind] = (len(qs), hit / max(1, len(qs)), mrr / max(1, len(qs)))
    return out


def main():
    args = sys.argv[1:]
    outf = None
    use_dense = "--dense" in args
    args = [x for x in args if x != "--dense"]
    if "-o" in args:
        k = args.index("-o")
        outf, args = Path(args[k + 1]), args[:k] + args[k + 2:]
    recs = [json.loads(l) for l in open(args[0], encoding="utf-8") if l.strip()]
    by_id = {r["id"]: r for r in recs}
    t0 = time.time()
    bm = BM25(recs)
    t_build = time.time() - t0
    Q = build_queries(recs)
    lines = [f"知识库 {len(recs)} 道菜 | 建索引 {t_build:.0f} 秒 | 查询 {len(Q)} 条"]
    systems = [("菜名子串（对照）", lambda q, k: name_substring_search(by_id, q, k)), ("BM25", bm.search)]
    if use_dense:
        from .dense import Dense, Hybrid, rrf
        t0 = time.time()
        dn = Dense(recs, cache_dir=str(Path(args[0]).parent))
        lines.append(f"向量索引 {time.time() - t0:.0f} 秒（第一次要算全部向量，之后读缓存）")
        systems += [("向量（bge-small-zh）", dn.search), ("BM25 + 向量（等权 RRF）", Hybrid(bm, dn).search)]
        # 加权 RRF：只在“开发集”（一半的菜）上选权重，在另一半“测试集”上报分数，避免对着考题调参
        import zlib
        dev = [q for q in Q if zlib.crc32(q[1][:6].encode()) % 2 == 0]
        test = [q for q in Q if zlib.crc32(q[1][:6].encode()) % 2 == 1]
        cache = {}
        bm_top = {q: bm.search(q, 50) for _, q, _ in Q}            # 两路结果先算好，调权重时只重算融合
        dn_top = {q: dn.search(q, 50) for _, q, _ in Q}
        def fused(w):
            return lambda q, k: rrf(bm_top[q], dn_top[q], k=k, weights=[1.0, w])
        def avg_mrr(res):
            return sum(m for _, _, m in res.values()) / len(res)
        grid = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
        scores = {w: avg_mrr(evaluate(fused(w), dev)) for w in grid}
        best = max(grid, key=lambda w: scores[w])
        lines.append("\n加权 RRF 选权重（开发集，三类平均 MRR）：" + "  ".join(f"w={w:g}:{scores[w]:.3f}" for w in grid) + f"  -> 选 w={best:g}")
        lines.append("以下四组都只在“测试集”（另一半）上报分数：")
        systems_test = [("BM25", bm.search), ("向量", dn.search), ("等权 RRF", fused(1.0)), (f"加权 RRF（w={best:g}）", fused(best))]
        for label, fn in systems_test:
            res = evaluate(fn, test)
            lines.append(f"  [{label}] " + " | ".join(f"{kind} R@10 {r10:.1%} MRR {mrr:.3f}" for kind, (n, r10, mrr) in res.items()))
        systems = systems[:2]                                      # 下面完整表只再打印对照组和 BM25，避免重复计算
        lines.append("")
    for label, fn in systems:
        t0 = time.time()
        res = evaluate(fn, Q)
        dt = (time.time() - t0) / max(1, len(Q)) * 1000
        lines.append(f"\n[{label}] 每条查询 {dt:.0f} 毫秒")
        for kind, (n, r10, mrr) in res.items():
            lines.append(f"  {kind}（{n} 条）  Recall@10 {r10:.1%}  MRR@10 {mrr:.3f}")
    random.seed(0)
    lines.append("\n例子（BM25 前 3）：")
    for kind in ("改写", "描述"):
        for _, q, rel in random.sample([x for x in Q if x[0] == kind], 3):
            top = bm.search(q, 3)
            lines.append(f"  [{kind}] {q[:40]}")
            for rid, s in top:
                lines.append(f"      {'✓' if rid in rel else '✗'} {by_id[rid].get('name', '')[:24]}  ({s:.1f})")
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
