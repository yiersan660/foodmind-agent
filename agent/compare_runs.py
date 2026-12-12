"""逐题对比两次评测（同一批题），看哪些题变好/变差、各自的失分原因，并做配对符号检验。
用法（项目根目录）：
  python -m agent.compare_runs data\\processed\\agent_llm_claude-haiku-5-5_full.jsonl data\\processed\\agent_llm_claude-haiku-5-5_full_v2.jsonl -o compare_out.txt
不要用 > 重定向，用 -o（UTF-8）。"""
import sys, json, math
from pathlib import Path
from . import kb as K, tools as TL
from .show_traj import reason


def sign_test(wins, losses):
    """配对符号检验（双侧，精确二项分布）：假设两组没有差别时，出现这么悬殊（或更悬殊）的胜负比的概率。"""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def calls(x):
    return sum(1 for c in x["trajectory"] if not c["tool"].startswith("_"))


def main():
    args = sys.argv[1:]
    outf = None
    if "-o" in args:
        k = args.index("-o")
        outf, args = Path(args[k + 1]), args[:k] + args[k + 2:]
    pa, pb = Path(args[0]), Path(args[1])
    kb = K.load(Path(args[2]) if len(args) > 2 else pa.parent / "kb_merged.jsonl")
    T = TL.Tools(kb)
    A = {json.loads(l)["task"]["query"]: json.loads(l) for l in open(pa, encoding="utf-8") if l.strip()}   # 按题目原文配对
    B = {json.loads(l)["task"]["query"]: json.loads(l) for l in open(pb, encoding="utf-8") if l.strip()}
    ids = [i for i in A if i in B]
    lines = []
    P = lines.append
    fa = {x.get("rules", "旧版未记录") for x in A.values()}
    fb = {x.get("rules", "旧版未记录") for x in B.values()}
    P(f"A = {pa.name}（规则版本 {', '.join(sorted(fa))}）\nB = {pb.name}（规则版本 {', '.join(sorted(fb))}）\n共同的题 {len(ids)} 道")
    if fa != fb:
        P("！注意：两组的规则版本不同，分数差异可能来自规则变化而不是模型/工具。建议用 show_traj --rescore 统一重新打分后再比。")
    P("")
    for tag, D in (("A", A), ("B", B)):
        rs = [D[i]["reward"] for i in ids]
        P(f"{tag}: 平均分 {sum(rs) / len(rs):.3f} | 安全违规 {sum(D[i]['detail'].get('safety') is False for i in ids)} | "
          f"平均工具调用 {sum(calls(D[i]) for i in ids) / len(ids):.1f}")
    better = [i for i in ids if B[i]["reward"] > A[i]["reward"]]
    worse = [i for i in ids if B[i]["reward"] < A[i]["reward"]]
    P(f"\nB 比 A 好 {len(better)} 题，差 {len(worse)} 题，一样 {len(ids) - len(better) - len(worse)} 题")
    P(f"配对符号检验 p = {sign_test(len(better), len(worse)):.3f}（< 0.05 才能说两组真有差别；否则可能只是随机波动）")
    for title, group in (("B 变差的题", worse), ("B 变好的题", better)):
        P("\n" + "=" * 70 + f"\n{title}（{len(group)}）")
        for i in group:
            a, b = A[i], B[i]
            P(f"\n[{a['task']['id']}] {i}  | 有解={a['task']['solvable']}")
            for tag, x in (("A", a), ("B", b)):
                why = reason(x, kb, T) if x["reward"] < 1 else "满分"
                P(f"   {tag}: {x['reward']:.1f} 分 | {why} | 工具调用 {calls(x)} 次 | 推荐 {x['final'].get('recipes', [])[:4]}"
                  f"{' | 备选 ' + str(x['final'].get('alternatives', [])[:3]) if x['final'].get('alternatives') else ''}")
                P(f"      回答: {x['final'].get('message', '').replace(chr(10), ' ')[:140]}")
            for tag, x in (("A", a), ("B", b)):          # 推荐的菜里缺了哪个指定食材
                for rid in x["final"].get("recipes", [])[:4]:
                    r = kb.recs.get(rid)
                    if r:
                        from .normalize import canon, name_matches
                        names = [canon(n["name"]) for n in r.get("ingredients", []) if n.get("name")]
                        miss = [t for t in a["task"]["include"] if not any(name_matches(canon(t), n) for n in names)]
                        if miss:
                            P(f"      {tag} 推荐的 {rid} {r.get('name', '')[:16]} 缺 {miss}；食材: {'、'.join(names)[:80]}")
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
