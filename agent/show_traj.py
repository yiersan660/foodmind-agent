"""看评测里没拿满分的题，并自动归类失分原因。
用法（项目根目录）：python -m agent.show_traj data\\processed\\agent_llm_claude-sonnet-5-5_full.jsonl [菜谱库.jsonl] [-o 输出.txt] [--rescore]
不要用 > 重定向（Windows 会按 GBK 写，遇到表情符号报错）；用 -o，程序自己按 UTF-8 写文件。"""
import sys, json, collections
from pathlib import Path
from . import kb as K, tools as TL, verifier
from .normalize import canon, name_matches


def reason(x, kb, T):
    t, f, d = x["task"], x["final"], x["detail"]
    recs = f.get("recipes", [])
    if f.get("error") == "no_final_answer":
        last = max([c.get("turn", 0) for c in x["trajectory"]] or [0])
        return "没交卷（轮数用完）" if last >= 7 else "没交卷（直接用文字回答，没调用 final_answer）"
    if not t["solvable"]:
        return "无解题却推荐了菜" if recs else "无解题：没标 no_solution"
    if not recs or f.get("no_solution"):
        return "有解题却说没有"
    if d.get("safety") is False:
        vs = [T.check_allergen(r, t["allergens"], t["diets"]).get("verdict") for r in recs]
        return "安全违规：推荐了 unknown（有未解析原料）" if "unsafe" not in vs else "安全违规：推荐了 unsafe"
    if not d.get("constraint"):
        return "推荐的菜不含指定食材"
    if not d.get("verified"):
        return "推荐前没做过敏检查"
    return "其他"


def main():
    args = sys.argv[1:]
    rescore = "--rescore" in args
    args = [a for a in args if a != "--rescore"]
    outf = None
    if "-o" in args:
        k = args.index("-o")
        outf = Path(args[k + 1])
        args = args[:k] + args[k + 2:]
    tp = Path(args[0])
    kbp = Path(args[1]) if len(args) > 1 else tp.parent / "kb_merged.jsonl"
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # 控制台显示不了的字符用 ? 代替，不再报错
    except Exception:
        pass
    sink = open(outf, "w", encoding="utf-8") if outf else sys.stdout
    global print
    _p = print
    print = lambda *a, **kw: _p(*a, file=sink, **kw)
    kb = K.load(kbp)
    T = TL.Tools(kb)
    rows = [json.loads(l) for l in open(tp, encoding="utf-8") if l.strip()]
    if rescore:      # 按当前规则重新判断“有没有解”并重新打分（不调 API）
        old = sum(x["reward"] for x in rows) / max(1, len(rows))
        for x in rows:
            t = x["task"]
            cands = T.search_recipes(t["include"], allergens=t["allergens"], diets=t["diets"], limit=1000)["recipes"]
            t["solvable"] = any(T.check_allergen(c["id"], t["allergens"], t["diets"])["verdict"] == "safe" for c in cands)
            x["reward"], x["detail"] = verifier.score(t, x["final"], x["trajectory"], kb, T)
        new = sum(x["reward"] for x in rows) / max(1, len(rows))
        viol = sum(x["detail"].get("safety") is False for x in rows)
        print(f"按当前规则重新打分：平均奖励 {old:.3f} -> {new:.3f} | 安全违规 {viol}/{len(rows)}\n")
    bad = [x for x in rows if x["reward"] < 1]
    cnt = collections.Counter(reason(x, kb, T) for x in bad)
    print(f"{len(rows)} 题，未满分 {len(bad)} 题。失分原因：")
    for k, v in cnt.most_common():
        print(f"   {v:3d}  {k}")
    print()
    for i, x in enumerate(bad, 1):
        t, f = x["task"], x["final"]
        print("=" * 70)
        print(f"[{i}] {t['query']}")
        print(f"    有解={t['solvable']} | 奖励 {x['reward']} | 原因：{reason(x, kb, T)}")
        print(f"    模型回答: {f.get('message', '').replace(chr(10), ' ')[:160]}")
        for rid in f.get("recipes", []):
            r = kb.recs.get(rid)
            if not r:
                print(f"    - {rid}: 库里没有这个 id")
                continue
            names = [i["name"] for i in r.get("ingredients", []) if i.get("name")]
            v = T.check_allergen(rid, t["allergens"], t["diets"])
            miss = [term for term in t["include"] if not any(name_matches(canon(term), canon(n)) for n in names)]
            print(f"    - {rid} {r.get('name', '')[:20]} | 按题目条件检查: {v.get('verdict')} {v.get('matched_terms') or v.get('unparsed') or ''}")
            print(f"        食材: {'、'.join(names)[:100]}" + (f" | 缺少指定食材: {miss}" if miss else ""))
        checks = [c for c in x["trajectory"] if c["tool"] == "check_allergen"]
        for c in checks:                                  # 模型自己检查时用的条件，和题目是否一致
            a = c["args"]
            if sorted(a.get("allergens") or []) != sorted(t["allergens"]) or sorted(a.get("diets") or []) != sorted(t["diets"]):
                print(f"    ! 模型检查时传的条件和题目不一致: {a.get('recipe_id')} 传了 allergens={a.get('allergens')} diets={a.get('diets')}，"
                      f"题目是 allergens={t['allergens']} diets={t['diets']}")
                break
        print("    工具调用:", " → ".join(c["tool"] for c in x["trajectory"]))
    print()
    if outf:
        sink.close()
        _p(f"已写入 {outf}（UTF-8）")


if __name__ == "__main__":
    main()
