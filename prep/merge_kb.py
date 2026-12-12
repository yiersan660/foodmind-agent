"""把 XiaChuFang(B 层) 和 HowToCook(A 层) 合并成一份知识库：data\\processed\\kb_merged.jsonl
用法（项目根目录）：python merge_kb.py
        python merge_kb.py [xcf.jsonl] [htc.jsonl] [输出.jsonl]
每条记录补上 source 字段（xiachufang / howtocook）；id 重复保留先出现的（A 层优先）。"""
import sys, json, collections
from pathlib import Path

P = Path("data/processed")
xcf = Path(sys.argv[1]) if len(sys.argv) > 1 else P / "clean_sample_v4.jsonl"
htc = Path(sys.argv[2]) if len(sys.argv) > 2 else P / "htc_recipes.jsonl"
out = Path(sys.argv[3]) if len(sys.argv) > 3 else P / "kb_merged.jsonl"

for f in (xcf, htc):
    if not f.exists():
        raise SystemExit(f"找不到 {f}")

recs, seen, dup = [], set(), 0
for src, f in (("howtocook", htc), ("xiachufang", xcf)):          # A 层先写，重复 id 时保留 A
    n = 0
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        r.setdefault("source", src)
        if r["id"] in seen:
            dup += 1
            continue
        seen.add(r["id"])
        recs.append(r)
        n += 1
    print(f"{src:11}: {n} 道菜  ({f.name})")

with open(out, "w", encoding="utf-8") as g:
    for r in recs:
        g.write(json.dumps(r, ensure_ascii=False) + "\n")

names = collections.Counter(it["name"] for r in recs for it in r.get("ingredients", []) if it.get("name"))
by = collections.Counter(r["source"] for r in recs)
print(f"合并: {len(recs)} 道菜 | 重复 id 跳过 {dup} | 不同食材名 {len(names)} | 各来源 {dict(by)}")
print("输出:", out)
