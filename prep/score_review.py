"""统计人工复核结果。用法： python score_review.py parse_review_v4_320.csv
名称准确率 = 名称对错列里“对”/（对+错），只统计 status=ok 的行；分类准确率同理按分类对错列。
Excel 另存后可能是 GBK，这里自动兜底。"""
import csv, sys, collections, glob, os

def read(p):
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(p, encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    raise SystemExit("读不了这个文件的编码")

BLANK_OK = "--blank-ok" in sys.argv          # 只标了“错”、其余留空时：ok 行名称列空白按“对”，comment/header/equipment 行分类列空白按“对”
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]


def find_csv():
    if ARGS:
        return ARGS[0]
    for pat in ("parse_review_v4_320.csv", "data/processed/parse_review_v4_320.csv", "data/processed/parse_review*.csv", "parse_review*.csv"):
        hit = sorted(glob.glob(pat), key=os.path.getmtime)
        if hit:
            print("使用复核表:", hit[-1])
            return hit[-1]
    raise SystemExit("找不到复核表。用法: python score_review.py 你的复核表.csv")

rows = read(find_csv())
if BLANK_OK:
    for x in rows:
        if x["status"] == "ok" and not x.get("名称对错(对/错)", "").strip():
            x["名称对错(对/错)"] = "对"
        if x["status"] in ("comment", "header", "equipment", "ratio") and not x.get("分类对错(对/错)", "").strip():
            x["分类对错(对/错)"] = "对"
    print("（--blank-ok：空白已按“对”计）")
def rate(rows, col, only_ok=False):
    r = [x for x in rows if x.get(col, "").strip() in ("对", "错") and (not only_ok or x["status"] == "ok")]
    good = sum(1 for x in r if x[col].strip() == "对")
    return good, len(r)
g, n = rate(rows, "名称对错(对/错)", True)
print(f"名称准确率(ok 行): {g}/{n} = {g / n * 100:.1f}%   （目标 ≥95%）" if n else "名称列还没标")
g, n = rate(rows, "分类对错(对/错)")
print(f"分类准确率(全部行): {g}/{n} = {g / n * 100:.1f}%" if n else "分类列还没标")
by = collections.defaultdict(lambda: [0, 0])
for x in rows:
    if x.get("分类对错(对/错)", "").strip() in ("对", "错"):
        by[x["status"]][1] += 1
        by[x["status"]][0] += x["分类对错(对/错)"].strip() == "对"
for k, (a, b) in by.items():
    print(f"  {k}: {a}/{b}")
print("错例：")
for x in rows:
    if "错" in (x.get("名称对错(对/错)", "") + x.get("分类对错(对/错)", "")):
        print("  ", x["raw"], "->", x["name"], x["status"])
