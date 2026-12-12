import json, re, random, collections
from pathlib import Path

SRC = Path(r"D:\project\Cook Agent\data\raw\XFC\recipe_corpus_full.json")
OUT = Path(r"D:\project\Cook Agent\data\interim")
OUT.mkdir(parents=True, exist_ok=True)

random.seed(42)
SAMPLE_N = 50000
QTY = re.compile(r"^\s*(?:\d+(?:\.\d+)?(?:/\d+)?|[半一二两三四五六七八九十]+)")

n = bad = 0
keys = collections.Counter()
empty = collections.Counter()
dish_unknown = 0
dishes = set()
ing_cnt, step_cnt, step_chars = [], [], []
unit1, unit2 = collections.Counter(), collections.Counter()
total_ing = no_qty = 0
reservoir = []

with open(SRC, encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            bad += 1
            continue
        n += 1
        keys.update(r.keys())
        for k in ("name", "dish", "description", "recipeIngredient", "recipeInstructions", "keywords"):
            if not r.get(k):
                empty[k] += 1
        if r.get("dish") == "Unknown":
            dish_unknown += 1
        elif r.get("dish"):
            dishes.add(r["dish"])

        ings = r.get("recipeIngredient")
        ings = ings if isinstance(ings, list) else []
        steps = r.get("recipeInstructions")
        steps = steps if isinstance(steps, list) else []
        ing_cnt.append(len(ings))
        step_cnt.append(len(steps))
        step_chars.append(sum(len(s) for s in steps if isinstance(s, str)))

        for s in ings:
            if not isinstance(s, str):
                continue
            total_ing += 1
            m = QTY.match(s)
            if not m:
                no_qty += 1
            else:
                rest = s[m.end():]
                unit1[rest[:1]] += 1
                unit2[rest[:2]] += 1

        # 蓄水池抽样
        if len(reservoir) < SAMPLE_N:
            reservoir.append(r)
        else:
            j = random.randint(0, n - 1)
            if j < SAMPLE_N:
                reservoir[j] = r

def pct(xs):
    xs = sorted(xs)
    return {p: xs[min(len(xs) - 1, int(len(xs) * p / 100))] for p in (5, 25, 50, 75, 95, 99)}

print("总记录数:", n, "| 解析失败行数:", bad)
print("字段集合:", dict(keys))
print("空值数量:", dict(empty))
print("dish=Unknown:", dish_unknown, "| 不同的 dish 数:", len(dishes))
print("食材条数分位:", pct(ing_cnt))
print("步骤条数分位:", pct(step_cnt))
print("步骤总字数分位:", pct(step_chars))
print("食材总数:", total_ing, "| 开头没有数量的:", no_qty)
print("数量后第1个字 Top40:", unit1.most_common(40))
print("数量后前2个字 Top40:", unit2.most_common(40))

with open(OUT / "sample_50k.jsonl", "w", encoding="utf-8") as g:
    for r in reservoir:
        g.write(json.dumps(r, ensure_ascii=False) + "\n")

print("\n--- 随机 3 条完整记录 ---")
for r in random.sample(reservoir, 3):
    print(json.dumps(r, ensure_ascii=False)[:1200])
    print()