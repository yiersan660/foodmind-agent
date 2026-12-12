"""精选菜谱 第 1 步：定出“200 道常见菜”清单，并标出 HowToCook 里有没有对应的版本。
思路：一道菜在下厨房被上传的版本越多，说明越常见（版本数 = 热度）。
- 下厨房的 dish 字段是粗分组，混着“宝宝辅食/空气炸锅/焦糖/潮汕”这类分类词：
  用“菜名纯度”过滤——这一组里清洗后的菜名基本就是 dish（包含它、最多多 3 个字）的比例（真菜名如“韭菜盒子”很高，分类词接近 0）。
- HowToCook 对应：同名 > HowToCook 菜名包含它 > 它包含 HowToCook 菜名（≥3 字）。只是候选，人工在表里确认。
输出 data/lexicon/curated_dishes.csv（utf-8-sig，Excel 直接打开），人工改“保留”“HowToCook_id”两列。
用法：python -m agent.build_curated [kb路径]"""
import json, re, sys, csv, collections
from pathlib import Path

OUT = Path("data/lexicon/curated_dishes.csv")
NOT_DISH = set("宝宝辅食 空气炸锅 电饭锅版 减脂餐 烧烤 潮汕 鲜肉 蜜汁 焦糖 香果 杂蔬 秋梨 全麦面 豆角 Unknown 早餐 便当 下饭菜 家常菜 快手菜 甜品 小吃 素菜 凉菜 汤".split())
def same_key(d):
    """同一道菜的不同叫法归成一个键：西红柿=番茄、鸡蛋=蛋、古早味=古早、咕噜=咕咾。"""
    return d.replace("西红柿", "番茄").replace("鸡蛋", "蛋").replace("古早味", "古早").replace("咕噜", "咕咾")


FLUFF = re.compile(r"(的做法|家常版?|简单版?|简易版?|懒人版?|快手|超好吃的?|好吃的?|零失败|新手|正宗|自制|私房|版$)")


def clean_name(n):
    n = re.sub(r"[（(【\[「《].*?[）)】\]」》]", "", n or "")
    n = re.sub(r"[^一-龥A-Za-z]", "", n)
    return FLUFF.sub("", n).strip()


def main(kb_path="data/processed/kb_merged.jsonl", n=200):
    groups, htc = collections.defaultdict(list), {}
    for l in open(kb_path, encoding="utf-8"):
        r = json.loads(l)
        if r.get("source") == "howtocook":
            htc[r["id"]] = r["name"]
        else:
            groups[r.get("dish") or "Unknown"].append(r)
    rows = []
    for d, rs in groups.items():
        if d in NOT_DISH or len(d) < 2 or len(rs) < 5:
            continue
        names = [clean_name(r["name"]) for r in rs]
        purity = sum(1 for c in names if d in c and len(c) <= len(d) + 3) / len(rs)   # 菜名基本就是它（允许 3 个字的修饰）
        cands = [(0, i, nm) for i, nm in htc.items() if same_key(nm) == same_key(d)] + \
                [(1, i, nm) for i, nm in htc.items() if same_key(nm) != same_key(d) and nm.endswith(d)] + \
                [(2, i, nm) for i, nm in htc.items() if same_key(nm) != same_key(d) and len(nm) >= 3 and nm in d] + \
                [(3, i, nm) for i, nm in htc.items() if same_key(nm) != same_key(d) and d in nm and not nm.endswith(d)]       # 只作参考，不自动对应
        cands.sort(key=lambda x: (x[0], len(x[2])))
        auto = [c for c in cands if c[0] < 3]
        rows.append({"菜名": d, "下厨房版本数": len(rs), "菜名纯度": round(purity, 2),
                     "HowToCook_id": auto[0][1] if auto else "", "HowToCook菜名": auto[0][2] if auto else "",
                     "匹配方式": ["同名", "HowToCook是它的一种做法", "它含HowToCook名"][auto[0][0]] if auto else "无",
                     "其它HowToCook候选": " / ".join(c[2] for c in cands if not auto or c[1] != auto[0][1])[:60],
                     "保留": "", "备注": "", "下厨房示例": " / ".join(r["name"][:16] for r in rs[:3])})
    # 纯度太低的多半是分类词：放到最后、默认不保留
    good = sorted([r for r in rows if r["菜名纯度"] >= 0.30], key=lambda r: -r["下厨房版本数"])
    bad = sorted([r for r in rows if r["菜名纯度"] < 0.30], key=lambda r: -r["下厨房版本数"])
    for i, r in enumerate(good):
        r["保留"] = "是" if i < n else ""
    for r in bad:
        r["备注"] = "菜名纯度低，可能是分类词"
    key = same_key
    first = {}
    for r in good:                                              # 同一道菜的不同叫法（番茄炒蛋 / 西红柿炒鸡蛋）：提示人工合并
        k = key(r["菜名"])
        if k in first:
            r["备注"] = f"可能和「{first[k]}」重复，建议合并"
        else:
            first[k] = r["菜名"]
    for r in good:
        if r["匹配方式"] == "HowToCook是它的一种做法":
            r["备注"] = (r["备注"] + "；" if r["备注"] else "") + "HowToCook 是一种特定做法，请确认能否代表"
    allrows = good[:n + 50] + bad[:30]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    top = good[:n]
    has = sum(1 for r in top if r["HowToCook_id"])
    by = collections.Counter(r["匹配方式"] for r in top)
    print(f"候选菜名 {len(rows)} 个；纯度 ≥0.30 的 {len(good)} 个；取前 {n} 道（第 {n} 名有 {top[-1]['下厨房版本数']} 个版本）")
    print(f"前 {n} 道里有 HowToCook 候选：{has} 道 {dict(by)}")
    print(f"已写出 {OUT}（前 {n} 道“保留=是”，另附 50 道备选 + {min(30, len(bad))} 个疑似分类词）")


if __name__ == "__main__":
    main(*sys.argv[1:2])
