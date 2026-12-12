"""精选菜谱优先：问到“常见菜”时，优先用 HowToCook 的版本（用量精确、经过社区审核）。
对应关系来自人工核对过的 data/lexicon/curated_dishes.csv（“保留=是”且填了 HowToCook_id 的行）；
表里没有时，HowToCook 里菜名完全相同的也算。只在聊天里用，不影响评测。"""
import csv
from pathlib import Path
from .build_curated import clean_name, same_key
from .kb import recipe_quality

CURATED_PATH = Path("data/lexicon/curated_dishes.csv")
_MAP = None


def curated_map(path=None):
    """菜名（同一叫法键）→ 精选版 id：HowToCook id，或整合版 cur_菜名。"""
    global _MAP
    if _MAP is None or path:
        _MAP = {}
        p = Path(path or CURATED_PATH)
        if p.exists():
            for enc in ("utf-8-sig", "gbk"):
                try:
                    rows = list(csv.DictReader(open(p, encoding=enc)))
                    break
                except UnicodeDecodeError:
                    rows = []
            for r in rows:
                if (r.get("保留") or "").strip() == "是":                 # 有 HowToCook 用它，否则用整合版 cur_菜名（存在才生效）
                    _MAP[same_key(r["菜名"].strip())] = (r.get("HowToCook_id") or "").strip() or f"cur_{r['菜名'].strip()}"
    return _MAP


def prefer_curated(tools, out, args):
    """把对应的 HowToCook 精选版放到结果第一位（不在结果里就补进来）；含过敏原/忌口的不补。"""
    from .tools import Tools
    if not isinstance(out, dict) or out.get("level") not in ("找到了", "只有相近的"):
        return out
    kb, res = tools.kb, list(out.get("results") or [])
    q = clean_name(out.get("understood_query") or args.get("query") or "")
    hid = curated_map().get(same_key(q))
    if not hid:
        same = [rid for rid, r in kb.recs.items() if r.get("source") == "howtocook" and same_key(r.get("name") or "") == same_key(q)]
        hid = same[0] if same else None
    for x in res:
        if (kb.recs.get(x.get("id")) or {}).get("source") in ("howtocook", "curated"):
            x["curated"] = True
    if not hid or hid not in kb.recs:
        return out
    al, di = args.get("allergens") or [], args.get("diets") or []
    item = next((x for x in res if x.get("id") == hid), None)
    if item is None:
        r = kb.recs[hid]
        item = {"id": hid, "name": r.get("name"), "curated": True, "quality": recipe_quality(r),
                "ingredients": list(dict.fromkeys(i["name"] for i in r.get("ingredients", []) if i.get("name")))[:15]}
        if al or di:
            item["verdict"] = Tools.check_allergen(tools, hid, al, di).get("verdict")
    if item.get("verdict") == "unsafe":
        return out
    res = [item] + [x for x in res if x is not item]
    out = dict(out, results=res, level="找到了")
    src = "HowToCook" if kb.recs[item["id"]].get("source") == "howtocook" else "多版本整合、人工审核"
    out["note"] = out.get("note", "") + f" 第一条「{item['name']}」是精选版（{src}，用量精确），优先用它。"
    return out
