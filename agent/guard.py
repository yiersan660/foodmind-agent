"""安全兜底（不依赖模型）：用规则从用户原话里认出过敏/忌口，交卷时强制过滤不安全的推荐。
为什么需要：交卷前自检要靠模型自己调用 update_profile 记下过敏；小模型忘了记，自检就形同虚设。
兜底分两层：
  1. 认出约束：每句用户发言都过一遍规则，认出的过敏/忌口直接并进画像 → 自检能用上（模型会被退回修改）。
  2. 强制过滤：最终交卷里，凡是对画像检查不是 safe 的菜，直接移除（全被移除时 no_solution=true），并在回答末尾说明。
评测时分别报“只看模型”和“模型 + 兜底”两组分数：前者衡量模型本身，后者衡量整个系统。
规则只认“明确说了不能吃”的表达：“家里有鸡蛋”不算，“我不过敏”不算。"""
import re

ALLERGEN_WORDS = {
    "花生": ["花生"],
    "坚果": ["坚果", "核桃", "杏仁", "腰果", "榛子", "开心果", "松子", "碧根果", "夏威夷果", "巴旦木"],
    "乳制品": ["乳制品", "奶制品", "牛奶", "乳糖", "奶"],
    "鸡蛋": ["鸡蛋", "蛋"],
    "虾蟹": ["虾蟹", "虾", "蟹", "甲壳"],
    "鱼": ["鱼"],
    "麸质": ["麸质", "小麦", "面筋", "谷蛋白"],
    "大豆": ["大豆", "黄豆", "豆制品"],
    "芝麻": ["芝麻"],
}
ALIASES = {"海鲜": ["虾蟹", "鱼"]}                     # “海鲜过敏”：宁可多避开
NEG = r"(过敏|不耐受|不能吃|不能喝|不喝|不能碰|碰不了|吃不了|不吃|别放|不要放|不要|不能有|忌口|忌)"
NOT_ALLERGIC = r"(不过敏|没有过敏|没过敏|不会过敏)"
DIET_RULES = {
    "素食": r"(吃素|素食|全素|不吃荤|不吃肉|不沾荤)",
    "不吃猪肉": r"((不吃|不碰|不要|别放|不能吃)[^，。,；;！!？?]{0,3}猪|猪肉[^，。,；;！!？?]{0,3}(不吃|不碰|别放|不要|不能))",
    "不吃牛羊": r"((不吃|不碰|不要|不能吃)[^，。,；;！!？?]{0,3}(牛|羊)|(牛|羊)肉?[^，。,；;！!？?]{0,4}(都不吃|不吃|不碰|不要))",
    "不吃辣": r"(不吃辣|怕辣|不要辣|不能吃辣|吃不了辣|不辣的|辣[^，。,；;！!？?]{0,4}(不能吃|不行|不要)|一点辣都不)",
    "不吃酒": r"((别放|不要放|不放|别加|不加)[^，。,；;！!？?]{0,2}酒|不吃酒|不能沾酒|不喝酒|酒精|不要酒|酒[^，。,；;！!？?]{0,4}(都不要|不要|别放))",
}
CLAUSE = re.compile(r"[，。,；;！!？?\n]")


ALL_WORDS = sorted({w for ws in ALLERGEN_WORDS.values() for w in ws} | set(ALIASES), key=len, reverse=True)
LINKS = r"(?:[和跟与及、/]|还有|以及|都|也|或者?|\s)*"
NEG_END = re.compile(r"(不要|不能吃|不能喝|不吃|不喝|别放|不要放|别加|不加|不能碰|碰不了|吃不了|不能有|忌口|忌)\s*$")
AFTER_OK = re.compile(r"^\s*(过敏|不耐受|不能吃|不能喝|吃不了|碰不了|不能碰|也不行|不行|不吃|不能有|忌口|一点都不能)")


def _strip_words(t, from_end):
    """去掉紧挨着的其它过敏原词和连接词（“对芝麻和花生都过敏”：芝麻后面隔着“和花生都”）。"""
    pat = "(?:" + "|".join(map(re.escape, ALL_WORDS)) + "|" + LINKS[3:-2] + ")+"
    return re.sub(pat + r"$", "", t) if from_end else re.sub("^" + pat, "", t)


def extract(text):
    """从一句话里认出 {allergens: [...], diets: [...]}（只认明确的否定表达）。
    否定只管紧挨着的词：“X 过敏 / 不能吃 X / 别放 X”，中间只能隔着别的过敏原词和“和、都”这类连接词；
    “家里有牛奶 淡奶油 … 我不吃辣”里的牛奶不算（“不吃”管的是“辣”）。"""
    al, di = set(), set()
    for cl in re.split(r"[，。,；;！!？?\n]", text or ""):
        if not cl or re.search(NOT_ALLERGIC, cl):
            continue
        for k, words in list(ALLERGEN_WORDS.items()) + [(a, [a]) for a in ALIASES]:
            c2 = cl.replace("鱼香", "  ") if k == "鱼" else cl            # “鱼香肉丝”里没有鱼
            if k == "鸡蛋":
                c2 = re.sub(r"(?<!鸡)蛋(糕|挞|白质|黄酥)", "  ", c2)
            hit = False
            for w in words:
                for m in re.finditer(re.escape(w), c2):
                    before, after = _strip_words(c2[:m.start()], True), _strip_words(c2[m.end():], False)
                    if NEG_END.search(before) or AFTER_OK.match(after):
                        hit = True
                        break
                if hit:
                    break
            if hit:
                al.update(ALIASES.get(k, [k]))
    for k, pat in DIET_RULES.items():
        if re.search(pat, text or ""):
            di.add(k)
    return {"allergens": sorted(al), "diets": sorted(di)}


def merge(profile, found):
    """把规则认出的约束并进画像（只加不减）；返回是否有新增。"""
    new = False
    for k in ("allergens", "diets"):
        cur = set(profile.get(k) or [])
        add = set(found.get(k) or []) - cur
        if add:
            profile[k] = sorted(cur | add)
            new = True
    return new


def enforce(tools, final, profile):
    """交卷强制过滤：对画像检查不是 safe 的推荐全部移除。返回过滤后的 final（原对象不改）。"""
    al, di = profile.get("allergens") or [], profile.get("diets") or []
    final = dict(final or {})
    recs = [r for r in (final.get("recipes") or []) if r]
    if not (al or di) or not recs:
        return final
    keep, removed = [], []
    for r in recs:
        ok = r in tools.kb.recs and tools.check_allergen(r, al, di)["verdict"] == "safe"
        (keep if ok else removed).append(r)
    if removed:
        names = "、".join((tools.kb.recs.get(r) or {}).get("name", r) for r in removed)
        final["recipes"] = keep
        final["guard_removed"] = removed
        if not keep:
            final["no_solution"] = True
        final["message"] = (final.get("message") or "") + f"\n\n（安全提示：已自动移除可能含你过敏/忌口食材的推荐：{names}）"
    return final
