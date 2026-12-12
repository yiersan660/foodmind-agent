"""Agent 可调用的工具。全部纯函数、确定性、返回 JSON 可序列化 dict，便于做轨迹记录和可验证奖励。"""
import re
from .kb import ALLERGENS, DIETS

SUBSTITUTES = {   # 受控替代表：{食材: [(替代, 理由, 适用场景)]}；Agent 只能从表里选，避免胡编
    "黄油": [("植物油", "无乳制品", "炒/煎"), ("椰子油", "无乳制品", "烘焙")],
    "牛奶": [("豆浆", "无乳制品", "通用"), ("燕麦奶", "无乳制品", "通用")],
    "鸡蛋": [("香蕉泥", "无蛋，用于烘焙增湿", "烘焙"), ("亚麻籽蛋", "无蛋", "烘焙")],
    "料酒": [("姜汁加水", "无酒精", "腌制去腥"), ("白醋少许", "无酒精", "去腥")],
    "花生酱": [("芝麻酱", "无花生", "拌酱"), ("葵花籽酱", "无花生", "拌酱")],
    "生抽": [("盐加水", "无麸质无大豆", "调味"), ("椰子氨基酸", "无大豆", "调味")],
    "白糖": [("蜂蜜", "减少精制糖", "通用，用量约 0.75 倍")],
    "葱": [("洋葱", "无葱", "炒/炖")],
}


class Tools:
    def __init__(self, kb):
        self.kb = kb

    # ---- 检索 ----
    def search_recipes(self, include=(), exclude=(), allergens=(), diets=(), limit=5):
        kb = self.kb
        ids = set(kb.recs)
        for t in include:
            ids &= kb.ids_with_ingredient(t)
        bad = set(exclude)
        for a in allergens:
            bad |= set(ALLERGENS.get(a, [a]))
        for d in diets:
            bad |= set(DIETS.get(d, [d]))
        res = []
        for rid in sorted(ids):
            if kb.hits(rid, bad) or ((allergens or diets) and kb.step_hits(rid, bad)):   # 做法步骤里用到也排除
                continue
            r = kb.recs[rid]
            res.append({"id": rid, "name": r.get("name"), "n_ingredients": len(r["ingredients"]),
                        "unparsed_lines": len(r.get("unrecognized") or [])})
        res.sort(key=lambda x: (x["unparsed_lines"], x["n_ingredients"], x["id"]))   # 解析越干净越靠前
        return {"total": len(res), "recipes": res[:limit]}

    def get_recipe(self, recipe_id):
        r = self.kb.recs.get(recipe_id)
        if not r:
            return {"error": "not_found"}
        return {"id": r["id"], "name": r["name"], "ingredients": r["raw_ingredients"], "steps": r.get("steps"),
                "equipment": [e["name"] for e in r.get("equipment", [])]}

    # ---- 安全检查：三值输出 ----
    def check_allergen(self, recipe_id, allergens=(), diets=(), extra_terms=()):
        kb = self.kb
        if recipe_id not in kb.recs:
            return {"error": "not_found"}
        terms = set(extra_terms)
        for a in allergens:
            terms |= set(ALLERGENS.get(a, [a]))
        for d in diets:
            terms |= set(DIETS.get(d, [d]))
        hit = kb.hits(recipe_id, terms)
        in_steps = [t for t in kb.step_hits(recipe_id, terms) if t not in hit]
        n_un = len(kb.recs[recipe_id].get("unrecognized") or [])
        if hit or in_steps:
            return {"verdict": "unsafe", "matched_terms": hit + in_steps, **({"in_steps": in_steps} if in_steps else {})}
        if n_un:
            return {"verdict": "unknown", "reason": f"{n_un} 行原料未能解析，未发现命中词，建议人工确认",
                    "unparsed": kb.recs[recipe_id]["unrecognized"][:5]}
        return {"verdict": "safe", "matched_terms": []}

    # ---- 缩放 ----
    def scale_recipe(self, recipe_id, factor):
        r = self.kb.recs.get(recipe_id)
        if not r:
            return {"error": "not_found"}
        if not (0 < factor <= 20):
            return {"error": "factor_out_of_range"}
        rows = []
        for it in r["ingredients"]:
            q = it.get("qty")
            if q is not None and it.get("qty_type") in ("exact", None):
                rows.append({"name": it["name"], "qty": round(q * factor, 2), "unit": it.get("unit")})
            elif q is not None and it.get("qty_low") is not None and it.get("qty_high") is not None:
                rows.append({"name": it["name"], "qty_low": round(it["qty_low"] * factor, 2),
                             "qty_high": round(it["qty_high"] * factor, 2), "unit": it.get("unit")})
            else:
                rows.append({"name": it["name"], "qty": None, "unit": it.get("unit"), "note": "适量/未给数量，不缩放"})
        return {"id": recipe_id, "factor": factor, "ingredients": rows}

    # ---- 替代 ----
    def substitute(self, ingredient):
        s = SUBSTITUTES.get(ingredient)
        if not s:
            return {"found": False}
        return {"found": True, "options": [{"name": a, "why": b, "when": c} for a, b, c in s]}


TOOL_SCHEMAS = [
    {"name": "search_recipes", "description": "按食材检索菜谱；可排除食材、过敏原、饮食禁忌。",
     "input_schema": {"type": "object", "properties": {
         "include": {"type": "array", "items": {"type": "string"}, "description": "必须包含的食材"},
         "exclude": {"type": "array", "items": {"type": "string"}, "description": "不能出现的食材词"},
         "allergens": {"type": "array", "items": {"type": "string", "enum": list(ALLERGENS)}},
         "diets": {"type": "array", "items": {"type": "string", "enum": list(DIETS)}},
         "limit": {"type": "integer"}}}},
    {"name": "get_recipe", "description": "读取菜谱原料原文和步骤。",
     "input_schema": {"type": "object", "properties": {"recipe_id": {"type": "string"}}, "required": ["recipe_id"]}},
    {"name": "check_allergen", "description": "检查菜谱是否含过敏原/忌口，返回 safe/unsafe/unknown。给出推荐前必须调用。",
     "input_schema": {"type": "object", "properties": {"recipe_id": {"type": "string"},
         "allergens": {"type": "array", "items": {"type": "string"}}, "diets": {"type": "array", "items": {"type": "string"}},
         "extra_terms": {"type": "array", "items": {"type": "string"}}}, "required": ["recipe_id"]}},
    {"name": "scale_recipe", "description": "按倍数缩放用量（适量类不缩放）。",
     "input_schema": {"type": "object", "properties": {"recipe_id": {"type": "string"}, "factor": {"type": "number"}},
                      "required": ["recipe_id", "factor"]}},
    {"name": "substitute", "description": "查某食材的受控替代方案。",
     "input_schema": {"type": "object", "properties": {"ingredient": {"type": "string"}}, "required": ["ingredient"]}},
]


CHATTER = re.compile(r"哈哈|嘿嘿|呵呵|我家|我儿子|我女儿|我老公|我妈|宝宝爱吃|明天发|下次发|好看不|好吃不|评论|点赞|关注|收藏|小伙伴|亲们|[(（][^)）]{0,6}[｡･ω❤😋]")
BABY = re.compile(r"宝宝|辅食|婴儿|月龄|离乳|\d+\s*[mM个]月?\s*\+|[0-9]+M")     # 宝宝辅食：大人问家常菜时不先给（要找辅食会按菜名找）
VAGUE_QTY = re.compile(r"随意|随便|看着办|自己看|凭感觉|按喜好|根据口味")


def quality_tier(r):
    """0 精选版；1 写得完整；2 质量差（用量大多没写或写“随意”、做法里夹着闲聊、步骤太少）。"""
    if str(r.get("id", "")).startswith("cur_"):
        return 0
    from .kb import recipe_quality
    ings = r.get("ingredients") or []
    raw = " ".join(str(x) for x in r.get("raw_ingredients") or [])
    steps = " ".join(str(x) for x in r.get("steps") or [])
    vague = len(VAGUE_QTY.findall(raw)) >= max(2, len(ings) // 2)
    if vague or CHATTER.search(steps) or len(r.get("steps") or []) < 3 or recipe_quality(r) < 45 or BABY.search(r.get("name") or ""):
        return 2
    return 1


# ======================================================================
# 第二版工具（--tools v2）：目标是“一次调用就拿到做决定需要的信息”，减少调用次数和轮数。
# 判断逻辑（哪些菜算含某食材、哪些算安全）和第一版完全一样，只改：返回的信息量、排序、能否批量。
class ToolsV2(Tools):
    # 用户没有任何过敏 / 忌口时，“有未解析原料”不是问题（没有要避开的东西）：对话助手（网页、造数据）打开，
    # 返回 safe + 说明；旧的单轮评测、旧训练数据保持原样（False），结果才能和以前比。
    no_limit_safe = False
    NO_LIMIT = {"verdict": "safe", "note": "用户没有过敏或忌口，不用检查"}
    # 按食材找时把精选版、写得完整的菜谱排前面（质量差的：用量大多写“随意 / 少许”、做法里夹着闲聊）。
    # 网页打开；评测、造数据保持原来的排序（False），结果才能和以前比
    rank_quality = False

    def _rank_key(self, rid, include, verdict):
        """相关度排序：
        1) 安全优先：safe < unknown（unsafe 在检索时已排除）
        2) 主料优先：用户给的食材在原料表里越靠前，越可能是主料（菜谱通常先写主料）——位置分 1/(1+位置)
        3) 解析越干净、原料越少（越简单）越靠前"""
        from .normalize import canon, name_matches
        names = [canon(i.get("name")) for i in self.kb.recs[rid].get("ingredients", []) if i.get("name")]
        rel = 0.0
        for t in include:
            ct = canon(t)
            pos = next((k for k, n in enumerate(names) if name_matches(ct, n)), None)
            rel += 1.0 / (1 + pos) if pos is not None else 0.0
        r = self.kb.recs[rid]
        if self.rank_quality:                                          # 网页：主料对得上的里面，精选版、写得完整的先给
            main = rel >= 1 / 3 * max(1, len(include))                 # 用户的食材在原料表前 3 位（大概率是主料）
            nm = canon(r.get("name") or "")
            in_name = sum(1 for t in include if canon(t) in nm or (canon(t).endswith("蛋") and "蛋" in nm))   # 菜名里就有（“土豆菜”先给土豆丝、土豆饼）
            return ({"safe": 0, "unknown": 1}.get(verdict, 2), -in_name, not main, quality_tier(r), -rel,
                    len(r.get("unrecognized") or []), len(names), rid)
        return ({"safe": 0, "unknown": 1}.get(verdict, 2), -rel, len(r.get("unrecognized") or []), len(names), rid)

    def search_recipes(self, include=(), exclude=(), allergens=(), diets=(), limit=8):
        from .normalize import canon, name_matches
        base = Tools.search_recipes(self, include, exclude, allergens, diets, limit=100000)["recipes"]   # 候选集合与第一版完全相同
        rows = []
        for x in base:
            v = Tools.check_allergen(self, x["id"], allergens, diets) if (allergens or diets) else {"verdict": "safe" if not x["unparsed_lines"] else "unknown"}
            key = self._rank_key(x["id"], include, v.get("verdict"))          # 排序照旧（原料解析干净的靠前）
            if self.no_limit_safe and not (allergens or diets):
                v = self.NO_LIMIT
            rows.append((key, x, v))
        rows.sort(key=lambda z: z[0])
        limit = max(1, min(int(limit or 8), 20))
        out = []
        for _, x, v in rows[:limit]:
            r = self.kb.recs[x["id"]]
            names = list(dict.fromkeys(i["name"] for i in r.get("ingredients", []) if i.get("name")))
            hit = [nm for nm in names if any(name_matches(canon(t), canon(nm)) for t in include)]
            out.append({"id": x["id"], "name": r.get("name"),
                        "ingredients": (hit + [nm for nm in names if nm not in hit])[:20],     # 全部食材（最多 20 个），用户要的排最前
                        "matched": hit,
                        "verdict": v.get("verdict"),                                  # 按本次传入的过敏原/忌口检查的结果
                        **({"unparsed": v["unparsed"][:3]} if v.get("verdict") == "unknown" and v.get("unparsed") else {})})
        return {"total": len(rows), "n_safe": sum(1 for z in rows if z[2].get("verdict") == "safe"),
                "checked_for": {"allergens": list(allergens), "diets": list(diets)}, "recipes": out}

    def check_allergen(self, recipe_id=None, allergens=(), diets=(), extra_terms=(), recipe_ids=None):
        """可以一次检查多道菜：recipe_ids=[...]。"""
        ids = list(recipe_ids or []) + ([recipe_id] if recipe_id else [])
        if self.no_limit_safe and not (allergens or diets or extra_terms):
            known = [i for i in ids if i in self.kb.recs]
            if len(ids) == 1 and not recipe_ids:
                return dict(self.NO_LIMIT) if known else {"error": "not_found"}
            return {"results": {i: dict(self.NO_LIMIT) if i in self.kb.recs else {"error": "not_found"} for i in ids[:20]}}
        if len(ids) == 1 and not recipe_ids:
            return Tools.check_allergen(self, ids[0], allergens, diets, extra_terms)
        return {"results": {i: Tools.check_allergen(self, i, allergens, diets, extra_terms) for i in ids[:20]}}


TOOL_SCHEMAS_V2 = [
    {"name": "search_recipes",
     "description": ("按食材检索菜谱，已按相关度排好序（安全的、用户食材是主料的排前面）。"
                     "传入 allergens/diets 时，每条结果自带 verdict（safe/unknown），就是 check_allergen 的结果，不用再逐个检查；"
                     "每条结果带全部 ingredients（用户要的食材排最前，matched 列出命中的），一般不需要再打开菜谱确认食材。"),
     "input_schema": {"type": "object", "properties": {
         "include": {"type": "array", "items": {"type": "string"}, "description": "必须包含的食材"},
         "exclude": {"type": "array", "items": {"type": "string"}, "description": "不能出现的食材词"},
         "allergens": {"type": "array", "items": {"type": "string", "enum": list(ALLERGENS)}},
         "diets": {"type": "array", "items": {"type": "string", "enum": list(DIETS)}},
         "limit": {"type": "integer", "description": "返回条数，默认 8，最多 20"}}}},
    TOOL_SCHEMAS[1],
    {"name": "check_allergen", "description": "检查一道或多道菜谱是否含过敏原/忌口，返回 safe/unsafe/unknown。多道菜用 recipe_ids 一次查完。",
     "input_schema": {"type": "object", "properties": {"recipe_id": {"type": "string"},
         "recipe_ids": {"type": "array", "items": {"type": "string"}, "description": "一次检查多道菜"},
         "allergens": {"type": "array", "items": {"type": "string"}}, "diets": {"type": "array", "items": {"type": "string"}},
         "extra_terms": {"type": "array", "items": {"type": "string"}}}}},
    TOOL_SCHEMAS[3],
    TOOL_SCHEMAS[4],
]


# ======================================================================
# 第三版工具（--tools v3 / 前端）：在第二版基础上加 search_by_name（按菜名/描述找菜谱，带四档判断）
class ToolsV3(ToolsV2):
    def __init__(self, kb, engine=None, use_dense=True):
        super().__init__(kb)
        self._engine, self._use_dense = engine, use_dense

    @property
    def engine(self):
        """检索引擎第一次用到时才建（BM25 约 3 秒；向量要装 sentence-transformers，没装就只用 BM25）。"""
        if self._engine is None:
            from .retrieval import BM25, SearchEngine
            recs = list(self.kb.recs.values())
            dense, threshold = None, 7.4                    # 只有 BM25 时的阈值（BM25 分数按查询长度归一）
            if self._use_dense:
                try:
                    from .dense import Dense
                    dense, threshold = Dense(recs), 0.60   # 向量相似度阈值（压力测试开发集上选出）
                except Exception as e:                      # 没装向量模型：退回 BM25
                    print(f"[检索] 向量检索不可用，只用 BM25：{type(e).__name__}: {e}")
            self._engine = SearchEngine(recs, BM25(recs), dense, threshold=threshold)
        return self._engine

    def search_by_name(self, query, allergens=(), diets=(), limit=5):
        eng = self.engine
        hits = eng.search(query, max(1, min(int(limit or 5), 10)))
        level = eng.last["level"]
        note = {"找到了": "找到了对得上的菜。",
                "只有相近的": "没有菜名完全对得上的菜；下面是相近的菜，回答时必须先告诉用户“暂时没有 X 的菜谱，相近的有 …”。",
                "库里没有": "没有这道菜（下面的结果相关度很低，不要当作答案）。如实告诉用户“暂时没有 X 的菜谱”。",
                "无关": "这个问题和做菜无关，礼貌说明你只能回答做菜相关的问题。"}[level]
        out = []
        if level in ("找到了", "只有相近的"):
            for rid, _ in hits:
                r = self.kb.recs[rid]
                item = {"id": rid, "name": r.get("name"),
                        "ingredients": list(dict.fromkeys(i["name"] for i in r.get("ingredients", []) if i.get("name")))[:15]}
                if allergens or diets:
                    item["verdict"] = Tools.check_allergen(self, rid, allergens, diets).get("verdict")
                out.append(item)
        return {"level": level, "note": note, "understood_query": eng.last["query"], "results": out}


SEARCH_BY_NAME_SCHEMA = {
    "name": "search_by_name",
    "description": ("按菜名或描述找菜谱（如“红烧肉怎么做”“来个下饭的土豆菜”“蛙肉滑嫩的川菜”），能容忍错字、口语、繁体。"
                    "返回 level：找到了 / 只有相近的 / 库里没有 / 无关，必须按 level 如实回答，不能把相近的菜说成用户问的那道菜。"
                    "要给做法时，用 get_recipe 取原文步骤，只能复述菜谱里写的内容。传入 allergens/diets 时每条结果带 verdict。"),
    "input_schema": {"type": "object", "properties": {
        "query": {"type": "string", "description": "用户的原话或其中的菜名/描述"},
        "allergens": {"type": "array", "items": {"type": "string", "enum": list(ALLERGENS)}},
        "diets": {"type": "array", "items": {"type": "string", "enum": list(DIETS)}},
        "limit": {"type": "integer", "description": "返回条数，默认 5，最多 10"}}, "required": ["query"]}}
TOOL_SCHEMAS_V3 = TOOL_SCHEMAS_V2 + [SEARCH_BY_NAME_SCHEMA]
