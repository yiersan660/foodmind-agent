"""网页上真实聊出来的错（12-12 / 12-13），用当时的原话和模型的原回答做成固定考题：python -m agent.tests.test_realchat
要用完整菜谱库（data/processed/kb_merged.jsonl，不随仓库分发；没有就跳过）。每改一次程序都跑一遍，旧错不再犯。
  ① 认得出“大蒜、生姜”（库里记成“蒜、姜”）；原菜谱两份用料清单只列一份
  ② 说了“没有葱 / 没有大蒜”，回答却让“加点葱白 / 蒜末” → 查出来
  ③ 搜索明明找到了不辣的土豆菜，回答却说“暂时没有” → 查出来
  ④ 红烧排骨说成“酸甜微辣” → 程序直接去掉“微辣”；酸辣土豆丝本来就辣，不动
  ⑤ 梅菜扣肉里有小米椒，不吃辣的人查出来不安全；推荐时“老干妈”也算辣
  ⑥ 聊完红烧排骨再问“有推荐的简单易上手的菜吗”：状态卡不再写“正在聊红烧排骨”
  ⑦ 按食材找：精选版、写得完整的排前面，用量写“随意”、夹着闲聊、宝宝辅食的不在前 5
  ⑧ 粉蒸排骨原文有生姜，用户说“没有生姜咋办”，回答却说“本来就不需要姜” → 查出来；“可以不放姜”不算"""
from ..gen.common import load_kb
from ..state import DialogState, find_terms
from ..consistency import check, fix_taste
from ..tools import ToolsV3, quality_tier
from .. import policy as P

RIB = "cur_红烧排骨"


def turn(kb, said, msg, recs, traj=()):
    """先聊红烧排骨，再说 said；返回 (退回的问题代码, 状态卡, 这一轮的 diff)。"""
    st = DialogState()
    st.update("我对花生过敏，红烧排骨怎么做？", kb)
    st.rec_lists, st.last_ids = [[(RIB, "红烧排骨")]], [RIB]
    d, ref = st.update(said, kb)
    focus = st.focus_of(ref) if (d.intent or d.full) else None
    hard, _ = check(kb, {"message": msg, "recipes": recs}, said, [],
                    ctx={"state": st, "diff": d, "ref": ref, "expects": [], "traj": list(traj), "focus": focus})
    return {h.code for h in hard}, st, d, ref


def main():
    kb = load_kb()
    assert RIB in kb.recs, "精选版里应该有红烧排骨"
    ok = 0
    # ①
    assert [(m.name, m.pol) for m in find_terms("没有大蒜咋办", kb, syn=True)] == [("蒜", "gone")]
    assert [m.name for m in find_terms("没有生姜", kb, syn=True)] == ["姜"]
    tudou = next(r for r in kb.recs.values() if r["name"] == "酸辣土豆丝" and "大蒜 4 瓣" in r["raw_ingredients"])
    lines = P._dedupe_ings(tudou["raw_ingredients"], kb)
    assert lines.count("大蒜") == 0 and "大蒜 4 瓣" in lines, lines
    ok += 1
    # ②
    garlic = ("没有大蒜也能做，但味道会淡一些。\n\n- **替代**：用 3 瓣葱白代替 5 瓣蒜。\n"
              "- **对口感的影响**：如果想保留蒜的香味，可以在最后 10 分钟左右再加少量蒜末。")
    codes, *_ = turn(kb, "没有大蒜咋办", garlic, [RIB])
    assert "adds_missing" in codes, codes
    codes, *_ = turn(kb, "没有葱 咋办", "可以不放葱。如果想保留葱的香气，可以在炖煮中途加几片葱白进去。", [RIB])
    assert "adds_missing" in codes, codes
    codes, *_ = turn(kb, "没有葱 咋办", "可以不放葱，用洋葱切丝代替，和姜一起下锅炒香。", [RIB])
    assert "adds_missing" not in codes, codes
    ok += 1
    # ③
    fries = next(r["id"] for r in kb.recs.values() if r["name"].startswith("无油健康薯条"))
    found = [{"tool": "search_recipes", "args": {"include": ["土豆"], "allergens": ["花生"], "diets": ["不吃辣"]},
              "out": {"total": 440, "n_safe": 300, "recipes": [{"id": fries, "name": "无油健康薯条", "verdict": "safe"}]}}]
    none = "暂时没有同时用到土豆、不含花生且不辣的菜谱。可以试试下面这些。"
    assert "found_but_none" in turn(kb, "来个下饭的土豆菜，不吃辣", none, [], found)[0]
    assert "found_but_none" not in turn(kb, "来个下饭的土豆菜，不吃辣", none, [], [])[0]
    ok += 1
    # ④
    new, cut = fix_taste("推荐这道「红烧排骨」，酸甜微辣，下饭很合适。\n\n**🥬 用料**\n- 排骨 500g", kb, [RIB])
    assert cut == ["微辣"] and new.startswith("推荐这道「红烧排骨」，酸甜，下饭很合适。"), new
    assert fix_taste("推荐这道「酸辣土豆丝」，香辣开胃。", kb, [tudou["id"]])[1] == []
    ok += 1
    # ⑤
    tools = ToolsV3(kb, use_dense=False)
    pork = "htc_meat_dish_梅菜扣肉"
    assert tools.check_allergen(pork, [], ["不吃辣"])["verdict"] == "unsafe"
    gan = next(r["id"] for r in kb.recs.values() if "老干妈" in " ".join(r.get("raw_ingredients") or []))
    assert tools.check_allergen(gan, [], ["不吃辣"])["verdict"] == "unsafe"
    ok += 1
    # ⑥
    _, st, d, ref = turn(kb, "不喜欢吃辣，有推荐的简单易上手的菜吗", "", [])
    assert d.new_topic and "正在聊" not in st.card() and "不要沿用那道菜的食材" in st.note(d, ref)
    for said in ("没有大蒜咋办", "有没有更快的做法", "这个菜适合晚上吃吗"):
        assert not turn(kb, said, "", [])[2].new_topic, said
    ok += 1
    # ⑦
    tools.no_limit_safe = tools.rank_quality = True
    for inc in (["土豆"], ["排骨"], ["牛肉", "土豆"]):
        top = tools.search_recipes(inc, (), ["花生"], ["不吃辣"], limit=5)["recipes"]
        assert all(quality_tier(kb.recs[x["id"]]) < 2 for x in top), [x["name"] for x in top]
    ok += 1
    # ⑧
    def at_steam(said, msg):
        st = DialogState()
        st.update("粉蒸排骨咋做呀，不喜欢吃辣", kb)
        st.rec_lists, st.last_ids = [[("cur_粉蒸排骨", "粉蒸排骨")]], ["cur_粉蒸排骨"]
        d, ref = st.update(said, kb)
        hard, _ = check(kb, {"message": msg, "recipes": ["cur_粉蒸排骨"]}, said, [],
                        ctx={"state": st, "diff": d, "ref": ref, "expects": [], "traj": [], "focus": st.focus_of(ref)})
        return {h.code for h in hard}
    assert "denies_ingredient" in at_steam("没有 生姜咋办", "这道「粉蒸排骨」本来就不需要姜，直接按步骤做就行。")
    assert "denies_ingredient" not in at_steam("没有 生姜咋办", "这道「粉蒸排骨」原文用了生姜 10g，没有的话可以不放姜，去腥会弱一点。")
    ok += 1
    print(f"真实对话错例测试通过 {ok}/8")


if __name__ == "__main__":
    main()
