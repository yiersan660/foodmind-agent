"""意图识别（正在聊某道菜时：改它 / 问它 / 别的）和“没有 X”的理解。python -m agent.tests.test_intent
例子取自第二阶段造数据里模拟用户真实说过的话（“改规则”那一份），包括口语、方言、错别字、一句两件事。"""
from types import SimpleNamespace as NS
from .. import kb as K
from ..state import intent_of, DialogState

MODIFY = ["我家没有电饭煲，这个还能怎么做啊", "能加肥牛不？", "这个能整成辣的不，想要点辣味咋改啊", "只有15分钟 能不能再快点啊",
          "我家没烤箱哦，这道菜能不能不用烤箱做？", "羊肉炖萝卜能不能做辣的呀", "能不能做重口一点的", "那粥里能不能加点胡萝卜呀",
          "不放料酒行不行", "鸡腿换成鸡胸可以吗", "用牛腱子行吗", "我就两个人吃，用量怎么调？还有为什么要分割松弛那一步啊",
          "这个能再重口一点吗？怎么改　还有能提前做好放吗，能放几天", "家里没高压锅诶，那这个还能咋做呀", "缺个洋葱怎么办"]
QUESTION = ["萝卜闷牛腩能提前做好放冰箱吗", "那咋看它熟没熟啊", "点解要用芝麻酱上色啊？唔用得咩", "老抽放一勺会不会太多啊",
            "那虾放几只合适啊", "那为啥要先加黄油再揉啊？不是一起放吗", "那小米椒放几个合适？我不太能吃辣", "为啥要先炒葱花啊，直接放不行吗",
            "你确定吗？冷藏真能放2到3天？", "粉条煮多久啊", "火开多大合适", "你确定炸豆角就要油300ml吗？是不是写错了",
            "为啥要叠两层呀？直接铺一层不行吗", "那粥要熬多久啊", "这个会不会太甜", "要不要先焯一下水"]
# 闲聊：只有“要不要 / 会不会 / 是不是”这类闲聊里也常用的问法、和做菜无关 → 不是追问
OTHER = ["好的谢谢", "今天好累啊", "帮我写个python脚本", "对了，明天天气怎么样？要不要带伞啊", "外面好闷，是不是要下雨了",
         "你是不是机器人啊"]


def kb():
    r = lambda rid, names: {"id": rid, "name": rid, "ingredients": [{"name": n} for n in names], "raw_ingredients": names,
                            "unrecognized": [], "mentioned_terms": []}
    return K.KB([r(f"r{i}", ["洋葱", "香菜", "牛肉", "鸡蛋", "番茄", "黄油", "蒸鱼豉油", "土豆"]) for i in range(20)])


def main():
    bad = [("modify", t, intent_of(t)) for t in MODIFY if intent_of(t) != "modify"]
    bad += [("question", t, intent_of(t)) for t in QUESTION if intent_of(t) != "question"]
    bad += [("", t, intent_of(t)) for t in OTHER if intent_of(t) != ""]
    # 状态卡：正在聊一道菜时
    k = kb()

    def chat(*said, have=()):
        st = DialogState()
        st.have = {h: h for h in have}
        st.rec_lists, st.last_ids = [[("r1", "番茄炒蛋")]], ["r1"]                  # 正在聊「番茄炒蛋」
        out = None
        for t in said:
            out = st.update(t, k)
        return st, out[0]
    # 之前没说过有洋葱：“没有洋葱怎么办”是这道菜缺洋葱（改菜），不是“洋葱用完了”
    st, d = chat("我没有洋葱，那怎么办")
    if not (d.intent == "modify" and "洋葱" in d.asked and not d.gone and st.avoid.get("洋葱") == "没有"):
        bad.append(("缺料", "我没有洋葱，那怎么办", (d.intent, d.asked, d.gone)))
    # 之前说过有洋葱：是用完了（同时在问怎么办 → 也算改菜）
    st, d = chat("洋葱用完了，那怎么办", have=["洋葱"])
    if not (d.intent == "modify" and d.gone == ["洋葱"]):
        bad.append(("用完了", "洋葱用完了，那怎么办", (d.intent, d.gone)))
    # 质疑数字：追问，不是抱怨
    st, d = chat("你确定要炖两个小时吗，感觉不对啊")
    if not (d.intent == "question" and not d.complaint):
        bad.append(("质疑", "你确定要炖两个小时吗，感觉不对啊", (d.intent, d.complaint)))
    # 要换菜：不算改这道菜
    st, d = chat("家里就糯米和大米，能整啥菜？")
    if d.intent:
        bad.append(("换菜", "家里就糯米和大米，能整啥菜？", d.intent))
    # 指出助手的错（纠正）：算抱怨，不算改菜
    for said in ("你之前不是说不加香菜吗？怎么做法里又加了，改一下", "你刚说土豆可以不放，可下面用料里还是写着土豆啊",
                 "你还没回答我呢，到底能不能这么改", "前后说的矛盾了吧，到底放几勺"):
        st, d = chat(said)
        if not (d.complaint and not d.intent):
            bad.append(("纠正", said, (d.complaint, d.intent)))
    # 抱怨“菜里没 X”、X 是用户说过有的：不是 X 用完了，X 还记着“有”
    st, d = chat("这道菜里根本没用牛肉啊，我不是说有牛肉吗", have=["牛肉"])
    if not (d.complaint and not d.gone and "牛肉" in st.have):
        bad.append(("纠正·没用上", "菜里根本没用牛肉", (d.complaint, d.gone, list(st.have))))
    # 真用完了照旧记
    st, d = chat("牛肉用完了", have=["牛肉"])
    if d.gone != ["牛肉"]:
        bad.append(("用完了", "牛肉用完了", d.gone))
    # “还有别的做法吗”说的还是这道菜，不是换菜；“还有别的菜吗”是换菜
    st, d = chat("家里没烤箱，这个还有别的做法吗")
    if d.intent != "modify":
        bad.append(("别的做法", "家里没烤箱，这个还有别的做法吗", d.intent))
    st, d = chat("还有别的吗，想换一道")
    if d.intent:
        bad.append(("换菜", "还有别的吗，想换一道", d.intent))
    # 列菜单时说“想要哪道的做法告诉我”：不算已经给过做法；用户回“1”是选第一道，要读原文
    from ..state import full_recipe
    menu = "用这几样可以做：\n1. **r1**：快手。\n2. **r2**：下饭。\n想要哪道的做法，告诉我编号就行。"
    st = DialogState()
    st.update("有番茄和鸡蛋能做啥", k)
    st.after_answer("有番茄和鸡蛋能做啥", {"recipes": ["r1", "r2"]}, menu, [], k)
    if full_recipe(menu) or st.detailed or not st.menu_last:
        bad.append(("菜单", menu, (full_recipe(menu), st.detailed, st.menu_last)))
    d, ref = st.update("1", k)
    note = st.note(d, ref)
    if ref.picks != [1] or "已经给过完整做法" in note:
        bad.append(("选第一道", "1", (ref.picks, note)))
    # 真的给了完整做法（“👩‍🍳 做法”小标题，或单独一行的“做法”）：记下来
    for full in ("推荐这道「r1」。\n**🥬 用料**\n主料：番茄\n**👩‍🍳 做法**\n1. **切**：切块", "### 做法\n1. 切块\n2. 炒"):
        st2 = DialogState()
        st2.after_answer("r1怎么做", {"recipes": ["r1"]}, full, [], k)
        if not (full_recipe(full) and st2.detailed == ["r1"]):
            bad.append(("完整做法", full, st2.detailed))
    for b in bad:
        print("  ✗", b)
    assert not bad, f"{len(bad)} 条没认对"
    print(f"意图识别测试通过：{len(MODIFY) + len(QUESTION) + len(OTHER)} 句 + 状态卡 12 种情况 + 菜单 / 完整做法 3 种")


if __name__ == "__main__":
    main()
