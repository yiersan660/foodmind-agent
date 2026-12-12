"""在改 / 问 / 要正在聊的菜的完整做法时的检查和兜底（2026-12-02 本地部署后试聊出的问题）：python -m agent.tests.test_focus
用的是那次对话的原话和模型当时的回答：
  ① 回答里的菜名「番茄鸡蛋面」不算回应了“番茄用多少”
  ② 说“原文本来就没有牛奶 / 这两样”，原文其实有 → 查出来（评测打分 scoring=True 时不查，分数和考试时可比）
  ③ 要完整做法：认得出“完整版本 / 完整的替换成火腿的蛋炒饭”，点名别的菜不算；换了菜 → 查出来
  ④ 兜底：追问 → 引原文有关的几行（西红柿 = 番茄，番茄酱不算）；要完整做法 → 原文完整做法，没有的标“可不放”；
     改菜 → 事实 + 没有的配料可不放 / 主料不好做；不再问“说说你想要的口感”，改成一点就发的按钮
  ⑤ 存档：本地模型的内容块存成普通 dict"""
from types import SimpleNamespace as NS
from .. import kb as K
from .. import policy as P
from ..consistency import check
from ..state import DialogState


def make_kb():
    r = lambda rid, name, ings, raw, steps, alts=None: {
        "id": rid, "name": name, "raw_ingredients": raw, "steps": steps, "unrecognized": [], "mentioned_terms": [],
        "ingredients": [{"name": n, "raw": w, "alternatives": (alts or {}).get(n, [])} for n, w in zip(ings, raw)]}
    recs = [r("noodle", "🍅番茄鸡蛋面🍜", ["鸡蛋", "番茄", "牛奶", "番茄酱", "面条", "葱"],
              ["1个鸡蛋", "半个西红柿", "少许牛奶", "1小勺番茄酱", "一人份面条", "少许葱"],
              ["鸡蛋打散，加少许牛奶", "番茄🍅切丁", "鸡蛋炒熟盛出", "热锅倒油炒番茄🍅", "加入少许水翻炒出沙再加入番茄酱", "下面，3-5分钟"]),
            r("rice", "鸡蛋炒饭", ["鸡蛋", "米饭", "火腿肠", "胡萝卜", "青菜", "香葱"],
              ["2个或3个鸡蛋", "一碗米饭", "适量火腿肠", "切丁胡萝卜", "适量青菜或者大白菜", "适量香葱"],
              ["炒鸡蛋盛出", "倒入胡萝卜、大白菜、火腿肠翻炒，再倒入米饭", "撒香葱"], {"青菜": ["大白菜"]}),
            r("rice2", "蛋炒饭", ["鸡蛋", "米饭", "青菜", "葱"], ["2个鸡蛋", "1碗米饭", "适量青菜", "适量葱"], ["炒蛋", "下饭", "下青菜"])]
    filler = [r(f"f{i}", f"f{i}", ["鸡蛋", "番茄", "牛奶", "番茄酱", "面条", "葱", "米饭", "火腿肠", "火腿", "胡萝卜", "青菜", "大白菜", "香葱"],
                ["x"] * 13, []) for i in range(20)]                    # 凑够词频，让这些词进词表
    return K.KB(recs + filler)


def main():
    kb = make_kb()
    tools = NS(kb=kb, substitute=lambda x: {"found": x == "牛奶", "options": [{"name": "豆浆", "why": "无乳制品"}]},
               search_recipes=lambda **kw: {"recipes": [], "total": 0})
    ok = 0

    def at(dish_id, dish_name, *said):
        st = DialogState()
        st.rec_lists, st.last_ids = [[(dish_id, dish_name)]], [dish_id]
        d = ref = None
        for t in said:
            d, ref = st.update(t, kb)
        st.said = said[-1]                                             # 这一轮用户的原话（检查时要用）
        return st, d, ref

    def run(st, d, ref, msg, recs, scoring=False):
        focus = st.focus_of(ref) if (d.intent or d.full) else None
        ctx = {"state": st, "diff": d, "ref": ref, "expects": [], "traj": [], "focus": focus}
        hard, _ = check(kb, {"message": msg, "recipes": recs}, st.said, [], ctx=ctx, scoring=scoring)
        return {h.code for h in hard}, focus

    copied = "这道「番茄鸡蛋面」的原文里本来就没有牛奶，所以不用改。\n\n如果想让汤更稠一点，可以把面条换成挂面或宽面。"
    # ① + ②：“番茄用多少”，模型照抄上一轮（菜名里有“番茄”，原文明明有牛奶）
    st, d, ref = at("noodle", "🍅番茄鸡蛋面🍜", "没有牛奶", "番茄用几个")
    assert d.intent == "question" and d.asked == ["番茄"], (d.intent, d.asked)
    codes, focus = run(st, d, ref, copied, ["noodle"])
    assert {"unanswered", "denies_ingredient"} <= codes, codes
    codes_old, _ = run(st, d, ref, copied, ["noodle"], scoring=True)    # 评测打分：考试时的规则
    assert "denies_ingredient" not in codes_old and "unanswered" not in codes_old, codes_old
    good = "原文用的是半个西红柿，切丁后先炒出沙。"
    assert not run(st, d, ref, good, ["noodle"])[0] - {"read_recipe"}
    ok += 1
    # ④ 追问的兜底：引原文（西红柿 = 番茄；番茄酱那一行不算）
    fb = P.focus_answer(tools, st, d, focus, {}, "番茄用几个")
    assert "半个西红柿" in fb["message"] and "番茄酱" not in fb["message"] and "第 2 步" in fb["message"], fb["message"]
    assert fb["recipes"] == ["noodle"] and fb["followups"] == [P.FULL_CHIP]
    fb = P.question_answer(tools, st, NS(asked=[], intent="question", full=False), focus, {}, "面要煮多久")   # 没提到食材：按问法找
    assert "3-5分钟" in fb["message"], fb["message"]
    ok += 1
    # ② 代词：“原文里本来就没有这两样食材”（指前面说的胡萝卜、大白菜；大白菜写在“青菜或者大白菜”里也算原文有）
    st, d, ref = at("rice", "鸡蛋炒饭", "没有胡萝卜和大白菜，但是有火腿，告诉我怎么做")
    msg = "没有胡萝卜和大白菜，这道「鸡蛋炒饭」的原文里本来就没有这两样食材。火腿可以代替。"
    codes, focus = run(st, d, ref, msg, ["rice"])
    assert "denies_ingredient" in codes, codes
    for fine in ("原文没有说胡萝卜要切多大，切小丁就行。", "原文里没有用到番茄，可以不管。", "胡萝卜没有的话可以不放。"):
        assert "denies_ingredient" not in run(st, d, ref, fine, ["rice"])[0], fine
    fb = P.focus_answer(tools, st, d, focus, {}, "")
    assert "胡萝卜在这道菜里是配料，没有的话可以不放" in fb["message"] and "大白菜在这道菜里是配料" in fb["message"], fb["message"]
    assert "口感" not in fb["message"] and fb["followups"] == [P.FULL_CHIP]
    ok += 1
    # ③ 要完整做法：认得出；点名别的菜不算；换了菜查出来；按钮文字本身也认得出
    for t in ("给我鸡蛋炒饭的完整版本", "那你能给我完整的替换成火腿的蛋炒饭吗", P.FULL_CHIP, "详细步骤发一下"):
        st2, d2, _ = at("rice", "鸡蛋炒饭", t)
        assert d2.full, t
    for t in ("给我鸡蛋饼的完整做法", "推荐个完整的菜", "番茄用几个"):
        st2, d2, _ = at("rice", "鸡蛋炒饭", t)
        assert not d2.full, t
    st, d, ref = at("rice", "鸡蛋炒饭", "没有胡萝卜和大白菜", "给我鸡蛋炒饭的完整版本")
    assert "完整做法" in st.note(d, ref, P.expectations(d, ref, st, kb)) and "不要换成别的菜" in st.note(d, ref, [])
    assert any(e.code == "read_recipe" and e.args["id"] == "rice" for e in P.expectations(d, ref, st, kb))
    codes, focus = run(st, d, ref, "推荐这道「蛋炒饭」，隔夜米饭更香。", ["rice2"])
    assert "switched" in codes, codes
    assert "switched" not in run(st, d, ref, "推荐这道「蛋炒饭」。", ["rice2"], scoring=True)[0]
    assert "switched" not in run(st, d, ref, "「鸡蛋炒饭」原文的做法：……", ["rice"])[0]
    st, d, ref = at("rice", "鸡蛋炒饭", "蛋炒饭要炒多久")                 # 用户自己点名问的是另一道：不算换菜
    assert "switched" not in run(st, d, ref, "「蛋炒饭」大火炒 3 分钟。", ["rice2"])[0]
    # 菜名里的食材不用回应（“那个鸡蛋炒饭能放几天”的鸡蛋；“这个炒饭…”的炒饭）
    st, d, ref = at("rice", "鸡蛋炒饭", "那个鸡蛋炒饭能放冰箱吗")
    assert "unanswered" not in run(st, d, ref, "可以冷藏 1 天，吃前热透。", ["rice"])[0], d.asked
    ok += 1
    # ④ 要完整做法的兜底：原文用料（原文写法）+ 没有的标“可不放” + 全部步骤；用户说的火腿原文里有（火腿肠）
    st, d, ref = at("rice", "鸡蛋炒饭", "没有胡萝卜和大白菜，但是有火腿", "那你能给我完整的替换成火腿的蛋炒饭吗")
    fb = P.focus_answer(tools, st, d, st.focus_of(ref), {}, "")
    m = fb["message"]
    assert "2个或3个鸡蛋" in m and "切丁胡萝卜（没有胡萝卜的话可以不放）" in m and "（没有大白菜的话可以不放）" in m, m
    assert "1. 炒鸡蛋盛出" in m and "3. 撒香葱" in m and "原文里本来就用到了火腿" in m and fb["recipes"] == ["rice"], m
    ok += 1
    # ⑥ 整条流程（假模型，v2 交卷）：追问时照抄上一轮 → 退回一次还照抄 → 换成原文有关的几行 + 按钮；点按钮要完整做法、模型换了菜 → 原文完整做法
    from .. import tools as TL
    from ..chat import ChatSession
    from ..local_llm import Blocks
    from .test_chat_robust import FakeLocal

    def S(*items):
        b = Blocks(list(items))
        b.raw, b.broken = None, False
        return (b, [])
    tu = lambda i, name, args: NS(type="tool_use", id=i, name=name, input=args)
    tx = lambda t: NS(type="text", text=t)
    card = "推荐这道「番茄鸡蛋面」。\n\n**👩‍🍳 做法**\n1. 鸡蛋打散\n2. 番茄切丁炒出沙\n3. 下面 3-5分钟"
    T = TL.ToolsV3(kb, use_dense=False)
    c = FakeLocal([S(tu("g1", "get_recipe", {"recipe_id": "noodle"})), S(tx(card), tu("f1", "final_answer", {"recipes": ["noodle"]})),
                   S(tx(card), tu("f2", "final_answer", {"recipes": ["noodle"]})), S(tx(card), tu("f3", "final_answer", {"recipes": ["noodle"]})),
                   S(tx("推荐这道「蛋炒饭」。"), tu("f4", "final_answer", {"recipes": ["rice2"]})),
                   S(tx("推荐这道「蛋炒饭」。"), tu("f5", "final_answer", {"recipes": ["rice2"]}))])
    sess = ChatSession(c, T, robust=True, track=True, protocol="v2")
    sess.ask("番茄鸡蛋面怎么做")
    m, traj, final = sess.ask("番茄用几个")
    assert "check:copy" in sess.events and "fallback_facts" in sess.events, sess.events
    assert "半个西红柿" in m and final["followups"] == [P.FULL_CHIP] and final["recipes"] == ["noodle"], (m, final)
    m, traj, final = sess.ask(P.FULL_CHIP)
    assert "check:switched" in sess.events and final["recipes"] == ["noodle"] and "这是「番茄鸡蛋面」原文的完整做法" in m, (m, sess.events)
    assert "1. 鸡蛋打散，加少许牛奶" in m and c.n == 6, (m, c.n)
    flow1 = sess
    ok += 1
    # 改菜、没提到食材（程序给不出事实）、回答有问题：保留模型的回答，不换成“没答好”（本地 50 道题里 dev95#4 出过）
    other = "这道「番茄鸡蛋面」的原文没有高压锅，按上面的做法做就行，把番茄切小一点能快几分钟。"
    c = FakeLocal([S(tu("g1", "get_recipe", {"recipe_id": "noodle"})), S(tx(card), tu("f1", "final_answer", {"recipes": ["noodle"]})),
                   S(tx(other), tu("f2", "final_answer", {"recipes": ["rice2"]})), S(tx(other), tu("f3", "final_answer", {"recipes": ["rice2"]}))])
    sess = ChatSession(c, T, robust=True, track=True, protocol="v2")
    sess.ask("番茄鸡蛋面怎么做")
    m, traj, final = sess.ask("能做得快一点吗")
    assert "check:switched" in sess.events and "fallback" not in sess.events and m.startswith("这道「番茄鸡蛋面」的原文没有高压锅"), (m, sess.events)
    ok += 1
    # 历史里换成程序给的回答时，交卷的写法按 v2（不带 message=“同上”，否则模型会学着交“同上”）
    fa = [b for m in flow1.msgs if m["role"] == "assistant" for b in m["content"] if isinstance(b, dict) and b.get("name") == "final_answer"]
    assert fa and all("message" not in b["input"] for b in fa), fa
    ok += 1
    # ⑦ 菜谱卡的用料和做法按原文：模型编的黑芝麻、漏的步骤都没了；开头和易错点保留；没有的标“可以不放”，替代表查到的写上
    st = DialogState()
    st.avoid, st.read = {"牛奶": "没有"}, ["noodle"]
    card = ("推荐这道「番茄鸡蛋面」，酸甜开胃。\n\n⏱ 约 15 分钟\n\n**🥬 用料**\n主料：面条 300g / 鸡蛋 1 个\n配料：番茄、黑芝麻\n\n"
            "**👩‍🍳 做法**\n1. **打蛋**\n   鸡蛋打散\n2. **煮面**\n   下面\n\n**⚠️ 易错点**\n番茄酱偏咸，盐少放。")
    traj = [{"tool": "substitute", "args": {"ingredient": "牛奶"}, "out": {"found": True, "options": [{"name": "豆浆", "why": "", "when": ""}]}}]
    new = P.render_card(kb, st, {"message": card, "recipes": ["noodle"]}, traj)
    assert new.startswith("推荐这道「番茄鸡蛋面」，酸甜开胃。") and "⏱ 约 15 分钟" in new and new.endswith("番茄酱偏咸，盐少放。"), new
    assert "黑芝麻" not in new and "- 半个西红柿" in new and "- 少许牛奶（没有牛奶的话可以不放，或用豆浆代替）" in new, new
    assert "4. 热锅倒油炒番茄" in new and "6. 下面，3-5分钟" in new and "🍅" not in new, new
    st.read = []                                                       # 模型没读原文也换（程序自己有菜谱库）
    assert "- 半个西红柿" in P.render_card(kb, st, {"message": card, "recipes": ["noodle"]}, [])
    # 用户这句在改菜（加料 / 改口味）：模型按要求改过的卡留着；要完整做法、只是缺 / 不要某几样：照样换
    dm = NS(intent="modify", full=False, reqs={}, asked=["辣椒"], added=[])
    assert P.render_card(kb, st, {"message": card, "recipes": ["noodle"]}, [], dm, NS(picks=[]), "能再辣一点吗") is None
    dq = NS(intent="", full=False, reqs={"口味": "清淡"}, asked=[], added=[])                       # “换一道清淡的”：推荐的新菜照样按原文
    assert "- 半个西红柿" in P.render_card(kb, st, {"message": card, "recipes": ["noodle"]}, [], dq, NS(picks=[]), "换一道，想吃清淡点的")
    df = NS(intent="modify", full=True, reqs={}, asked=["牛奶"], added=[])
    assert "- 少许牛奶（没有牛奶的话可以不放" in P.render_card(kb, st, {"message": card, "recipes": ["noodle"]}, [], df, NS(picks=[]), "")
    # 用户选了一道 / 问怎么做，模型只写了几句简略的步骤：整个换成原文的完整做法
    short = "这道「番茄鸡蛋面」的做法很简单：\n1. **煮面**：下面\n2. **炒番茄**：炒软"
    dp = NS(intent="", full=False, reqs={}, asked=[], added=[])
    new = P.render_card(kb, st, {"message": short, "recipes": ["noodle"]}, [], dp, NS(picks=[1]), "1")
    assert new.startswith("这是「番茄鸡蛋面」原文的完整做法") and "6. 下面，3-5分钟" in new, new
    assert P.render_card(kb, st, {"message": short, "recipes": ["noodle"]}, [], dp, NS(picks=[]), "谢谢") is None   # 没在要做法
    assert P.render_card(kb, st, {"message": short, "recipes": ["noodle"]}, [], NS(intent="", full=False, reqs={}, asked=[], added=["米饭"]),
                         NS(picks=[1]), "1吧，还有冷饭") is None                                            # 还说了新食材：不整个换
    st.read, st.reqs = ["noodle"], {"人数": "2 人份"}                    # 改了人数却没换算：不换
    assert P.render_card(kb, st, {"message": card, "recipes": ["noodle"]}, []) is None
    sc = [{"tool": "scale_recipe", "args": {}, "out": {"id": "noodle", "factor": 2, "ingredients": [{"name": "鸡蛋", "qty": 2.0, "unit": "个"},
                                                                                                    {"name": "牛奶", "qty": None, "unit": None}]}}]
    new = P.render_card(kb, st, {"message": card, "recipes": ["noodle"]}, sc)
    assert "- 鸡蛋 2个" in new and "- 牛奶 适量（没有牛奶的话可以不放）" in new, new
    ok += 1
    # ⑧ 重新试聊出的三处（12-03）：问番茄答番茄酱不算回答；说错原文的用量查出来并引原文；原文两份用料清单只列一份
    st, d, ref = at("noodle", "🍅番茄鸡蛋面🍜", "噢 好吧番茄用多少来着")
    assert d.asked == ["番茄"], d.asked
    codes, focus = run(st, d, ref, "这道菜的番茄酱只用 1 小勺（约 5ml），原文没有写具体量。", ["noodle"])
    assert "unanswered" in codes, codes
    codes, _ = run(st, d, ref, "原文只写了 1 个西红柿，没有写具体个数。", ["noodle"])
    assert "src_qty" in codes and "unanswered" not in codes, codes
    codes, _ = run(st, d, ref, "原文写的是半个西红柿，切丁炒出沙就行。", ["noodle"])
    assert not codes - {"read_recipe"}, codes
    assert not run(st, d, ref, "原文只写了 1 个西红柿。", ["noodle"], scoring=True)[0] - {"read_recipe", "unanswered"}   # 评测打分不查
    st, d, ref = at("noodle", "🍅番茄鸡蛋面🍜", "葱放多少")
    assert not run(st, d, ref, "葱放少许就行，原文写的是少许葱。", ["noodle"])[0] - {"read_recipe"}               # 单字的葱照旧看字
    lines = ["冷饭（500ml）", "鸡蛋 （1.5 // 1）", "香葱（1 颗）", "冷饭", "鸡蛋", "香葱", "熟肉（备选）", "葱"]
    assert P._dedupe_ings(lines, kb) == ["冷饭（500ml）", "鸡蛋 （1.5 // 1）", "香葱（1 颗）", "熟肉（备选）", "葱"], P._dedupe_ings(lines, kb)
    assert P._dedupe_ings(["鸡蛋", "2个鸡蛋"], kb) == ["鸡蛋", "2个鸡蛋"]                                    # 先有名字、后有用量：都留
    ok += 1
    # ⑨ 12-12 试聊出的几处：说了没有葱，回答却让“撒点葱花”；查到了菜却说“暂时没有”；没辣的菜说成“微辣”；认不出的配料名也去重
    st, d, ref = at("noodle", "🍅番茄鸡蛋面🍜", "没有葱咋办")
    codes, _ = run(st, d, ref, "可以不放葱，照样好吃。想要香味的话最后撒点葱。", ["noodle"])
    assert "adds_missing" in codes, codes
    codes, _ = run(st, d, ref, "可以不放葱，用一点洋葱代替，最后加点香油也行。", ["noodle"])
    assert "adds_missing" not in codes, codes
    card = "**🥬 用料**\n- 少许葱\n\n**👩‍🍳 做法**\n1. 撒上葱花\n\n葱可以不放。"         # 菜谱卡里的原文不算在劝用户加
    assert "adds_missing" not in run(st, d, ref, card, ["noodle"])[0]
    st = DialogState()
    d, ref = st.update("来个土豆菜", kb)
    none = "暂时没有用到番茄的菜谱。"
    tj = lambda n: [{"tool": "search_recipes", "args": {"include": ["番茄"]}, "out": {"total": n, "recipes": [{"name": "番茄炒蛋", "id": "f1"}] if n else []}}]
    hard = lambda tr: {h.code for h in check(kb, {"message": none, "recipes": []}, "来个番茄菜", [], ctx={"state": st, "diff": d, "ref": ref, "expects": [], "traj": tr, "focus": None})[0]}
    assert "found_but_none" in hard(tj(3)) and "found_but_none" not in hard(tj(0))
    st, d, ref = at("noodle", "🍅番茄鸡蛋面🍜", "好的")
    from ..consistency import fix_taste                                # 没辣的菜说成“微辣”：程序直接去掉（不退回）
    assert fix_taste("推荐这道「番茄鸡蛋面」，酸甜微辣。", kb, ["noodle"]) == ("推荐这道「番茄鸡蛋面」，酸甜。", ["微辣"])
    assert fix_taste("推荐这道「番茄鸡蛋面」，酸甜不辣，没有辣味。", kb, ["noodle"])[1] == []
    assert P._dedupe_ings(["大蒜 4 瓣", "盐 2g", "大蒜", "盐"], kb) == ["大蒜 4 瓣", "盐 2g"], P._dedupe_ings(["大蒜 4 瓣", "盐 2g", "大蒜", "盐"], kb)
    import app
    assert app.top_names([{"name": "红烧排骨"}] * 3) == "红烧排骨（3 个版本）"
    ok += 1
    # ⑤ 存档：本地模型的内容块（SimpleNamespace）存成普通 dict
    import app
    from ..local_llm import Blocks
    saved = app._plain([{"role": "assistant", "content": Blocks([NS(type="text", text="hi"),
                                                                  NS(type="tool_use", id="c1", name="final_answer", input={"recipes": ["x"]})])}])
    assert saved == [{"role": "assistant", "content": [{"type": "text", "text": "hi"},
                                                      {"type": "tool_use", "id": "c1", "name": "final_answer", "input": {"recipes": ["x"]}}]}], saved
    ok += 1
    print(f"改 / 问 / 完整做法的检查和兜底测试、菜谱卡按原文测试通过 {ok}/12（真实对话里的 14 句原话）")


if __name__ == "__main__":
    main()
