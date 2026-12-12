"""多轮对话规则测试（不用模型）：python -m agent.tests.test_dialog
1. 剧本（agent/scenarios.py）：每一轮的状态卡、“这一轮变了什么”、必须做的事，都要和期望一致
2. 回答检查：覆盖 / 不违反 / 有出处 / 有变化 / 必须动作，各有正例和反例
3. 整条流程（假模型）：退回 → 程序补查 → 直接列出查到的菜；程序补读菜谱；说不清就反问；存档恢复"""
from types import SimpleNamespace as NS
from .. import kb as K, tools as TL
from ..state import DialogState
from ..policy import expectations
from ..consistency import check
from ..scenarios import SCENARIOS

RECS = [("a", "火腿炒鸡蛋", ["火腿", "鸡蛋"]), ("b", "火腿煎蛋", ["火腿", "鸡蛋"]), ("c", "丝瓜火腿蛋汤", ["丝瓜", "火腿", "鸡蛋"]),
        ("d", "火腿蛋炒饭", ["米饭", "鸡蛋", "火腿", "葱"]), ("e", "番茄炒蛋", ["番茄", "鸡蛋"]), ("f", "番茄牛腩", ["番茄", "牛肉"]),
        ("g", "烤土豆", ["土豆"]), ("h", "土豆炖牛肉", ["土豆", "牛肉", "洋葱"]), ("i", "香菜拌牛肉", ["牛肉", "香菜"]),
        ("j", "酸辣土豆丝", ["土豆", "辣椒"]), ("k", "蛋炒饭", ["米饭", "鸡蛋"]), ("l", "葱油拌面", ["面条", "葱"]),
        ("m", "西红柿鸡蛋面", ["番茄", "鸡蛋", "面条"]), ("n", "清炒白菜", ["白菜"]), ("o", "漂亮的火腿花边煎蛋", ["火腿", "鸡蛋"]),
        ("p", "自制海鲜火腿蛋炒饭", ["米饭", "鸡蛋", "火腿", "虾仁", "鱿鱼"]), ("q", "【椒】什锦炒饭", ["米饭", "鸡蛋", "火腿", "青椒"]),
        ("r", "番茄土豆牛腩", ["牛腩", "土豆", "番茄", "豆瓣酱", "料酒"]), ("s", "蚝油卤牛肉", ["牛腱子", "蚝油", "胡萝卜"]),
        ("t", "土豆炖牛腱", ["牛腱子", "土豆"]), ("u", "酱牛腱子肉", ["牛腱子", "八角", "老抽"])]
COMMON = ("火腿 鸡蛋 米饭 番茄 土豆 香菜 葱 姜 蒜 盐 糖 油 青椒 洋葱 牛肉 鸡肉 猪肉 面条 虾 鱼 肉 豆腐 白菜 胡萝卜 黄瓜 茄子 辣椒 "
          "花生 丝瓜 面粉 牛腩 牛腱子 豆瓣酱 料酒 蚝油 鸭蛋 鸡胸肉").split()


def make_kb():
    recs = [{"id": i, "name": n, "ingredients": [{"name": x} for x in ings], "raw_ingredients": ings, "unrecognized": [],
             "mentioned_terms": [], "steps": ["放进烤箱烤 20 分钟"] if i == "g" else ["牛腱子冷水下锅煮5分钟", "电饭煲炖煮120分钟"] if i == "s" else ["切好", "炒熟"],
             "equipment": [{"name": "烤箱"}] if i == "g" else []} for i, n, ings in RECS]
    kb = K.KB(recs)
    for n in COMMON:                                     # 让常见食材达到“出现 ≥15 次”，进识别词表
        kb.inv[n] |= {f"pad{i}" for i in range(20)}
    return kb


def run_scenarios(kb):
    bad = []
    for sc in SCENARIOS:
        st = DialogState()
        for k, (text, want, ans) in enumerate(sc["turns"], 1):
            d, ref = st.update(text, kb)
            ex = expectations(d, ref, st, kb)
            got = {"have": sorted(st.have), "avoid": dict(st.avoid), "added": d.added, "gone": d.gone, "picks": ref.picks,
                   "complaint": d.complaint, "refers_all": d.refers_all, "ing": d.ingredient_turn,
                   "expect": sorted(e.code for e in ex), "intent": d.intent, "asked": d.asked}
            for key, w in want.items():
                if key == "reqs":
                    diff = {a: (st.reqs.get(a), b) for a, b in w.items() if st.reqs.get(a) != b}
                    if diff:
                        bad.append((sc["id"], k, text, "reqs", diff))
                    continue
                g = got[key]
                w2 = sorted(w) if key in ("have", "expect") else w
                if g != w2:
                    bad.append((sc["id"], k, text, key, f"期望 {w2}，得到 {g}"))
            if ans:
                msg = "、".join(f"「{kb.recs[r]['name']}」" for r in ans)
                st.after_answer(text, {"recipes": ans}, msg, [], kb)
    return bad


def ctx_for(kb, turns, text, traj=()):
    """按前几轮建好状态卡，再处理 text；返回 check 要的 ctx。"""
    st = DialogState()
    for t, ans, msg in turns:
        st.update(t, kb)
        st.after_answer(t, {"recipes": ans}, msg, [], kb)
    d, ref = st.update(text, kb)
    return {"state": st, "diff": d, "ref": ref, "expects": expectations(d, ref, st, kb), "traj": list(traj)}


def codes(kb, final, text, ctx):
    hard, _ = check(kb, final, text, [], ctx=ctx)
    return {h.code for h in hard}


def run_checks(kb):
    n = 0
    L1 = ("有火腿和鸡蛋能做啥", ["a", "b", "c"], "可以做：「火腿炒鸡蛋」「火腿煎蛋」「丝瓜火腿蛋汤」")
    S = lambda inc: {"tool": "search_recipes", "args": {"include": inc}, "out": {}}
    G = lambda rid: {"tool": "get_recipe", "args": {"recipe_id": rid}, "out": {"id": rid, "name": kb.recs[rid]["name"]}}
    # 覆盖：“下饭”不能算提到米饭（真实对话第 3 轮）
    c = ctx_for(kb, [L1], "1吧，冰箱里还有冷饭", [G("a")])
    f = {"message": "推荐这道「火腿炒鸡蛋」，咸香下饭，适合当早餐或配粥。", "recipes": ["a"]}
    assert codes(kb, f, "1吧，冰箱里还有冷饭", c) == {"coverage"}, codes(kb, f, "1吧，冰箱里还有冷饭", c)
    f2 = {"message": "推荐「火腿炒鸡蛋」。冷饭可以最后一起下锅炒，就成了火腿蛋炒饭。", "recipes": ["a"]}
    assert not codes(kb, f2, "1吧，冰箱里还有冷饭", c)
    n += 2
    # 必须动作：分开搜不算；三样放一起搜才算（真实对话第 6 轮）
    c = ctx_for(kb, [L1], "火腿 鸡蛋 米饭", [S(["火腿", "鸡蛋"]), S(["米饭"])])
    f = {"message": "可以做「火腿蛋炒饭」，三样全用上。", "recipes": ["d"]}
    assert codes(kb, f, "火腿 鸡蛋 米饭", c) == {"search_all"}
    c["traj"] = [S(["火腿", "鸡蛋", "冷饭"])]
    assert not codes(kb, f, "火腿 鸡蛋 米饭", c)
    n += 2
    # 有变化：照抄上一次的回答（真实对话第 4、5 轮）；用户要求“再说一遍”不算
    old = "用火腿和鸡蛋可以做这几道：\n1. **火腿炒鸡蛋**：家常快手，火腿咸香下饭。\n2. **火腿煎蛋**：外脆里嫩。\n3. **丝瓜火腿蛋汤**：清爽。"
    c = ctx_for(kb, [("有火腿和鸡蛋能做啥", ["a", "b", "c"], old)], "你有没有看清楚我说的食材，三样", [S(["火腿", "鸡蛋"])])
    got = codes(kb, {"message": old, "recipes": ["a", "b", "c"]}, "你有没有看清楚我说的食材，三样", c)
    assert "copy" in got, got
    c = ctx_for(kb, [("有火腿和鸡蛋能做啥", ["a", "b", "c"], old)], "再说一遍")
    assert "copy" not in codes(kb, {"message": old, "recipes": ["a", "b", "c"]}, "再说一遍", c)
    n += 2
    # 有出处：编号列表里的加粗菜名也查；简称对得上原名不算编造；做法步骤不当成菜名
    c = ctx_for(kb, [], "火腿鸡蛋能做啥", [S(["火腿", "鸡蛋"])])
    c["state"].seen = ["a", "o"]
    f = {"message": "1. **火腿煎蛋**：外脆里嫩。\n2. **神仙炒蛋**：嫩滑。", "recipes": ["a"]}
    assert codes(kb, f, "火腿鸡蛋能做啥", c) == {"ungrounded"}
    f = {"message": "1. **火腿煎蛋**：外脆里嫩。\n2. **火腿炒鸡蛋**：快手。", "recipes": ["a", "o"]}
    assert not codes(kb, f, "火腿鸡蛋能做啥", c)
    f = {"message": "推荐「火腿炒鸡蛋」。\n**👩‍🍳 做法**\n1. **切火腿**：切丁。\n2. **打蛋液**：加盐。", "recipes": ["a"]}
    assert not codes(kb, f, "火腿鸡蛋能做啥", c)
    n += 3
    # 不违反：不要的食材；说明了可以不放就行；没有的厨具
    c = ctx_for(kb, [], "有牛肉，不要香菜", [S(["牛肉"])])
    assert codes(kb, {"message": "推荐「香菜拌牛肉」。", "recipes": ["i"]}, "有牛肉，不要香菜", c) == {"avoid"}
    assert not codes(kb, {"message": "推荐「香菜拌牛肉」，香菜可以不放。", "recipes": ["i"]}, "有牛肉，不要香菜", c)
    c = ctx_for(kb, [("有土豆", ["g", "j"], "「烤土豆」「酸辣土豆丝」")], "没有烤箱", [S(["土豆"])])
    assert codes(kb, {"message": "推荐「烤土豆」。", "recipes": ["g"]}, "没有烤箱", c) == {"equipment"}
    assert not codes(kb, {"message": "推荐「酸辣土豆丝」。", "recipes": ["j"]}, "没有烤箱", c)
    n += 4
    # 必须动作：选了第几道要读原文；上一轮读过就不用再读
    c = ctx_for(kb, [("番茄鸡蛋能做啥", ["e", "m"], "「番茄炒蛋」「西红柿鸡蛋面」")], "第二道怎么做")
    f = {"message": "「西红柿鸡蛋面」的做法：煮面，炒番茄鸡蛋，浇上。", "recipes": ["m"]}
    assert codes(kb, f, "第二道怎么做", c) == {"read_recipe"}
    c["traj"] = [G("m")]
    assert not codes(kb, f, "第二道怎么做", c)
    n += 2
    # 有出处 ③：说“没有「X」”，X 却查到过
    c = ctx_for(kb, [], "行", [])
    c["state"].seen = ["d", "q"]
    f = {"message": "不客气。另外库里没有「什锦炒饭」这道。", "recipes": []}
    assert "denies_known" in codes(kb, f, "行", c)
    f = {"message": "暂时没有红烧肉的菜谱，推荐口味相近的「火腿蛋炒饭」。", "recipes": ["d"]}
    assert "denies_known" not in codes(kb, f, "红烧肉怎么做", c)
    n += 2
    # 对原文：做法里的时间（没写“约”）要在原文里；💡 提示、写了“约”的不查
    c = ctx_for(kb, [], "烤土豆怎么做", [G("g")])
    f = {"message": "「烤土豆」\n**👩‍🍳 做法**\n1. **烤**：放进烤箱烤 30 分钟。", "recipes": ["g"]}
    assert codes(kb, f, "烤土豆怎么做", c) == {"number"}, codes(kb, f, "烤土豆怎么做", c)
    f = {"message": "「烤土豆」\n**👩‍🍳 做法**\n1. **烤**：放进烤箱烤 20 分钟，再焖约 5 分钟。\n💡 烤到 30 分钟时看一眼", "recipes": ["g"]}
    assert not codes(kb, f, "烤土豆怎么做", c)
    n += 2
    # 系统用语只记录
    _, soft = check(kb, {"message": "库里有这几道，都已检查为安全：「火腿炒鸡蛋」", "recipes": ["a"]}, "火腿鸡蛋", [], ctx=ctx_for(kb, [], "火腿鸡蛋", [S(["火腿", "鸡蛋"])]))
    assert any(x.code == "sysword" for x in soft)
    n += 1
    # 回应：改菜时问到的食材回答里要提到；照抄后加一行也算照抄；改人数后重写同一道菜不算照抄
    old = "推荐这道「蚝油卤牛肉」，咸鲜入味。\n**👩‍🍳 做法**\n1. **焯水**：牛腱子冷水下锅煮 5 分钟。\n2. **炖**：电饭煲炖煮 120 分钟。"
    c = ctx_for(kb, [("蚝油卤牛肉怎么做", ["s"], old)], "能放点土豆吗？")
    assert codes(kb, {"message": old + "\n💡 炖到软烂即可。", "recipes": ["s"]}, "能放点土豆吗？", c) == {"unanswered", "copy"}
    assert not codes(kb, {"message": "可以放土豆，第 2 步炖到 90 分钟时放进去，再炖 30 分钟。", "recipes": ["s"]}, "能放点土豆吗？", c)
    c = ctx_for(kb, [("蚝油卤牛肉怎么做", ["s"], old)], "改成4人份")
    assert "copy" not in codes(kb, {"message": old.replace("咸鲜入味。", "咸鲜入味。🍽 约 4 人份"), "recipes": ["s"]}, "改成4人份", c)
    n += 3
    # 程序清理：开头的“同上，但…”、别的菜抄来的提示、易错点重复提示
    from ..consistency import sanitize, clean_lines
    assert sanitize("同上，但电饭煲炖煮时间是按牛肉计算的。") == "电饭煲炖煮时间是按牛肉计算的。" and not sanitize("同上")
    prev = "💡 融合了牛腱和胡萝卜的口感，适合当家常菜。"
    cur = ("推荐「酱牛腱子肉」。\n**👩‍🍳 做法**\n1. **煮**：煮 45 分钟。💡 煮完不要捞出，泡一晚更入味。\n"
           "💡 融合了牛腱和胡萝卜的口感，适合当家常菜。\n\n**⚠️ 易错点**\n煮完不要捞出，泡一晚更入味。")
    text, k = clean_lines(cur, [prev])
    assert k == 2 and "融合了" not in text and "易错点" not in text and "泡一晚更入味" in text, (k, text)
    n += 2
    # 程序推荐：少买东西的排前面，菜名去修饰，同名只留一道，显示用户的说法
    from ..policy import program_search, fallback_answer
    st = DialogState()
    st.update("火腿鸡蛋还有冷饭", kb)
    prog = program_search(TL.ToolsV3(kb, use_dense=False), st, {})
    ids = [r["id"] for r in prog["recipes"]]
    assert ids.index("d") < ids.index("p") and ids.index("q") < ids.index("p"), ids
    fb = fallback_answer(prog, st)
    assert "冷饭" in fb["message"] and "【" not in fb["message"] and "**海鲜火腿蛋炒饭**（还要准备：虾仁、鱿鱼）" in fb["message"], fb
    n += 1
    return n


# ---------------- 整条流程（假模型）
def tu(i, name, args):
    return NS(type="tool_use", id=i, name=name, input=args)


def txt(t):
    return NS(type="text", text=t)


def run_flow(kb):
    from ..chat import ChatSession
    from ..local_llm import Blocks
    from .test_chat import valid
    from .test_chat_robust import FakeLocal

    def B(*items):
        b = Blocks(list(items))
        b.raw, b.broken = None, False
        return b

    def S(*items):
        return (B(*items), [])

    T = TL.ToolsV3(kb, use_dense=False)
    n = 0
    turn1 = [S(tu("s1", "search_recipes", {"include": ["火腿", "鸡蛋"]})),
             S(txt("用火腿和鸡蛋可以做这几道：\n1. **火腿炒鸡蛋**：家常快手。\n2. **火腿煎蛋**：外脆里嫩。"),
               tu("f1", "final_answer", {"message": "同上", "recipes": ["a", "b"]}))]
    bad2 = S(txt("推荐这道「火腿炒鸡蛋」，咸香下饭，适合当早餐。"), tu("f2", "final_answer", {"message": "同上", "recipes": ["a"]}))

    # 1. 选了第 1 道又说有冷饭，模型没管冷饭 → 不推翻用户的选择、不退回，程序在末尾补一句能用上冷饭的菜
    c = FakeLocal(turn1 + [S(tu("g1", "get_recipe", {"recipe_id": "a"})), bad2])
    s = ChatSession(c, T, robust=True, track=True)
    s.ask("有火腿和鸡蛋能做啥")
    m, traj, final = s.ask("1吧，冰箱里还有冷饭")
    tools = [x["tool"] for x in traj]
    assert tools == ["_state", "_ref", "get_recipe", "_program_search", "_guard_append"], tools
    assert m.startswith("推荐这道「火腿炒鸡蛋」") and "另外，你说还有冷饭" in m and "「火腿蛋炒饭」" in m, m
    assert final["recipes"][0] == "a" and "d" in final["recipes"] and c.n == 4, (final, c.n)
    sent = c.seen[2][-1]["content"][-1]["text"]
    assert "冷饭" in sent and "用户目前有" in sent and "本轮新增 米饭" in sent, sent      # 附在用户话后面的状态说明
    assert "另外，你说还有冷饭" in s.msgs[-1]["content"][0]["text"]                   # 历史里记的是给用户看的
    assert any("查到过" in b.get("text", "") for b in s.pending if isinstance(b, dict))  # 查到的菜留作下一轮的证据
    assert s.state.items()[0][0] == "a" and len(s.state.items()) == 2                 # 补的那句不打乱“第几道”：“2”仍指原来菜单的第 2 道
    valid(s.msgs)
    n += 1

    # 2. 照抄上一次的回答：退回一次还照抄 → 不再让它重答，直接列出程序查到的菜；接着说“行谢谢”程序直接回复
    copy = S(txt("用火腿和鸡蛋可以做这几道：\n1. **火腿炒鸡蛋**：家常快手。\n2. **火腿煎蛋**：外脆里嫩。"),
             tu("fc", "final_answer", {"message": "同上", "recipes": ["a", "b"]}))
    c = FakeLocal(turn1 + [copy, copy])
    s = ChatSession(c, T, robust=True, track=True)
    s.ask("有火腿和鸡蛋能做啥")
    m, traj, final = s.ask("火腿 鸡蛋 米饭")
    assert m.startswith("按你说的 火腿、鸡蛋、米饭") and "火腿蛋炒饭" in m and "fallback_list" in s.events, (m, s.events)
    assert final["recipes"][0] == "d" and "check:copy" in s.events and c.n == 4, (final, c.n)
    hist = __import__("json").dumps(s.msgs, ensure_ascii=False, default=str)
    assert '"ok": false' not in hist, "被退回的回答不该留在历史里"
    last = s.msgs[-1]["content"]
    assert last[0]["text"].startswith("按你说的") and last[1]["input"]["recipes"] == final["recipes"], last
    valid(s.msgs)
    m, traj, final = s.ask("行谢谢")
    assert m.startswith("不客气") and c.n == 4 and final.get("_smalltalk"), m                # 没有调模型
    assert "查到过" in __import__("json").dumps(s.msgs[-2], ensure_ascii=False, default=str)  # 证据进了历史
    valid(s.msgs)
    d, ref = s.state.update("1", kb)                                   # 列出的菜也进了“最近推荐”，接着说“1”能认出
    assert ref.picks == [1] and s.state.items()[0][0] == "d", (ref, s.state.rec_lists)
    n += 1

    # 2b. 没选菜、只是漏了米饭：退回一次还漏 → 保留回答，末尾补一句三样都能用上的菜
    part = S(tu("s2", "search_recipes", {"include": ["火腿", "鸡蛋"]}))
    miss = S(txt("可以做「火腿炒鸡蛋」，咸香下饭。"), tu("fm", "final_answer", {"message": "同上", "recipes": ["a"]}))
    c = FakeLocal([part, miss, miss])
    s = ChatSession(c, T, robust=True, track=True)
    m, traj, final = s.ask("火腿 鸡蛋 米饭")
    assert m.startswith("可以做「火腿炒鸡蛋」") and "火腿、鸡蛋、米饭都能用上的有「火腿蛋炒饭」" in m and c.n == 3, (m, c.n)
    n += 1

    # 2c. 寒暄：整句只是“你好 / 谢谢 / 拜拜”程序直接回复；“好”在回答上一轮的提问时交给模型；带内容的交给模型
    s = ChatSession(FakeLocal([]), T, robust=True, track=True)
    for t, want in [("hi", "你好"), ("你好！", "你好"), ("谢谢啦", "不客气"), ("拜拜", "拜拜"), ("嗯嗯", "好的")]:
        assert s._smalltalk(t) and s._smalltalk(t).startswith(want), t
    for t in ["谢谢，那第二道呢", "hi 火腿和鸡蛋能做啥", "好吃吗", "1"]:
        assert s._smalltalk(t) is None, t
    s.state.answers = [{"q": "x", "msg": "要不要我把做法发给你？", "recipes": []}]
    assert s._smalltalk("好") is None and s._smalltalk("谢谢") is not None
    n += 1

    # 2d. 改正在聊的菜：照抄上一轮 → 不列新菜单，换成程序能确定的事实（原文有没有用到、可参考的做法），菜不换
    howto = [S(tu("g", "get_recipe", {"recipe_id": "s"})),
             S(txt("推荐这道「蚝油卤牛肉」，咸鲜入味。\n**👩‍🍳 做法**\n1. **焯水**：牛腱子冷水下锅煮 5 分钟。\n2. **炖**：电饭煲炖煮 120 分钟。"),
               tu("f", "final_answer", {"message": "同上", "recipes": ["s"]}))]
    copy2 = S(txt("同上，推荐这道「蚝油卤牛肉」，咸鲜入味。\n**👩‍🍳 做法**\n1. **焯水**：牛腱子冷水下锅煮 5 分钟。\n2. **炖**：电饭煲炖煮 120 分钟。"),
              tu("f2", "final_answer", {"message": "同上", "recipes": ["s"]}))
    c = FakeLocal(howto + [copy2, copy2])
    s = ChatSession(c, T, robust=True, track=True)
    s.ask("蚝油卤牛肉怎么做")
    m, traj, final = s.ask("我想放土豆进去，会不会更好吃呢")
    tools = [x["tool"] for x in traj]
    assert tools[0] == "_intent" and "fallback_list" not in s.events and "fallback_facts" in s.events, (tools, s.events)
    assert "原文没有用到土豆" in m and "「土豆炖牛腱」" in m and final["recipes"][0] == "s", m
    assert "按牛腱子" not in m and s.state.focus() and s.state.focus()[0] == "s"          # 菜没换
    valid(s.msgs)
    n += 1

    # 2e. 选了第 1 道、问能不能放土豆和胡萝卜，回答没回应 → 不退回，末尾补一句事实
    lst2 = [S(tu("s1", "search_recipes", {"include": ["牛腱子"]})),
            S(txt("可以做：\n1. **酱牛腱子肉**：咸香。\n2. **蚝油卤牛肉**：咸鲜。"), tu("f1", "final_answer", {"message": "同上", "recipes": ["u", "s"]}))]
    noans = S(txt("推荐这道「酱牛腱子肉」，咸香入味。\n**👩‍🍳 做法**\n1. **煮**：放进电饭锅煮熟。"),
              tu("f5", "final_answer", {"message": "同上", "recipes": ["u"]}))
    c = FakeLocal(lst2 + [S(tu("g2", "get_recipe", {"recipe_id": "u"})), noans])
    s = ChatSession(c, T, robust=True, track=True)
    s.ask("牛腱子能做啥")
    m, traj, final = s.ask("1 放土豆和胡萝卜行吗")
    assert m.startswith("推荐这道「酱牛腱子肉」") and "补充一下（关于土豆、胡萝卜）" in m and "原文没有用到土豆、胡萝卜" in m, m
    assert c.n == 4 and final["recipes"][0] == "u", c.n                                   # 没有退回重答
    n += 1

    # 3. 选了第二道却不读原文 → 第 2 次程序补读 → 通过
    lst = [S(tu("s1", "search_recipes", {"include": ["番茄", "鸡蛋"]})),
           S(txt("可以做：\n1. **番茄炒蛋**：快手。\n2. **西红柿鸡蛋面**：一碗搞定。"), tu("f1", "final_answer", {"message": "同上", "recipes": ["e", "m"]}))]
    noread = S(txt("「西红柿鸡蛋面」：煮面，炒番茄鸡蛋，浇在面上。"), tu("f4", "final_answer", {"message": "同上", "recipes": ["m"]}))
    c = FakeLocal(lst + [noread, noread, noread])
    s = ChatSession(c, T, robust=True, track=True)
    s.ask("番茄鸡蛋能做啥")
    m, traj, final = s.ask("第二道怎么做")
    assert any(x["tool"] == "_program_read" for x in traj) and final["recipes"] == ["m"], [x["tool"] for x in traj]
    assert "m" in s.state.read
    n += 1

    # 4. 说不清指哪道 → 直接反问，不调模型；状态卡能存档、恢复
    c = FakeLocal(lst)
    s = ChatSession(c, T, robust=True, track=True)
    s.ask("番茄鸡蛋能做啥")
    calls = c.n
    m, _, final = s.ask("第九道")
    assert final.get("_ask") and "哪一道" in m and c.n == calls
    st2 = DialogState.from_dict(__import__("json").loads(__import__("json").dumps(s.state.to_dict())))
    d, ref = st2.update("第二道怎么做", kb)
    assert ref.picks == [2] and st2.have == {"番茄": "番茄", "鸡蛋": "鸡蛋"}
    n += 1

    # 5. 不开 track（评测）：不附状态说明，行为和以前一样
    c = FakeLocal(turn1)
    s = ChatSession(c, T, robust=True)
    s.ask("有火腿和鸡蛋能做啥")
    assert c.seen[0][-1]["content"][-1]["text"] == "有火腿和鸡蛋能做啥"
    n += 1
    return n


def main():
    kb = make_kb()
    bad = run_scenarios(kb)
    for x in bad:
        print("  ✗", x)
    assert not bad, f"{len(bad)} 处不对"
    nt = sum(len(s["turns"]) for s in SCENARIOS)
    kinds = sorted({s["kind"] for s in SCENARIOS})
    nc = run_checks(kb)
    nf = run_flow(kb)
    print(f"多轮剧本测试通过：剧本 {len(SCENARIOS)} 段 / {nt} 轮（{len(kinds)} 类：{'、'.join(kinds)}）"
          f" + 回答检查 {nc} 条 + 整条流程 {nf} 条")


if __name__ == "__main__":
    main()
