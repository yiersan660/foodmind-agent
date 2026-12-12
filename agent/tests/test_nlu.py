"""输入理解：训练数据的格式、规则 + 小模型的接法（用假模型测，不需要 torch）：python -m agent.tests.test_nlu
  ① 训练样本：整句一条、每个食材一条（【】标出来），上下文前缀
  ② 小模型有把握时按模型：意图、每个食材的态度（“但是有火腿”记成有、“问到”不记）、口味、过敏；没把握照旧用规则
  ③ 网页：模型认出的过敏 / 不辣并进画像；说了喜欢辣，模型往工具里加的“不吃辣”被去掉
  ④ 考题打分的三种做法（规则 / 只用模型 / 规则 + 模型）都能跑"""
import os
from types import SimpleNamespace as NS
from .. import kb as K, tools as TL, state as S
from ..nlu_data import prefix, examples_of, POL, INTENTS, TASTE, ALLERGENS, DIETS


def make_kb():
    r = lambda rid, name, ings: {"id": rid, "name": name, "ingredients": [{"name": x, "raw": x} for x in ings], "raw_ingredients": ings,
                                 "steps": ["炒", "煮", "盛出"], "unrecognized": [], "mentioned_terms": []}
    recs = [r("rice", "鸡蛋炒饭", ["鸡蛋", "米饭", "火腿肠", "胡萝卜", "大白菜"]), r("fish", "红烧鱼", ["鱼", "姜", "料酒"])]
    recs += [r(f"f{i}", f"f{i}", ["鸡蛋", "米饭", "火腿", "胡萝卜", "大白菜", "番茄", "鱼", "香菜"]) for i in range(20)]
    return K.KB(recs)


class Stub:
    """假的小模型：按关键词给概率（只为测接法）。"""
    def predict(self, text, pre, spans=()):
        one = lambda n, k, p=0.95: [p if i == k else (1 - p) / (n - 1) for i in range(n)]
        intent = one(3, INTENTS.index("question")) if "去皮" in text else one(3, 0, 0.5)
        taste = one(4, TASTE.index("喜欢辣")) if "喜欢吃辣" in text else one(4, 0)
        al = [0.9 if (a == "鱼" and "起疹子" in text) else 0.01 for a in ALLERGENS]
        pol = []
        for s, e in spans:
            w = text[s:e]
            pol.append(one(5, POL.index("有")) if w == "火腿" else one(5, POL.index("没有")) if w in ("胡萝卜", "大白菜")
                       else one(5, POL.index("问到")) if "去皮" in text else one(5, 0, 0.4))
        return {"intent": intent, "full": 0.01, "taste": taste, "allergens": al, "diets": [0.01] * 4, "pol": pol}


def main():
    kb = make_kb()
    ok = 0
    # ① 训练样本
    pre = prefix("🍅鸡蛋炒饭🍜", ["火腿"], {"香菜": "不要"})
    assert pre == "[聊:鸡蛋炒饭][有:火腿][不要:香菜] ", pre
    ex = examples_of("没有胡萝卜，有火腿", pre, {"intent": "modify", "full": False, "m": {"胡萝卜": "没有", "火腿": "有"}, "taste": "没说",
                                               "allergens": [], "diets": []}, kb, True)
    assert ex[0]["kind"] == "sent" and ex[0]["intent"] == INTENTS.index("modify") and ex[0]["taste"] == 0 and ex[0]["allergens"] == [0] * 9
    assert [x["input"] for x in ex[1:]] == [pre + "没有【胡萝卜】，有火腿", pre + "没有胡萝卜，有【火腿】"] and [POL[x["pol"]] for x in ex[1:]] == ["没有", "有"]
    ex = examples_of("番茄要去皮吗", "[聊:无] ", {"intent": None, "full": None, "m": {}, "taste": None, "allergens": None, "diets": None}, kb, False)
    assert ex[0]["intent"] == ex[0]["full"] == ex[0]["taste"] == -1 and ex[0]["allergens"] is None and len(ex) == 1   # 没答案的不学
    ok += 1
    # ② 规则 + 小模型
    S._NLU.update(m=Stub(), tried=True)

    def at(*said, focus=("rice", "鸡蛋炒饭")):
        st = S.DialogState()
        if focus:
            st.rec_lists, st.last_ids = [[focus]], [focus[0]]
        out = None
        for t in said:
            out = st.update(t, kb)
        return st, out[0]
    st, d = at("没有胡萝卜和大白菜，但是有火腿，告诉我怎么做")
    assert d.intent == "modify" and "火腿" in st.have and "火腿" in d.asked and st.avoid.get("胡萝卜") == "没有", (d, st.have, st.avoid)
    st, d = at("番茄要去皮吗")
    assert d.intent == "question" and d.asked == ["番茄"] and "番茄" not in st.have, (d.intent, d.asked, st.have)
    st, d = at("我挺喜欢吃辣的", focus=None)
    assert d.taste == st.taste == "喜欢辣" and st.reqs["口味"] == "喜欢辣", (d.taste, st.reqs)
    st, d = at("孩子吃鱼会起疹子", focus=None)
    assert d.allergens == ["鱼"], d.allergens
    st, d = at("好的谢谢")                                                 # 模型没把握（0.5）：意图照旧按规则
    assert d.intent == "" and not d.taste
    ok += 1
    # ③ 网页：过敏并进画像；喜欢辣时去掉工具参数里的“不吃辣”
    from ..chat import ChatSession
    from ..local_llm import Blocks
    from .test_chat_robust import FakeLocal

    def B(*items):
        b = Blocks(list(items))
        b.raw, b.broken = None, False
        return (b, [])
    tu = lambda i, name, args: NS(type="tool_use", id=i, name=name, input=args)
    T = TL.ToolsV3(kb, use_dense=False)
    c = FakeLocal([B(tu("s1", "search_recipes", {"include": ["鸡蛋"], "diets": ["不吃辣"]})),
                   B(NS(type="text", text="推荐「鸡蛋炒饭」。"), tu("f1", "final_answer", {"recipes": ["rice"]}))])
    sess = ChatSession(c, T, robust=True, track=True, guard=True, protocol="v2")
    m, traj, final = sess.ask("我挺喜欢吃辣的，孩子吃鱼会起疹子，有鸡蛋")
    sr = next(x for x in traj if x["tool"] == "search_recipes")
    assert "不吃辣" not in (sr["args"].get("diets") or []) and "dropped:不吃辣" in sess.events, (sr, sess.events)
    assert "鱼" in sess.profile.get("allergens", []), sess.profile
    ok += 1
    # ④ 考题打分：三种做法都能跑（假模型的分数没有意义）
    from .. import nlu_eval as N
    os.environ["FM_NLU"] = "stub"
    cases = N.load()[:30]
    import agent.gen.common as GC
    real = GC.load_kb()
    for f in (N.predict_rules, N.predict_model):
        preds = [f(x, real) for x in cases]
        N.score(cases, preds)
    os.environ.pop("FM_NLU", None)
    S._NLU.update(m=None, tried=False)
    ok += 1
    print(f"输入理解（训练数据、规则 + 小模型的接法）测试通过 {ok}/4")


if __name__ == "__main__":
    main()
