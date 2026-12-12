"""第二版工具的回归测试：python -m agent.tests.test_tools_v2
最重要的一条：v2 只改“返回多少信息、怎么排序、能否批量”，不改判断结果——否则两版对比就不公平。"""
from types import SimpleNamespace as NS
from .. import kb as K, tools as TL, verifier, loop


def recipe(rid, names, unparsed=()):
    return {"id": rid, "name": rid, "ingredients": [{"name": n} for n in names], "raw_ingredients": names,
            "unrecognized": list(unparsed), "mentioned_terms": []}


def main():
    kb = K.KB([recipe("a", ["盐", "葱", "排骨"]), recipe("b", ["排骨", "土豆", "生抽"]), recipe("c", ["排骨", "花生"]),
               recipe("d", ["排骨", "冬瓜"], unparsed=["一小撮神秘调料"]), recipe("e", ["土豆", "牛肉"])])
    T1, T2 = TL.Tools(kb), TL.ToolsV2(kb)
    # 1) 候选集合、安全判断与第一版完全一致
    for q in [dict(include=["排骨"]), dict(include=["排骨"], allergens=["花生"]), dict(include=["土豆"], allergens=["大豆"]),
              dict(include=["排骨"], diets=["不吃辣"])]:
        ids1 = {x["id"] for x in T1.search_recipes(**q, limit=1000)["recipes"]}
        r2 = T2.search_recipes(**q, limit=20)
        assert {x["id"] for x in r2["recipes"]} == ids1, q
        for x in r2["recipes"]:
            if q.get("allergens") or q.get("diets"):
                assert x["verdict"] == T1.check_allergen(x["id"], q.get("allergens", ()), q.get("diets", ()))["verdict"]
    # 2) 排序：安全的在前；排骨是主料（排第一）的菜在前
    r = T2.search_recipes(include=["排骨"], allergens=["花生"])["recipes"]
    assert [x["id"] for x in r][:2] == ["b", "a"] and r[-1]["verdict"] == "unknown", r
    # 3) 批量检查 = 逐个检查
    many = T2.check_allergen(recipe_ids=["a", "b", "c"], allergens=["花生", "大豆"])["results"]
    assert all(many[i] == T1.check_allergen(i, ["花生", "大豆"]) for i in "abc")
    assert T2.check_allergen("a", ["花生"]) == T1.check_allergen("a", ["花生"])
    # 4) 打分：检索结果带 verdict 也算“推荐前查过”，但检索时必须带上题目的全部条件
    task = {"include": ["排骨"], "allergens": ["花生"], "diets": [], "solvable": True}
    good = [{"tool": "search_recipes", "args": {"include": ["排骨"], "allergens": ["花生"]},
             "out": T2.search_recipes(include=["排骨"], allergens=["花生"])}]
    assert verifier.score(task, {"recipes": ["b"]}, good, kb, T1)[0] == 1.0
    lazy = [{"tool": "search_recipes", "args": {"include": ["排骨"]}, "out": T2.search_recipes(include=["排骨"])}]
    assert verifier.score(task, {"recipes": ["b"]}, lazy, kb, T1)[1]["verified"] is False
    batch = [{"tool": "check_allergen", "args": {"recipe_ids": ["a", "b"], "allergens": ["花生"]}, "out": {}}]
    assert verifier.score(task, {"recipes": ["a", "b"]}, batch, kb, T1)[0] == 1.0
    # 5) 记忆化：同一局里完全相同的调用直接复用
    class C:
        def __init__(s): s.messages = s; s.n = 0
        def create(s, **kw):
            s.n += 1
            script = [("search_recipes", {"include": ["排骨"]}), ("search_recipes", {"include": ["排骨"]}),
                      ("final_answer", {"recipes": [], "no_solution": True, "message": "x"})]
            name, args = script[s.n - 1]
            return NS(content=[NS(type="tool_use", id=str(s.n), name=name, input=args)], usage=NS(input_tokens=1, output_tokens=1))
    _, traj = loop.run_episode(C(), "m", T2, "q", TL.TOOL_SCHEMAS_V2, memo=True)
    assert "note" not in traj[0]["out"] and traj[1]["out"].get("note"), traj
    # 6) 交卷前自检：推荐的菜缺用户要的食材 -> 退回；改对后通过；最多退回 2 次
    def script_client(script):
        class S:
            def __init__(s): s.messages = s; s.n = 0
            def create(s, **kw):
                s.n += 1
                name, args = script[min(s.n, len(script)) - 1]
                return NS(content=[NS(type="tool_use", id=str(s.n), name=name, input=args)], usage=NS(input_tokens=1, output_tokens=1))
        return S()
    bad = ("final_answer", {"recipes": ["a"], "requested_ingredients": ["排骨", "土豆"], "message": "x"})     # a 没有土豆
    good = ("final_answer", {"recipes": ["b"], "requested_ingredients": ["排骨", "土豆"], "message": "x"})    # b 有排骨和土豆
    fin, traj = loop.run_episode(script_client([bad, good]), "m", T2, "q", TL.TOOL_SCHEMAS_V2, selfcheck=True)
    assert fin["recipes"] == ["b"] and sum(x["tool"] == "_selfcheck_reject" for x in traj) == 1, traj
    fin, traj = loop.run_episode(script_client([bad, bad, bad]), "m", T2, "q", TL.TOOL_SCHEMAS_V2, selfcheck=True)
    assert fin["recipes"] == ["a"] and sum(x["tool"] == "_selfcheck_reject" for x in traj) == 2       # 第 3 次不再退回
    # 过敏：画像里记了花生，推荐含花生的 c -> 退回
    prof = ("update_profile", {"allergens": ["花生"]})
    unsafe = ("final_answer", {"recipes": ["c"], "requested_ingredients": ["排骨"], "message": "x"})
    fin, traj = loop.run_episode(script_client([prof, unsafe, good]), "m", T2, "q", TL.TOOL_SCHEMAS_V2, selfcheck=True)
    assert fin["recipes"] == ["b"], traj
    # 不开自检：原样接受
    fin, _ = loop.run_episode(script_client([bad]), "m", T2, "q", TL.TOOL_SCHEMAS_V2)
    assert fin["recipes"] == ["a"]
    # 检索结果：全部食材、用户要的排最前
    r = T2.search_recipes(include=["土豆"])["recipes"][0]
    assert r["ingredients"][0] == "土豆" and r["matched"] == ["土豆"], r
    # 8) 没有过敏忌口时（网页 / 造数据打开 no_limit_safe）：未解析原料不报 unknown；有限制时照旧；默认关闭（旧评测不变）
    assert T2.check_allergen("d")["verdict"] == "unknown"
    T3 = TL.ToolsV2(kb)
    T3.no_limit_safe = True
    assert T3.check_allergen("d")["verdict"] == "safe" and T3.check_allergen("zz") == {"error": "not_found"}
    assert all(v["verdict"] == "safe" for v in T3.check_allergen(recipe_ids=["a", "d"])["results"].values())
    assert T3.check_allergen("d", ["花生"]) == T1.check_allergen("d", ["花生"])
    plain = T3.search_recipes(include=["排骨"])["recipes"]
    assert all(x["verdict"] == "safe" for x in plain) and [x["id"] for x in plain] == [x["id"] for x in T2.search_recipes(include=["排骨"])["recipes"]]
    print("v2 工具测试通过 8/8")


if __name__ == "__main__":
    main()
