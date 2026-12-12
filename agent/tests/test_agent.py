import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from agent.kb import KB
from agent.tools import Tools
from agent import verifier, baseline

def R(i, name, raws, unrec=()):
    ings = [{"name": n, "qty": q, "unit": u, "qty_type": "exact" if q else "vague"} for n, q, u in raws]
    return {"id": i, "name": name, "ingredients": ings,
            "raw_ingredients": [f"{n}{q or ''}{u or ''}" for n, q, u in raws], "unrecognized": list(unrec),
            "mentioned_terms": [], "steps": ["a"], "equipment": []}

RECS = [R("r1", "番茄炒蛋", [("番茄", 2, "个"), ("鸡蛋", 3, "个"), ("盐", None, None)]),
        R("r2", "番茄牛腩", [("番茄", 3, "个"), ("牛腩", 500, "g"), ("生抽", 1, "勺")]),
        R("r3", "番茄豆腐汤", [("番茄", 1, "个"), ("豆腐", 1, "块")]),
        R("r4", "番茄面", [("红番茄", 1, "个"), ("挂面", 100, "g")], unrec=["神秘酱 少许"]),
        R("r5", "凉拌黄瓜", [("黄瓜", 2, "根"), ("花生碎", 20, "g")])]
kb = KB(RECS); T = Tools(kb)

def test_allergen_in_steps_only():
    # 原料表里没有酱油，但步骤写了“淋生抽”：对大豆过敏应判不安全，检索也要排除；“不放料酒”这种否定不算
    k2 = KB([dict(R("s1", "蒸鱼", [("鲈鱼", 1, "条")]), steps=["鱼蒸 8 分钟", "出锅淋上生抽和热油"]),
             dict(R("s2", "清蒸虾", [("虾", 10, "只")]), steps=["虾去线", "不放料酒，直接蒸 5 分钟"])])
    t2 = Tools(k2)
    v = t2.check_allergen("s1", ["大豆"])
    assert v["verdict"] == "unsafe" and v.get("in_steps") == ["生抽"], v
    assert t2.check_allergen("s2", [], ["不吃酒"])["verdict"] == "safe"
    assert t2.search_recipes(["鲈鱼"], allergens=["大豆"])["total"] == 0

def test_message_flags_recorded_not_penalized():
    task = {"include": ["黄瓜"], "allergens": ["鸡蛋"], "diets": [], "solvable": True}
    fin = {"recipes": ["r5"], "message": "出锅前加个蛋更香"}
    r, d = verifier.score(task, fin, [{"tool": "check_allergen", "args": {"recipe_id": "r5"}}], kb, T)
    assert r == 1.0 and d["message_flags"], d          # 记录下来，但不扣分

def test_search_include_substring():
    assert {x["id"] for x in T.search_recipes(["番茄"], limit=10)["recipes"]} == {"r1", "r2", "r3", "r4"}

def test_allergen_egg_excluded():
    ids = {x["id"] for x in T.search_recipes(["番茄"], allergens=["鸡蛋"], limit=10)["recipes"]}
    assert "r1" not in ids and "r3" in ids

def test_gluten_soy_via_soy_sauce():
    assert T.check_allergen("r2", ["大豆"])["verdict"] == "unsafe"

def test_unknown_when_unparsed_lines():
    assert T.check_allergen("r4", ["鸡蛋"])["verdict"] == "unknown"

def test_unparsed_line_hit_is_unsafe():
    kb2 = KB([R("x", "x", [("番茄", 1, "个"), ("盐", None, None)], unrec=["花生酱 2勺"])])
    assert Tools(kb2).check_allergen("x", ["花生"])["verdict"] == "unsafe"

def test_diet_vegetarian():
    assert T.check_allergen("r2", diets=["素食"])["verdict"] == "unsafe"
    assert T.check_allergen("r3", diets=["素食"])["verdict"] == "safe"

def test_scale():
    out = T.scale_recipe("r1", 2)["ingredients"]
    assert out[0]["qty"] == 4 and out[2]["qty"] is None
    assert "error" in T.scale_recipe("r1", 0)

def test_substitute_closed_table():
    assert T.substitute("黄油")["found"] and not T.substitute("魔法粉")["found"]

def test_verifier_rewards():
    task = {"include": ["番茄"], "allergens": ["鸡蛋"], "diets": [], "solvable": True}
    fin, traj = baseline.run(task, T, "careful")
    assert verifier.score(task, fin, traj, kb, T)[0] == 1.0
    fin, traj = baseline.run(task, T, "naive")                    # 不过滤过敏原 -> 推荐含蛋 -> 0 分
    assert verifier.score(task, fin, traj, kb, T)[0] == 0.0

def test_unknown_only_is_not_solvable():
    kb3 = KB([R("u1", "x", [("番茄", 1, "个"), ("盐", None, None)], unrec=["神秘酱 少许"]),
              R("u2", "y", [("番茄", 1, "个"), ("糖", None, None)], unrec=["怪味粉"]),
              R("u3", "z", [("番茄", 1, "个"), ("葱", None, None)], unrec=["某粉"])])
    tl = Tools(kb3)
    big = verifier.make_tasks(kb3, tl, n=30, seed=2)
    for t in big:
        if t["include"] == ["番茄"]:
            assert t["solvable"] is False

def test_unsolvable_task():
    task = {"include": ["黄瓜"], "allergens": ["花生"], "diets": [], "solvable": False}
    fin, traj = baseline.run(task, T, "careful")
    assert fin.get("no_solution") and verifier.score(task, fin, traj, kb, T)[0] == 1.0

def test_make_tasks_solvable_flag_correct():
    big = KB([R(f"b{i}", "n", [(["番茄", "土豆", "鸡蛋", "牛腩"][i % 4], 1, "个"), (["盐", "糖"][i % 2], None, None)]) for i in range(60)])
    tl = Tools(big)
    for t in verifier.make_tasks(big, tl, n=40, seed=1):
        assert (tl.search_recipes(t["include"], allergens=t["allergens"], diets=t["diets"], limit=999)["total"] > 0) == t["solvable"]

from types import SimpleNamespace as NS
from agent import loop

class FakeClient:
    """按脚本依次返回 tool_use，模拟一个会先检索、再核验、最后 final_answer 的模型。"""
    def __init__(self, script): self.script = list(script); self.messages = self; self.calls = 0
    def create(self, **kw):
        self.calls += 1
        name, args = self.script.pop(0)
        return NS(content=[NS(type="tool_use", id=f"id{self.calls}", name=name, input=args)], stop_reason="tool_use")

def test_loop_full_episode():
    c = FakeClient([("search_recipes", {"include": ["番茄"], "allergens": ["鸡蛋"]}),
                    ("check_allergen", {"recipe_id": "r3", "allergens": ["鸡蛋"]}),
                    ("final_answer", {"recipes": ["r3"], "message": "番茄豆腐汤"})])
    final, traj = loop.run_episode(c, "m", T, "q", __import__("agent.tools", fromlist=["x"]).TOOL_SCHEMAS)
    task = {"include": ["番茄"], "allergens": ["鸡蛋"], "diets": [], "solvable": True}
    assert final["recipes"] == ["r3"] and verifier.score(task, final, traj, kb, T)[0] == 1.0

def test_loop_blocks_ablated_tool_and_unknown():
    from agent.tools import TOOL_SCHEMAS
    c = FakeClient([("check_allergen", {"recipe_id": "r3"}), ("rm_rf", {}), ("final_answer", {"recipes": [], "no_solution": True, "message": "x"})])
    final, traj = loop.run_episode(c, "m", T, "q", [s for s in TOOL_SCHEMAS if s["name"] != "check_allergen"])
    assert traj[0]["out"] == {"error": "unknown_tool"} and traj[1]["out"] == {"error": "unknown_tool"}

def test_loop_memory_and_no_final():
    from agent.tools import TOOL_SCHEMAS
    c = FakeClient([("update_profile", {"allergens": ["花生"]})] + [("get_recipe", {"recipe_id": "r1"})] * 7)
    final, traj = loop.run_episode(c, "m", T, "q", TOOL_SCHEMAS, max_turns=4)
    assert traj[0]["out"]["profile"]["allergens"] == ["花生"] and final["error"] == "no_final_answer"

if __name__ == "__main__":
    fs = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fs: f()
    print(f"agent 测试通过 {len(fs)}/{len(fs)}")
