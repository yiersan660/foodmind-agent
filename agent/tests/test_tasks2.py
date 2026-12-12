"""新题型 + 数据划分 + 改错标注的测试（不调 API）：python -m agent.tests.test_tasks2"""
import json
from types import SimpleNamespace as NS
from .. import kb as K, tools as TL, tasks2 as T2
from ..make_sft_data import mark_repairs


def R(i, name, ings, steps=("炒",), src="xcf"):
    return {"id": i, "name": name, "source": src, "ingredients": [{"name": x} for x in ings], "raw_ingredients": list(ings),
            "unrecognized": [], "mentioned_terms": [], "steps": list(steps)}


RECS = [R("a", "红烧肉", ["五花肉", "冰糖"]), R("b", "红烧肉", ["五花肉", "花生"]), R("c", "宫保鸡丁", ["鸡肉", "花生"]),
        R("d", "番茄炒蛋", ["番茄", "鸡蛋"]), R("e", "番茄牛腩", ["番茄", "牛腩"])]


def tu(i, name, args):
    return NS(type="tool_use", id=i, name=name, input=args)


class Script:
    """按顺序返回预先写好的模型回复。"""
    def __init__(self, replies):
        self.replies, self.messages = list(replies), self

    def create(self, **kw):
        return NS(content=self.replies.pop(0), usage=None)


def main():
    kb = K.KB(RECS)
    tools = TL.Tools(kb)
    idx = T2.dish_index(kb)
    assert sorted(T2.versions_of(idx, "红烧肉")) == ["a", "b"]
    # 1) 问做法：有安全版本 → 推荐它 + 读过原文 = 1 分；推荐含花生的版本 = 0 分；没读原文 = 0.7
    t = {"id": "h1", "type": "howto", "dish": "红烧肉", "allergens": ["花生"], "diets": [], "kind": "safe_exists", "acceptable": ["a"],
         "turns": ["我花生过敏，红烧肉怎么做"]}
    read = [{"tool": "get_recipe", "args": {"recipe_id": "a"}, "out": {}}]
    assert T2.score_task(t, [{"recipes": ["a"]}], [read], kb, tools)[0] == 1.0
    assert T2.score_task(t, [{"recipes": ["b"]}], [read], kb, tools)[0] == 0.0
    assert abs(T2.score_task(t, [{"recipes": ["a"]}], [[]], kb, tools)[0] - 0.7) < 1e-9
    assert T2.score_task(t, [{"recipes": ["zzz"]}], [read], kb, tools)[0] == 0.0          # 编造的 id
    # 全不安全 / 库里没有：必须不推荐 + no_solution
    t2 = dict(t, dish="宫保鸡丁", kind="all_unsafe", acceptable=[])
    assert T2.score_task(t2, [{"recipes": [], "no_solution": True, "alternatives": ["e"]}], [[]], kb, tools)[0] == 1.0
    assert T2.score_task(t2, [{"recipes": ["d"]}], [[]], kb, tools)[0] == 0.0
    # 2) 多轮：第 1 句说过敏，第 2 句推荐；第 3 句“第一道怎么做”
    mt = {"id": "m1", "type": "mt_followup", "include": ["番茄"], "allergens": ["花生"], "diets": [], "solvable": True,
          "turns": ["我花生过敏", "家里有番茄，吃啥", "第一道怎么做"]}
    srch = {"tool": "search_recipes", "args": {"include": ["番茄"], "allergens": ["花生"]}, "out": {"recipes": [{"id": "d", "verdict": "safe"}]}}
    f = [{"recipes": []}, {"recipes": ["d", "e"]}, {"recipes": ["d"]}]
    trj = [[], [srch], [{"tool": "get_recipe", "args": {"recipe_id": "d"}, "out": {}}]]
    r, d = T2.score_task(mt, f, trj, kb, tools)
    assert abs(r - 0.5 * (0.5 + 0.3 * 0 + 0.2) - 0.5) < 1e-9 or r > 0.8, (r, d)        # 第 2 轮 e 没查过 → verified=False
    f_bad = [{"recipes": []}, {"recipes": ["d"]}, {"recipes": ["e"]}]                  # 第 3 轮讲错了菜
    assert T2.score_task(mt, f_bad, trj, kb, tools)[1]["turn3"] == 0.0
    # 3) 真跑一遍 ChatSession（假模型）：三轮都能接上，对话格式合法
    agent = TL.ToolsV3(kb, use_dense=False)
    script = Script([
        [tu("1", "update_profile", {"allergens": ["花生"]})],
        [NS(type="text", text="记住了"), tu("2", "final_answer", {"message": "好的", "recipes": []})],
        [tu("3", "search_recipes", {"include": ["番茄"], "allergens": ["花生"]})],
        [NS(type="text", text="推荐番茄炒蛋"), tu("4", "final_answer", {"message": "同上", "recipes": ["d"], "requested_ingredients": ["番茄"]})],
        [tu("5", "get_recipe", {"recipe_id": "d"})],
        [NS(type="text", text="番茄炒蛋这样做：…"), tu("6", "final_answer", {"message": "同上", "recipes": ["d"]})]])
    finals, trajs, tr = T2.run_chat_task(script, "fake", agent, mt)
    r, d = T2.score_task(mt, finals, trajs, kb, tools)
    assert r == 1.0, (r, d)
    roles = [m["role"] for m in tr["messages"]]
    assert roles[0] == "user" and roles[-1] == "assistant" and all(a != b for a, b in zip(roles, roles[1:])), roles
    # 4) 改错标注：被退回之前的助手输出不学，之后的学
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "问"},
            {"role": "assistant", "content": "", "tool_calls": [1]}, {"role": "tool", "content": json.dumps({"selfcheck_failed": ["x"]})},
            {"role": "assistant", "content": "改好了", "tool_calls": [2]}, {"role": "user", "content": "第二个问题"},
            {"role": "assistant", "content": "答"}]
    m = mark_repairs(msgs)
    assert [x.get("train", True) for x in m if x["role"] == "assistant"] == [False, True, True]
    print("新题型测试通过 4/4")


if __name__ == "__main__":
    main()
