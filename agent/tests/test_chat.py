"""多轮对话测试（假模型，不调 API）：python -m agent.tests.test_chat"""
from types import SimpleNamespace as NS
from .. import kb as K, tools as TL
from ..chat import ChatSession


def tu(i, name, args):
    return NS(type="tool_use", id=i, name=name, input=args)


def valid(msgs):
    """API 规则：user/assistant 严格交替；assistant 的每个 tool_use，下一条 user 里必须有对应 tool_result。"""
    for a, b in zip(msgs, msgs[1:]):
        assert a["role"] != b["role"], [m["role"] for m in msgs]
    for i, m in enumerate(msgs):
        if m["role"] == "assistant":
            ids = {getattr(x, "id", None) for x in m["content"] if getattr(x, "type", "") == "tool_use"}
            if ids:
                nxt = msgs[i + 1]["content"] if i + 1 < len(msgs) else []
                got = {x.get("tool_use_id") for x in nxt if isinstance(x, dict)}
                assert ids <= got or i + 1 == len(msgs), (ids, got)


def main():
    recs = [{"id": "a", "name": "红烧排骨", "ingredients": [{"name": "排骨"}, {"name": "冰糖"}], "raw_ingredients": ["排骨 500g", "冰糖 20g"],
             "unrecognized": [], "mentioned_terms": [], "steps": ["排骨焯水", "炒糖色后加排骨炖 40 分钟"]},
            {"id": "b", "name": "花生排骨汤", "ingredients": [{"name": "排骨"}, {"name": "花生"}], "raw_ingredients": ["排骨", "花生"],
             "unrecognized": [], "mentioned_terms": [], "steps": ["炖"]}]
    kb = K.KB(recs)
    T = TL.ToolsV3(kb, use_dense=False)
    script = [
        [tu("1", "update_profile", {"allergens": ["花生"]}), tu("2", "search_by_name", {"query": "红烧排骨怎么做", "allergens": ["花生"]})],
        [tu("3", "get_recipe", {"recipe_id": "a"})],
        [tu("4", "final_answer", {"recipes": ["a"], "message": "红烧排骨：1. 排骨焯水 2. 炒糖色后加排骨炖 40 分钟"})],
        [tu("5", "scale_recipe", {"recipe_id": "a", "factor": 2})],
        [tu("6", "final_answer", {"recipes": ["a"], "message": "4 人份：排骨 1000g，冰糖 40g"})],
        [NS(type="text", text="不客气！祝你做饭顺利，有问题随时来问。")],
        [tu("7", "final_answer", {"recipes": [], "message": "同上"})],
    ]

    class C:
        def __init__(s): s.messages = s; s.n = 0; s.seen = []
        def create(s, **kw):
            s.seen.append(list(kw["messages"])); valid(kw["messages"])
            out = script[s.n]; s.n += 1
            return NS(content=out, usage=NS(input_tokens=1, output_tokens=1))

    c = C()
    ses = ChatSession(c, T)
    m1, t1, _ = ses.ask("我对花生过敏，红烧排骨怎么做？")
    assert "焯水" in m1 and ses.profile["allergens"] == ["花生"]
    assert t1[1]["tool"] == "search_by_name" and t1[1]["out"]["level"] == "找到了"
    assert all(r["verdict"] == "safe" for r in t1[1]["out"]["results"] if r["id"] == "a")
    m2, t2, _ = ses.ask("改成 4 人份")                                         # 第二轮：历史接得上
    assert "1000" in m2 and t2[0]["tool"] == "scale_recipe"
    assert ses.msgs[2]["content"][0]["type"] == "tool_result"                  # 交卷结果和下一句放在同一条 user 消息
    m3, t3, _ = ses.ask("谢谢")                                                # 只写文字没交卷：提醒一次，交“同上”就用刚才那段文字
    assert m3.startswith("不客气") and t3[0]["tool"] == "_nudge_text" and ses.profile["allergens"] == ["花生"]   # 画像跨轮保留
    valid(ses.msgs)
    # 第三版工具：无关问题
    assert T.search_by_name("自行车链条掉了怎么修")["level"] == "无关"
    # 厨师补充：建议的食材碰到过敏原 → 自检退回；改掉后通过
    script2 = [[tu("7", "final_answer", {"recipes": ["a"], "added_ingredients": ["花生碎"], "message": "补充：出锅撒花生碎"})],
               [tu("8", "final_answer", {"recipes": ["a"], "added_ingredients": ["葱花"], "message": "补充：出锅撒葱花"})]]
    script.extend(script2)
    m4, t4, f4 = ses.ask("怎么做更香？")
    assert t4[0]["tool"] == "自检退回" and "花生碎" in t4[0]["out"]["issues"][0] and f4["added_ingredients"] == ["葱花"]
    from ..loop import added_issues
    assert added_issues(["五花肉"], {"diets": ["不吃猪肉"]}) and not added_issues(["鸡腿肉"], {"diets": ["不吃猪肉"]})
    valid(ses.msgs)
    # 自检退回后模型只回“同上”：用它上一次写出的完整文字
    long = "推荐这道「红烧排骨」，酱香浓郁很下饭。1. 焯水 2. 炒糖色后炖 40 分钟"
    script.extend([[NS(type="text", text=long), tu("9", "final_answer", {"recipes": ["zzz"], "message": "同上"})],
                   [tu("10", "final_answer", {"recipes": ["a"], "message": "同上"})]])
    m5, t5, _ = ses.ask("红烧排骨")
    assert t5[0]["tool"] == "自检退回" and m5 == long, m5
    valid(ses.msgs)
    # 流式：从半截 JSON 里取 message
    from ..chat import partial_message
    assert partial_message('{"recipes":["a"],"message":"第一步\\n焯水，\\"大火\\"') == '第一步\n焯水，"大火"'
    assert partial_message('{"recipes":["a"],"mess') == "" and partial_message('{"message":"好\\u4e') == "好"
    # 精选优先：HowToCook 同名版本放第一；含过敏原的精选版不提上来
    from .. import curated as CU
    recs2 = recs + [{"id": "htc_红烧排骨", "name": "红烧排骨", "source": "howtocook", "ingredients": [{"name": "排骨", "qty": 500}],
                     "raw_ingredients": ["排骨 500g"], "unrecognized": [], "mentioned_terms": [], "steps": ["焯水"] * 6},
                    {"id": "htc_花生排骨汤", "name": "花生排骨汤", "source": "howtocook", "ingredients": [{"name": "花生"}],
                     "raw_ingredients": ["花生"], "unrecognized": [], "mentioned_terms": [], "steps": ["炖"]}]
    T2 = TL.ToolsV3(K.KB(recs2), use_dense=False)
    CU._MAP = {}
    out = CU.prefer_curated(T2, T2.search_by_name("红烧排骨怎么做"), {"query": "红烧排骨怎么做"})
    assert out["results"][0]["id"] == "htc_红烧排骨" and out["results"][0]["curated"]
    CU._MAP = {"花生排骨汤": "htc_花生排骨汤"}
    a = {"query": "花生排骨汤", "allergens": ["花生"]}
    raw = T2.search_by_name(**a)
    out = CU.prefer_curated(T2, raw, a)
    assert [x["id"] for x in out["results"]] == [x["id"] for x in raw["results"]] and "精选版" not in out["note"]   # 不安全：不提上来
    CU._MAP = None
    print("多轮对话测试通过 13/13")


if __name__ == "__main__":
    main()
