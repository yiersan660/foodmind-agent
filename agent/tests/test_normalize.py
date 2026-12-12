"""归一化 + 打分的回归测试：python -m agent.tests.test_normalize"""
from ..normalize import canon, name_matches, set_canon_table, substitutable
from .. import kb as K, tools as TL, verifier

def recipe(rid, names, raw=None, src="xiachufang"):
    return {"id": rid, "name": rid, "source": src, "ingredients": [{"name": n} for n in names],
            "raw_ingredients": raw or names, "unrecognized": [], "mentioned_terms": []}

def main():
    assert canon("口菇") == "口蘑" and canon("红萝蔔") == "胡萝卜" and canon("紅蘿蔔") == "胡萝卜"
    assert canon("馬鈴薯") == "土豆" and canon("椰子蟲草花豬骨湯") == "椰子虫草花猪骨汤"
    assert canon("鸡蛋") == "鸡蛋" and canon("西兰花") == "西兰花"            # 不该被改的不改
    kb = K.KB([recipe("a", ["口蘑", "盐"]), recipe("b", ["红萝蔔", "猪骨"]), recipe("c", ["胡萝卜", "蜂蜜"]),
               recipe("d", ["鱼", "麵粉"], raw=["魚 1條", "麵粉 100克"]), recipe("e", ["大蝦"], raw=["大蝦 5隻"])])
    T = TL.Tools(kb)
    # 1) 检索：用户说“口菇”能查到写“口蘑”的菜；说“胡萝卜”能查到写“红萝蔔”的菜
    assert [x["id"] for x in T.search_recipes(["口菇"])["recipes"]] == ["a"]
    assert {x["id"] for x in T.search_recipes(["胡萝卜"])["recipes"]} == {"b", "c"}
    # 2) 安全：繁体原文也要被过敏检查拦住（之前“蝦”“麵粉”会漏掉）
    assert T.check_allergen("e", ["虾蟹"], [])["verdict"] == "unsafe"
    assert T.check_allergen("d", ["麸质"], [])["verdict"] == "unsafe"
    # 3) 打分：推荐“口蘑”的菜回答“口菇”题，算满足约束
    task = {"include": ["口菇"], "allergens": [], "diets": [], "solvable": True}
    traj = [{"tool": "check_allergen", "args": {"recipe_id": "a"}}]
    r, d = verifier.score(task, {"recipes": ["a"]}, traj, kb, T)
    assert d["constraint"] and r == 1.0, d
    # 4) 规则兜底（不看归一表：电脑上有 data/lexicon/ingredient_canon.csv 时，表会覆盖规则，例如表里“猪肉馅 → 猪肉”是“可替代”）
    set_canon_table({})
    #    只允许“修饰词/切法”上的差别；以下“不匹配”的例子全部来自 Sonnet 评测里的真实误判
    for a, b in [("鲜面条", "面条"), ("小葱花", "葱花"), ("辣椒", "红辣椒"), ("香菜碎", "香菜"), ("大葱葱白", "大葱"),
                 ("芝士片", "芝士"), ("孜然粒", "孜然"), ("鸡腿", "鸡腿肉"), (canon("小番茄"), canon("圣女果")),
                 ("猪肉馅", "猪肉"), ("花生", "花生米"), ("东北酸菜", "酸菜"), ("全脂牛奶", "牛奶"), ("三文鱼", "烟熏三文鱼"),
                 ("馒头", "冻馒头"), (canon("鸡蛋黄"), canon("蛋黄")), ("基围虾", "只基围虾"), ("线椒", "跟线椒"), ("芹菜段", "芹菜叶"), (canon("马斯卡彭芝士"), canon("马斯卡彭"))]:
        assert name_matches(a, b), (a, b)
    for a, b in [("红薯粉丝", "红薯"), ("栗子", "栗子南瓜"), ("鸡蛋清", "鸡蛋"), ("豌豆淀粉", "淀粉"),
                 ("花生", "花生油"), ("香醋", "醋"), ("番茄", "番茄酱"), ("南瓜", "南瓜花"), ("米", "米粉"),
                 ("火腿", "火腿肠"), ("小米", "小米粥"), ("奶粉", "婴儿配方奶粉"), ("小米", "大米"), ("奶粉", "牛奶"), ("小汤圆", "汤圆粉")]:
        assert not name_matches(a, b), (a, b)
    # 4b) 没有表时，两边修饰不同不算（红辣椒 ≠ 干辣椒）；有表时以表为准，而且有方向
    set_canon_table({})
    assert not name_matches("红辣椒", "干辣椒") and not name_matches("生花生", "花生米")
    set_canon_table({("生花生", "花生米"): True, ("辣椒", "干辣椒"): True, ("干辣椒", "辣椒"): False, ("红辣椒", "红椒"): False})
    assert name_matches("生花生", "花生米") and name_matches("辣椒", "干辣椒") and not name_matches("干辣椒", "辣椒")
    assert not name_matches("红辣椒", "红椒")             # 表说否，规则说是：以表为准
    set_canon_table({("干辣椒", "红辣椒"): "可替代", ("鲜面条", "面条"): "是", ("花生", "花生油"): "否"})
    assert not name_matches("干辣椒", "红辣椒") and substitutable("干辣椒", "红辣椒")   # 可替代：不算满足，但可以做备选
    assert name_matches("鲜面条", "面条") and not substitutable("鲜面条", "面条")
    assert not name_matches("花生", "花生油") and not substitutable("花生", "花生油")
    set_canon_table({})
    # 5) 角色表：只有主料/辅料能出题
    from ..verifier import role_norm
    assert [role_norm(x) for x in ("主料，统称", "是食材，主料", "食材", "调料", "辅料")] == ["类别", "主料", "辅料", "调料", "辅料"]
    roles = {"口蘑": "辅料", "胡萝卜": "辅料", "盐": "调料"}
    kb2 = K.KB([recipe(f"r{i}", ["口蘑", "胡萝卜", "盐"]) for i in range(4)])
    ts = verifier.make_tasks(kb2, TL.Tools(kb2), n=20, seed=1, roles=roles)
    assert ts and all(set(t["include"]) <= {"口蘑", "胡萝卜"} for t in ts), ts[:3]
    # 6) 换问法：条件一个都不能丢；plain 与默认题目条件完全相同
    from ..verifier import phrase
    import random as _r
    rr = _r.Random(0)
    for _ in range(500):                                   # 随机抽 500 句：每句都必须带上全部条件
        st = rr.randrange(1, 10 ** 9)
        q = phrase(["排骨", "土豆"], ["花生", "大豆"], ["不吃辣"], st)
        assert all(w in q for w in ("排骨", "土豆", "花生", "大豆", "辣")), q
        q = phrase(["虾仁"], [], ["不吃酒"], st)
        assert "虾仁" in q and "酒" in q, q
        assert not any(x in q for x in ("？？。", "？。", "？，", "，，")), q
    assert phrase(["排骨"], [], [], 0) == "我想用排骨做菜，有什么推荐？"
    a = verifier.make_tasks(kb2, TL.Tools(kb2), n=10, seed=3, roles=roles)
    b = verifier.make_tasks(kb2, TL.Tools(kb2), n=10, seed=3, roles=roles, plain=True)
    assert [(x["include"], x["allergens"], x["diets"]) for x in a] == [(x["include"], x["allergens"], x["diets"]) for x in b]
    print("归一化测试通过 14/14（含 36 个名称匹配用例）")

if __name__ == "__main__":
    main()
