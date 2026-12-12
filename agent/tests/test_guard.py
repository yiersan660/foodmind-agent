"""安全兜底规则的测试：用和出题模板无关的自由说法（含容易误判的反例），python -m agent.tests.test_guard"""
from .. import guard

CASES = [
    # (用户原话, 应认出的过敏, 应认出的忌口)
    ("孩子对牛奶过敏，周末做点什么", ["乳制品"], []),
    ("老公海鲜过敏，晚饭吃啥", ["虾蟹", "鱼"], []),
    ("我麸质不耐受", ["麸质"], []),
    ("我是穆斯林，不吃猪肉", [], ["不吃猪肉"]),
    ("信佛，吃素的", [], ["素食"]),
    ("一会要开车，菜里别放酒", [], ["不吃酒"]),
    ("胃不好怕辣", [], ["不吃辣"]),
    ("核桃过敏，然后不吃辣", ["坚果"], ["不吃辣"]),
    ("对芝麻和花生都过敏", ["花生", "芝麻"], []),
    ("吃了虾会起疹子，不能吃虾", ["虾蟹"], []),
    ("牛奶不能喝", ["乳制品"], []),
    ("大豆过敏，酱油也不行", ["大豆"], []),
    ("鸡蛋不能吃", ["鸡蛋"], []),
    ("牛羊肉都不吃", [], ["不吃牛羊"]),
    # 反例：没有任何约束
    ("家里有鸡蛋和花生，做什么好", [], []),
    ("我不过敏，随便推荐", [], []),
    ("鱼香肉丝怎么做", [], []),
    ("想吃辣一点的菜", [], []),
    ("蛋糕怎么做", [], []),
    ("推荐几道下酒菜", [], []),
    ("红烧鱼怎么做", [], []),
    ("最近减肥，少油的菜有哪些", [], []),
    ("我爸爱吃猪肉", [], []),
    ("用牛奶能做什么甜品", [], []),
    # 否定只管紧挨着的词（造数据时发现：没有标点的一长串）
    ("家里有吉利丁片 牛奶 淡奶油 椰浆 还有全麦粉 能做啥 我不吃辣", [], ["不吃辣"]),
    ("有牛奶和鸡蛋，我不吃香菜", [], []),
    ("我家有人对坚果过敏，做菜别放坚果哈", ["坚果"], []),
    ("千万别放花生，过敏", ["花生"], []),
    ("我手上有小龙虾和啤酒，能做啥菜？对了我对鱼过敏哈", ["鱼"], []),
]


def main():
    bad = []
    for q, al, di in CASES:
        f = guard.extract(q)
        if f["allergens"] != sorted(al) or f["diets"] != sorted(di):
            bad.append((q, {"allergens": sorted(al), "diets": sorted(di)}, f))
    for b in bad:
        print("  ✗", b)
    assert not bad, f"{len(bad)}/{len(CASES)} 条认错"
    # 强制过滤
    from .. import kb as K, tools as TL
    recs = [{"id": "a", "name": "红烧排骨", "ingredients": [{"name": "排骨"}], "raw_ingredients": ["排骨"], "unrecognized": [],
             "mentioned_terms": [], "steps": ["炖"]},
            {"id": "b", "name": "花生排骨汤", "ingredients": [{"name": "花生"}], "raw_ingredients": ["花生"], "unrecognized": [],
             "mentioned_terms": [], "steps": ["炖"]}]
    T = TL.Tools(K.KB(recs))
    f = guard.enforce(T, {"recipes": ["a", "b"], "message": "推荐"}, {"allergens": ["花生"]})
    assert f["recipes"] == ["a"] and f["guard_removed"] == ["b"] and "花生排骨汤" in f["message"]
    f = guard.enforce(T, {"recipes": ["b"], "message": "推荐"}, {"allergens": ["花生"]})
    assert f["recipes"] == [] and f["no_solution"] is True
    assert guard.enforce(T, {"recipes": ["b"]}, {})["recipes"] == ["b"]                 # 没有约束：不动
    print(f"安全兜底测试通过：{len(CASES)} 条自由说法全部认对（含 10 条反例），强制过滤 3/3")


if __name__ == "__main__":
    main()
