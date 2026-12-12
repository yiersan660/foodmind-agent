"""一致性检查测试（用真实对话里出过的错）：python -m agent.tests.test_consistency"""
from .. import kb as K
from ..consistency import check, mentioned


def R(i, name, ings):
    return {"id": i, "name": name, "ingredients": [{"name": x} for x in ings], "raw_ingredients": ings, "steps": []}


def main():
    kb = K.KB([R("a", "火腿炒鸡蛋", ["火腿", "鸡蛋", "盐"]), R("b", "番茄炒蛋", ["番茄", "鸡蛋"]),
               R("c", "蛋炒饭（少油，简单，不粘锅）", ["米饭", "鸡蛋", "葱"]), R("d", "火腿蛋炒饭", ["米饭", "鸡蛋", "火腿"]),
               R("e", "辣子鸡", ["鸡肉", "干辣椒"])])
    ok = 0
    # 用户说的食材：有 / 不要
    have, avoid = mentioned("鸡蛋 冷米饭 火腿能做什么呢？加番茄的话太费时间了", kb)
    assert set(have) == {"鸡蛋", "米饭", "火腿"} and avoid == ["番茄"], (have, avoid)
    have, avoid = mentioned("不要番茄，有鸡蛋", kb)
    assert have == ["鸡蛋"] and avoid == ["番茄"], (have, avoid)
    ok += 1
    # a：说“没有同时用到鸡蛋和火腿”，却推荐了火腿炒鸡蛋（真实对话第 2 轮）
    f = {"message": "暂时没有同时用到鸡蛋和火腿的菜谱。可以分开做：推荐这道「火腿炒鸡蛋」。", "recipes": ["a", "b"]}
    hard, _ = check(kb, f, "做鸡蛋和火腿的蛋炒饭吧，冰箱还有冰冻过的米饭", ["a", "b"])
    assert any("不要说没有" in h for h in hard), hard
    ok += 1
    # a + c：说“没有同时用到鸡蛋和米饭”却推荐了蛋炒饭；用户说的火腿没用上（真实对话第 4 轮）
    f = {"message": "暂时没有同时用到鸡蛋和米饭的菜谱。推荐这道「蛋炒饭（少油，简单，不粘锅）」。", "recipes": ["c"]}
    hard, _ = check(kb, f, "鸡蛋 冷米饭 火腿能做什么呢？加番茄的话太费时间了", ["c"])
    assert any("不要说没有" in h for h in hard) and any("火腿" in h and "没用上" in h for h in hard), hard
    ok += 1
    # b：点名了没查到过的菜
    f = {"message": "推荐「火腿蛋炒饭」，也可以试试「香煎剩米饭」。", "recipes": ["d"]}
    hard, _ = check(kb, f, "鸡蛋 米饭 火腿", ["d"])
    assert any("香煎剩米饭" in h for h in hard), hard
    ok += 1
    # d：说了不要番茄，还推荐番茄炒蛋
    f = {"message": "推荐「番茄炒蛋」。", "recipes": ["b"]}
    hard, _ = check(kb, f, "有鸡蛋，不要番茄", ["b"])
    assert any("不要 番茄" in h for h in hard), hard
    ok += 1
    # e：用量可疑只记录
    f = {"message": "推荐「番茄炒蛋」。用料：鸡蛋 3 个（约 40g）、番茄 2 个（约 300g）", "recipes": ["b"]}
    hard, soft = check(kb, f, "鸡蛋和番茄能做啥", ["b"])
    assert not hard and any("鸡蛋 3 个" in x for x in soft), (hard, soft)
    ok += 1
    # 反例：正常回答不该被退回
    for msg, recs, text in [("推荐这道「火腿蛋炒饭」，鸡蛋、火腿、冷饭全用上。", ["d"], "鸡蛋 冷米饭 火腿能做什么"),
                            ("推荐「番茄炒蛋」和「火腿炒鸡蛋」。", ["b", "a"], "冰箱里有鸡蛋和番茄，还有火腿"),
                            ("没有找到同时用到鸡肉和巧克力的菜，推荐「辣子鸡」做参考。", ["e"], "鸡肉和巧克力能做啥"),
                            ("火腿炒鸡蛋的做法：火腿切丁…", ["a"], "火腿炒鸡蛋怎么做")]:
        hard, _ = check(kb, {"message": msg, "recipes": recs}, text, recs)
        assert not hard, (msg, hard)
    ok += 1
    print(f"一致性检查测试通过 {ok}/7（含真实对话里的 3 种错误 + 4 条不该退回的反例）")


if __name__ == "__main__":
    main()
