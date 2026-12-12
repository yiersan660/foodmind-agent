"""对话指代测试：一张说法表（正例 + 反例），python -m agent.tests.test_context"""
from ..context import resolve, order_by_text

ITEMS = [("a", "火腿炒鸡蛋"), ("b", "番茄炒蛋"), ("c", "火腿蛋炒饭"), ("d", "丝瓜火腿蛋汤"), ("e", "扬州炒饭")]
L = [ITEMS]

# (说法, 期望)：期望是 [第几道…]、"none"（和前面的推荐无关，不附任何东西）、"list"（只附列表不下判断）、"ask"（反问）、("ex", n)
CASES = [
    # ---- 编号
    ("1", [1]), ("2", [2]), ("3。", [3]), ("1，我冰箱里还有冻过的米饭", [1]), ("2吧", [2]), ("第二道", [2]),
    ("第2个怎么做", [2]), ("那第三个怎么做", [3]), ("第二道改成 4 人份", [2]), ("要第五种", [5]), ("一，不要太油", [1]),
    ("最后一道要多久", [5]), ("最后那个怎么做", [5]), ("倒数第二个呢", [4]), ("3号", [3]),
    # ---- 多选 / 全部 / 排除
    ("1和3", [1, 3]), ("第一道和第三道", [1, 3]), ("1、2", [1, 2]), ("前两个", [1, 2]), ("前三道都想做", [1, 2, 3]),
    ("都要", [1, 2, 3, 4, 5]), ("除了第二个", ("ex", 2)), ("不要第一个", ("ex", 1)), ("第4道不要", ("ex", 4)),
    # ---- 菜名片段
    ("那个炒饭", "list"), ("扬州那个", [5]), ("那个汤要多久", [4]), ("番茄那道怎么做", [2]), ("丝瓜那个呢", [4]),
    # ---- 已经说了菜名 / 抱怨纠正：只给列表
    ("你明明第一道菜就是火腿炒鸡蛋", "list"), ("不对，我说的是第一道", "list"), ("第一道菜就是火腿炒鸡蛋啊", "list"),
    ("你咋又答非所问", "list"), ("我要的是火腿蛋炒饭的做法", "list"),
    # ---- 超出范围 / 歧义代词
    ("7", "ask"), ("第九道", "ask"), ("这个怎么做", "list"),
    # ---- 反例：不是在指前面的菜
    ("2个鸡蛋够吗", "none"), ("两人份怎么调", "none"), ("一个人吃", "none"), ("第一次做红烧肉", "none"),
    ("3分钟够吗", "none"), ("1斤排骨怎么做", "none"), ("第二步怎么弄", "none"), ("火腿炒鸡蛋怎么做", "none"),
    ("有没有不辣的", "none"), ("换个清淡点的", "none"), ("200g 面粉够吗", "none"), ("一勺盐多不多", "none"),
    ("两个人吃够吗", "none"), ("一碗米饭能做啥", "none"), ("冰箱里有鸡蛋和番茄", "none"), ("谢谢", "none"),
    ("还有别的吗", "none"), ("能不能少放点油", "none"), ("第一遍焯水要多久", "none"),
]


def check(text, want, lists=L, last=None):
    r = resolve(text, lists, last)
    if want == "none":
        return not r.note and not r.ask, r
    if want == "ask":
        return bool(r.ask), r
    if want == "list":
        return bool(r.note) and not r.picks and not r.ask and "指的应该是" not in r.note, r
    if isinstance(want, tuple):
        return f"不要第{want[1]}道" in r.note, r
    return r.picks == want and not r.ask, r


def main():
    bad = []
    for text, want in CASES:
        ok, r = check(text, want)
        if not ok:
            bad.append((text, want, r))
    # 没有推荐过 → 说编号要反问；上一轮只讲了一道菜 → “这道”“它”指它
    assert resolve("1", []).ask and resolve("第二道", [[("x", "红烧肉")]]).ask
    r = resolve("这道要放糖吗", [[("x", "红烧肉")]])
    assert "红烧肉" in r.note and not r.ask, r
    assert not resolve("它能放冰箱吗", []).note
    # 推荐列表按菜名在回答里出现的先后排序，同名只留一个
    msg = "可以做：\n- 番茄炒蛋：…\n- 火腿炒鸡蛋：…\n- 火腿炒鸡蛋（另一版本）：…"
    got = order_by_text(["a", "b", "a2"], {"a": "火腿炒鸡蛋", "b": "番茄炒蛋", "a2": "火腿炒鸡蛋（另一版本）"}, msg)
    assert [n for _, n in got] == ["番茄炒蛋", "火腿炒鸡蛋"], got
    for text, want, r in bad:
        print(f"  ✗ {text!r} 期望 {want}，得到 picks={r.picks} kind={r.kind} ask={r.ask!r} note={r.note[:60]!r}")
    assert not bad, f"{len(bad)} 条没认对"
    print(f"对话指代测试通过：{len(CASES)} 条说法全部认对（含 {sum(1 for _, w in CASES if w == 'none')} 条反例）+ 4 项特殊情况")


if __name__ == "__main__":
    main()
