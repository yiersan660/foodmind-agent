"""htc_parse.normalize_calc 的单元测试。用法： python test_htc.py"""
import sys
sys.argv = ["x"]
import ing_parser as P
import htc_parse as H

P.set_lexicon(set(P.SEED_FOODS) | {'小龙虾'})


def run(lines):
    items = [(g, t, ind) for g, t, ind in lines]
    out = []
    for g, t, fl in H.normalize_calc(items):
        for it in P.parse_recipe_ingredients([t]):
            out.append((it["name"], it["qty"], it["unit"], it["status"], tuple(fl)))
    return out


CASES = [
    ([("", "小龙虾 = 2 斤", 0)], [("小龙虾", 1000.0, "g", "ok")]),
    ([("", "葱 = 一根大葱", 0)], [("大葱", 1.0, "根", "ok")]),
    ([("", "盐量 = 份数 * 3g。", 0)], [("盐", 3.0, "g", "ok")]),
    ([("", "生抽 = 份数 * 3ml。", 0)], [("生抽", 3.0, "ml", "ok")]),
    ([("", "盐量 = 兔肉斤数 * 2 克", 0)], [("盐", 2.0, "g", "ok")]),
    ([("", "姜量 = 蒜量", 0)], [("姜", None, None, "ok")]),
    ([("", "姜，13g。", 0)], [("姜", 13.0, "g", "ok")]),
    ([("", "料酒，5mL。", 0)], [("料酒", 5.0, "ml", "ok")]),
    ([("", "食盐 ，5g", 0)], [("盐", 5.0, "g", "ok")]),
    ([("", "鸡蛋的用量为 1 个/人。", 0)], [("鸡蛋", 1.0, "个", "ok")]),
    ([("", "米：100ml-200ml/人", 0)], [("米", 150.0, "ml", "ok")]),
    ([("", "必须配料", 0), ("", "盐 = 2g", 2), ("", "白糖 = 2g", 2)], [("盐", 2.0, "g", "ok"), ("白糖", 2.0, "g", "ok")]),
    ([("", "五花肉的用量为", 0), ("", "0.5 斤/男人", 2), ("", "0.3 斤/女人", 4)], [("五花肉", 250.0, "g", "ok")]),
]


def main():
    bad = 0
    for lines, exp in CASES:
        got = [(n, q, u, s) for n, q, u, s, _ in run(lines)]
        ok = len(got) == len(exp) and all(
            g[0] == e[0] and g[3] == e[3] and (e[1] is None or g[1] == e[1]) and (e[2] is None or g[2] == e[2])
            for g, e in zip(got, exp))
        if not ok:
            bad += 1
            print("FAIL", lines, "->", got, "期望", exp)
    print(f"htc 测试通过 {len(CASES) - bad}/{len(CASES)}")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
