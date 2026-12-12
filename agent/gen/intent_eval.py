"""识别准确率考题：拿造数据时模拟用户的话（带标签）当考题，看程序认得对不对。
  python -m agent.gen.intent_eval --name main            七成（按对话树分）用来改规则，三成留着检验
  python -m agent.gen.intent_eval --name main --show 40  列出改规则那一份里认错的例子
只能看“改规则”那一份的错例；“检验”那一份只报数字（不许针对它改，数字才可信）。"""
import argparse, collections, hashlib
from .common import GEN, read_jsonl, load_kb
from .replay_state import replay
from .rules import truth_of, card_check


def split_of_tree(tree):
    return "check" if int(hashlib.md5(str(tree).encode()).hexdigest(), 16) % 10 >= 7 else "tune"


def evaluate(convs, kb):
    """返回 {份: {"n", "intent": Counter((真, 程序)), "bad": Counter(类型), "errors": [...]}}。"""
    out = {s: {"n": 0, "intent": collections.Counter(), "bad": collections.Counter(), "errors": []} for s in ("tune", "check")}
    for c in convs:
        sp = out[split_of_tree(c["tree"])]
        for r in replay(c, kb):
            t = c["turns"][r["k"]]
            T = truth_of(t["labels"], list(r["before"].have), t["utterance"])
            bad, _ = card_check(r["diff"], r["ref"], T, t["utterance"], r["before"], t.get("menu"))
            sp["n"] += 1
            sp["intent"][(T["intent"] or "其它", r["diff"].intent or "其它")] += 1
            for b in bad:
                sp["bad"][b.split("：")[0]] += 1
            if bad:
                sp["errors"].append((t["cls"], t["utterance"], bad))
    return out


def summary(res):
    lines = []
    for sp, r in res.items():
        m = r["intent"]
        rec = lambda x: sum(v for (a, b), v in m.items() if a == x and b == x) / max(1, sum(v for (a, b), v in m.items() if a == x))
        wrong = lambda x: sum(v for (a, b), v in m.items() if b == x and a != x) / max(1, sum(v for (a, b), v in m.items() if b == x))
        lines.append(f"{sp}（{r['n']} 轮）：改菜认出 {rec('modify'):.0%}，追问认出 {rec('question'):.0%}；"
                     f"认成改菜的里错了 {wrong('modify'):.0%}，认成追问的里错了 {wrong('question'):.0%}；"
                     f"状态卡说错 {sum(1 for e in r['errors'])} 轮（{dict(r['bad'])}）")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args(argv)
    convs = read_jsonl(GEN / a.name / "convs.jsonl")
    res = evaluate(convs, load_kb())
    print(summary(res))
    for e in res["tune"]["errors"][:a.show]:
        print(" ", e)


if __name__ == "__main__":
    main()
