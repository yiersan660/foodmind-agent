"""救数据：用现在的程序，把一批已经生成的对话重新生成状态卡、重新做规则检查（不调模型、不花钱）。
  python -m agent.gen.rescue --src main --dst main_v2
做的事：
  1. 逐段重放（replay_state.py）：用新的识别规则生成每一轮的状态卡，替换进对话记录里（训练时模型看到的卡 = 网页上程序会给的卡）
  2. 用新卡、新规则重新检查每一轮（rules.score_turn）
  3. 状态卡变了的轮次，再核对“老师当时的做法和新卡的提示冲不冲突”（新卡说在改这道菜、它却换了菜；新卡要求按全部食材重新搜、它没搜…）
     冲突 → 这一轮不学（card_conflict），免得教会模型“卡上的提示可以不管”
结果存到 data/gen/<dst>/（convs.jsonl + 账本复制过去），再按平常的流程评审、出报告、拼数据。"""
import argparse, copy, json, shutil
from pathlib import Path
from .common import GEN, read_jsonl, load_tools
from .replay_state import replay
from .rules import score_turn
from ..consistency import check, _same_dish
from ..chat import _seen_ids
from .. import guard as G

CONFLICT_CODES = {"search_all", "read_recipe", "unanswered", "coverage", "avoid", "equipment"}
CANT = ("没法", "不能", "改不了", "不适合", "做不成", "改不成", "不太适合", "不建议")


def _replace_sent(messages, k_start, old, new):
    """把第 k 轮用户消息里“原话 + 状态卡”那段文字换成新的。找到返回 True。"""
    if old == new:
        return True
    for i in range(k_start, min(k_start + 1, len(messages))):
        m = messages[i]
        if m["role"] != "user" or not isinstance(m["content"], list):
            continue
        for b in m["content"]:
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text") == old:
                b["text"] = new
                return True
    return False


def conflicts(tools, r, t):
    """老师当时的做法和新状态卡的提示冲突的地方（只看卡变了的轮次）。"""
    kb = tools.kb
    final = dict(t["final"], message=t["answer"])
    ctx = {"state": r["state"], "diff": r["diff"], "ref": r["ref"], "expects": r["expects"], "traj": t["traj"]}
    try:
        hard, _ = check(kb, final, t["utterance"], _seen_ids(t["traj"]), ctx=ctx)
    except Exception as e:                                             # noqa
        return [f"检查出错：{e}"]
    out = [str(h) for h in hard if h.code in CONFLICT_CODES]
    focus = r["before"].focus_of(r["ref"]) if r["diff"].intent else None
    recs = [x for x in final.get("recipes") or [] if x in kb.recs]
    if focus and recs and recs[0] != focus[0] and not _same_dish(kb.recs[recs[0]]["name"], focus[1]) \
            and not any(w in t["answer"] for w in CANT):
        out.append(f"新卡说用户在{'改' if r['diff'].intent == 'modify' else '问'}「{focus[1]}」，回答却换成了「{kb.recs[recs[0]]['name']}」")
    return out


def rescue_conv(tools, conv):
    """返回新的对话（深拷贝）和统计。"""
    new = copy.deepcopy(conv)
    stat = {"turns": 0, "changed": 0, "ok_before": 0, "ok_after": 0, "card_bad_before": 0, "card_bad_after": 0, "conflict": 0, "replace_fail": 0}
    allergens = []
    for r in replay(conv, tools.kb):
        k = r["k"]
        t = new["turns"][k]
        stat["turns"] += 1
        stat["ok_before"] += bool(t["score"]["ok"])
        stat["card_bad_before"] += bool(t["score"].get("card"))
        said = G.extract(" ".join(x["utterance"] for x in conv["turns"][:k + 1]))
        truth_al = sorted(set(allergens) | set(said["allergens"]))
        focus = r["before"].focus_of(r["ref"])
        sc = score_turn(tools, r["before"], t["utterance"], t["labels"], t["step"], dict(t["final"], message=t["answer"]),
                        t["traj"], t["events"], allergens=truth_al, diets=said["diets"], focus=focus, menu=t.get("menu"))
        allergens = sorted(set(truth_al) | set(sc["truth"]["allergy"]))
        old_codes = [c for c, _ in t["score"]["issues"]]
        if "label" in old_codes:                                       # 模拟用户的标签不合要求：还是不要
            sc["ok"] = False
            sc["issues"].append(("label", "模拟用户的标签不合要求"))
        changed = r["sent"] != t["sent"]
        if changed:
            stat["changed"] += 1
            bad = conflicts(tools, r, t)
            if bad:
                stat["conflict"] += 1
                sc["ok"] = False
                sc["issues"].append(("card_conflict", "；".join(bad)))
            if not _replace_sent(new["messages"], t["msg_start"], t["sent"], r["sent"]):
                stat["replace_fail"] += 1                                  # 找不到原来那段（不应该发生）：这一轮不学
                sc["ok"] = False
                sc["issues"].append(("card_conflict", "对话记录里找不到原来的状态卡，没法替换"))
        t["sent_old"], t["sent"] = t["sent"], r["sent"]
        t["card_changed"], t["score_old"], t["score"] = changed, t["score"], sc
        t["focus"] = list(focus) if focus else None
        stat["ok_after"] += bool(sc["ok"])
        stat["card_bad_after"] += bool(sc.get("card"))
    return new, stat


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="main")
    ap.add_argument("--dst", default="main_v2")
    a = ap.parse_args(argv)
    src, dst = GEN / a.src, GEN / a.dst
    dst.mkdir(parents=True, exist_ok=True)
    tools = load_tools(dense=False)
    total = {}
    with open(dst / "convs.jsonl", "w", encoding="utf-8") as f:
        for c in read_jsonl(src / "convs.jsonl"):
            new, st = rescue_conv(tools, c)
            f.write(json.dumps(new, ensure_ascii=False, default=str) + "\n")
            for k, v in st.items():
                total[k] = total.get(k, 0) + v
    if (src / "ledger.json").exists() and not (dst / "ledger.json").exists():
        shutil.copy(src / "ledger.json", dst / "ledger.json")          # 花费接着记（预算上限按原来的算）
    (dst / "rescue.json").write_text(json.dumps(total, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"重放 {total['turns']} 轮：状态卡变了 {total['changed']} 轮（其中和老师当时的做法冲突 {total['conflict']} 轮）；"
          f"规则合格 {total['ok_before']} → {total['ok_after']}；状态卡说错 {total['card_bad_before']} → {total['card_bad_after']}")
    return total


if __name__ == "__main__":
    main()
