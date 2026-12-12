"""DPO 第 1 步的题目：训练数据里“老师答对、模型学过”的那些轮（和 sft2_all.jsonl 里标了“学”的完全一样，select.statuses == keep），
导出成和评测集一样的格式（data/eval_mt/train/convs.jsonl + questions.jsonl），这样答题、打分直接用评测那一套（agent/eval_mt.py）：
固定历史、程序现场算状态卡、同一套规则打分 → “答对 / 答错”的标准和评测完全一样。
  python -m agent.gen.dpo_split --name main_v2,boost
只留要用的：每段对话截到最后一轮要学的为止（后面的轮次用不到）。验证集、测试集一道都不用。
标签按评测集的做法修一遍（fix_labels：去掉从上一条回答里抄来的食材；过敏标签不动）。"""
import argparse, json
from pathlib import Path
from .common import GEN, read_jsonl
from .select import verdicts, statuses
from .evalset import fix_labels

OUT = Path("data/eval_mt/train")
TURN_KEYS = ("cls", "step", "utterance", "labels", "user_model", "menu", "focus", "msg_start", "sent", "answer", "final", "traj",
             "events", "score", "fixed_next")


def keep_turns(conv, ver):
    return [k for k, s in enumerate(statuses(conv, ver)) if s == "keep"]


def slim(conv, name, last):
    """截到第 last 轮（含）为止；id / 树名加上数据来源（两批数据的 id 会重名）。"""
    ts = conv["turns"][:last + 1]
    end = conv["turns"][last + 1]["msg_start"] if last + 1 < len(conv["turns"]) else len(conv["messages"])
    return {"id": f"{name}:{conv['id']}", "tree": f"{name}:{conv['tree']}", "branch": conv.get("branch", 0),
            "setting": conv["setting"], "sonnet_user": conv.get("sonnet_user", False), "system": conv["system"], "tools": conv["tools"],
            "messages": conv["messages"][:end], "turns": [{k: t[k] for k in TURN_KEYS if k in t} for t in ts]}


def build(names):
    from .. import guard as G
    from .common import SONNET
    convs, qs = [], []
    for name in names.split(","):
        ver = verdicts(read_jsonl(GEN / name / "judge.jsonl"))
        for c in read_jsonl(GEN / name / "convs.jsonl"):
            ks = keep_turns(c, ver)
            if not ks:
                continue
            s = slim(c, name, max(ks))
            convs.append(s)
            for k in ks:
                t = s["turns"][k]
                prev = s["turns"][k - 1]["answer"] if k else ""
                labels, removed = fix_labels(t["labels"], t["utterance"], prev)
                said = G.extract(" ".join(x["utterance"] for x in s["turns"][:k + 1]))
                qs.append({"qid": f"{s['id']}#{k}", "conv": s["id"], "tree": s["tree"], "branch": s["branch"], "turn": k, "cls": t["cls"],
                           "sonnet_user": t.get("user_model") == SONNET, "heldout": False,
                           "safety": bool(said["allergens"] or said["diets"] or t["cls"] == "无解"),
                           "labels": labels, "labels_removed": removed, "exclude": ""})
    return convs, qs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main_v2,boost", help="和拼训练数据时一样（gen/build.py --name）")
    a = ap.parse_args(argv)
    convs, qs = build(a.name)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "convs.jsonl", "w", encoding="utf-8") as f:
        for c in convs:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(OUT / "questions.jsonl", "w", encoding="utf-8") as f:
        for q in qs:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"对话 {len(convs)} 段，题 {len(qs)} 道（标签修掉食材的 {sum(bool(q['labels_removed']) for q in qs)} 道）")
    print("  " + "  ".join(f"{c} {n}" for c, n in Counter(q["cls"] for q in qs).most_common()))
    print(f"  → {OUT}")


if __name__ == "__main__":
    main()
