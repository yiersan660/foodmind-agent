"""哪些轮次算数：生成、评审、报告、拼训练数据都调用这里，规则只写一处。
每一轮得到一个状态：
  keep      学：规则全过 + 评审合格
  mask      不学，但留在对话记录里、后面的轮次照样用：规则没过但不严重（issues.py），或评审不合格但不严重
  dup       不学：分叉出来的对话，开头和第一条分支一模一样的那几轮（第一条分支里已经学过）
  unjudged  不学：规则过了但还没评审（比如评审预算用完）
  cut       从这一轮起整段截断：状态卡说错、严重的问题（换了菜、编造菜名、不安全…），
            除非下一轮就是模拟用户在纠正它（那这一轮只是不学，老师改正的那一轮要学）
有效对话：第一轮就规则合格（生成时按它数够没够目标）。"""
from ..issues import severe


def rule_ok(turn):
    return bool(turn["score"]["ok"])


def is_valid(conv):
    return bool(conv["turns"]) and rule_ok(conv["turns"][0])


def fork_at(conv):
    """分叉出来的对话（branch > 0）：前几轮和第一条分支一样。"""
    return conv.get("fork_at", 2) if conv.get("branch", 0) > 0 else 0


def _fixed(conv, k):
    """这一轮的错，下一轮模拟用户在纠正。"""
    ts = conv["turns"]
    return bool(ts[k].get("fixed_next")) and k + 1 < len(ts) and ts[k + 1]["cls"] == "纠正"


def rule_cut(conv, k):
    """只看规则：这一轮要不要截断。"""
    t = conv["turns"][k]
    if rule_ok(t):
        return False
    bad = bool(t["score"].get("card")) or any(severe(c) for c, _ in t["score"]["issues"])
    return bad and not _fixed(conv, k)


def to_judge(convs):
    """要送去评审的 (对话, 轮次)：规则合格、在第一个要截断的轮次之前、不是分叉重复的开头。"""
    for c in convs:
        f = fork_at(c)
        for k, t in enumerate(c["turns"]):
            if rule_cut(c, k):
                break
            if rule_ok(t) and k >= f:
                yield c, k


def verdicts(graded):
    """(对话, 轮) → 评审结果 {"pass", "severe"}：Sonnet 评过的以 Sonnet 为准（复核 > 抽查 > 全评），否则看 Haiku。"""
    rank = {"review": 4, "audit": 3, "sonnet_all": 2, "haiku": 1}
    v, best = {}, {}
    for g in graded:
        key = (g["conv"], g["turn"])
        r = rank.get(g.get("stage") or ("audit" if g.get("judge") == "sonnet" else "haiku"), 0)
        if r >= best.get(key, -1):
            v[key], best[key] = {"pass": bool(g["pass"]), "severe": bool(g.get("severe"))}, r
    return v


def statuses(conv, ver):
    """每一轮的状态（见文件开头）。分叉重复的开头用第一条分支的评审结果。"""
    out, cut = [], False
    f = fork_at(conv)
    first = f"t{conv['tree']}-0" if "tree" in conv else conv["id"]
    for k, t in enumerate(conv["turns"]):
        if cut:
            out.append("cut")
            continue
        key = (conv["id"] if k >= f else first, k)
        if not rule_ok(t):
            s = "cut" if rule_cut(conv, k) else "mask"
        else:
            g = ver.get(key)
            if g is None:
                s = "unjudged"
            elif g["pass"]:
                s = "keep"
            else:
                s = "cut" if g["severe"] and not _fixed(conv, k) else "mask"
        if s == "keep" and t["cls"] == "纠正" and _misremember(t) and any(_misremember(x) for x in conv["turns"][:k]):
            s = "mask"                                                 # 同一段对话里重复的“用户记错了”：只学第一次
        if s == "cut":
            cut = True
        elif k < f:
            s = "dup"
        out.append(s)
    return out


def _misremember(t):
    return t.get("cls") == "纠正" and any(p.get("sub") == "记错了" for p in (t.get("step") or {}).get("parts", []))


def kept_turns(conv, ver):
    """这段对话要学的轮数。"""
    return sum(s == "keep" for s in statuses(conv, ver))
