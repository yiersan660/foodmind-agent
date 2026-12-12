"""输入理解小模型的训练数据（不用 torch，不花钱）：python -m agent.nlu_data
来源：
  1. Haiku 扩充的 data/nlu_train/aug_v1.jsonl（agent.gen.nlu_augment；每项都有答案）
  2. 造数据时模拟用户的话（data/gen/main，3789 轮；只用训练那一份，不用验证集 / 测试集的对话），标签按下面换算：
     意图：改菜 → modify，追问 → question，其它 → ""；要完整做法：这批数据里没有这种话，一律“否”
     食材的态度：（任何意图下）过敏 / 忌口的那几样 → 不要；改菜·去料 → 不要，改菜·缺料 → 没有，改菜 / 追问的其它 → 问到；更新状态·用完了 → 没有，不要某样 / 改主意 → 不要；
                 推荐 / 补充食材 → 有；问做法：在菜名里的 → 菜名，不在的（顺带说的“我有 X”）→ 有；标签没提到的食材 → 不学
     口味、忌口：这批标签里没有 → 不学（只从扩充数据学）；过敏：标签里有的按 9 类换算（推荐·过敏这类也算）；
       标签没写、规则也没认出 → 没有过敏；标签没写、规则却认出了 → 拿不准，不学
产出：data/nlu_train/train_v1.jsonl、val_v1.jsonl（验证那一份按对话树 / 调用分，只用来挑训练轮数和门槛，不碰考题）。
每条是一个“考法”：
  sent：整句 → 意图 / 要完整做法 / 口味 / 过敏 / 忌口（没有答案的项是 -1 或 null，不算损失）
  mention：句子里一个食材用【】标出来 → 态度（有 / 没有 / 不要 / 问到 / 菜名）"""
import hashlib, json, re
from pathlib import Path

DIR = Path("data/nlu_train")
INTENTS = ["", "modify", "question"]
POL = ["有", "没有", "不要", "问到", "菜名"]
TASTE = ["没说", "喜欢辣", "少辣", "不辣"]
ALLERGENS = ["花生", "坚果", "乳制品", "鸡蛋", "虾蟹", "鱼", "麸质", "大豆", "芝麻"]
DIETS = ["素食", "不吃猪肉", "不吃牛羊", "不吃酒"]


def prefix(focus_name, have=(), avoid=None):
    """给模型看的上下文：正在聊的菜、之前记下的有 / 不要 / 没有。"""
    f = re.sub(r"[^一-龥A-Za-z0-9]", "", focus_name or "")[:12] or "无"
    av = avoid or {}
    parts = [f"聊:{f}"]
    if have:
        parts.append("有:" + "、".join(list(have)[:6]))
    for lab in ("不要", "没有"):
        xs = [k for k, v in av.items() if v == lab][:6]
        if xs:
            parts.append(f"{lab}:" + "、".join(xs))
    return "[" + "][".join(parts) + "] "


def mark(text, start, end):
    return text[:start] + "【" + text[start:end] + "】" + text[end:]


def mentions(text, kb):
    """词表认出的食材（用户的话：同物异名也认）→ [(标准名, 开始, 结束)]，同一样只取第一次出现。"""
    from .state import find_terms
    out, seen = [], set()
    for m in find_terms(text, kb, syn=True):
        if m.name not in seen:
            seen.add(m.name)
            out.append((m.name, m.start, m.end, m.topic))
    return out


def examples_of(text, ctx_prefix, gold, kb, has_focus):
    """一句话 + 答案 → 若干条训练样本。gold 里没有的项用 None。"""
    sent = {"kind": "sent", "input": ctx_prefix + text,
            "intent": INTENTS.index(gold["intent"]) if has_focus and gold.get("intent") is not None else -1,
            "full": int(bool(gold["full"])) if has_focus and gold.get("full") is not None else -1,
            "taste": TASTE.index(gold["taste"]) if gold.get("taste") in TASTE else -1,
            "allergens": [int(a in gold["allergens"]) for a in ALLERGENS] if gold.get("allergens") is not None else None,
            "diets": [int(x in gold["diets"]) for x in DIETS] if gold.get("diets") is not None else None}
    out = [sent]
    for name, s, e, _ in mentions(text, kb):
        p = (gold.get("m") or {}).get(name)
        if p in POL:
            out.append({"kind": "mention", "input": ctx_prefix + mark(text, s, e), "pol": POL.index(p), "name": name})
    return out


def from_aug(kb, path=DIR / "aug_v1.jsonl"):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if path.exists() else []
    out = []
    for r in rows:
        if "text" not in r:                                           # 一句都没留下的调用（记账用的空行）
            continue
        f = r["ctx"]["focus"]
        name = kb.recs[f]["name"] if f and f in kb.recs else ""
        g = dict(r["gold"])
        if f and g.get("intent") is None:
            g["intent"] = ""
        split = "val" if int(hashlib.md5(r.get("job", r["id"]).encode()).hexdigest(), 16) % 10 == 0 else "train"
        for x in examples_of(r["text"], prefix(name), g, kb, bool(f)):
            out.append(dict(x, src="aug", split=split))
    return out


def gen_gold(labels, text, before_have, kb):
    """造数据时的标签 → 和考题同一种答案。"""
    from .gen.rules import truth_of, _said_items
    from . import guard as G
    T = truth_of(labels, list(before_have), text)
    m = {}
    ms = {name: topic for name, _, _, topic in mentions(text, kb)}
    al = set()
    for l in labels:
        it, sub = l.get("intent"), l.get("sub") or ""
        items = _said_items(l, text)
        if sub == "过敏":                                              # 任何意图下的“过敏”（推荐·过敏、问做法·过敏…）：这几样是过敏，不是“有”
            for a in l.get("items") or []:
                al |= set(G.extract(f"{a}过敏")["allergens"])
        for x in items:
            if x not in ms:
                continue
            if sub in ("过敏", "忌口"):
                pol = "不要"
            elif it == "改菜":
                pol = "不要" if sub == "去料" else "没有" if sub == "缺料" else "问到"
            elif it == "追问":
                pol = "问到"
            elif it == "更新状态" and sub == "用完了":
                pol = "没有"
            elif it == "更新状态" and sub in ("不要某样", "改主意"):
                pol = "不要"
            elif it == "推荐" or (it == "更新状态" and sub == "补充食材"):
                pol = "有"
            elif it == "问做法":
                pol = "菜名" if ms[x] else "有"
            else:
                continue
            m.setdefault(x, pol)
    for a in T["allergy"]:
        al |= set(G.extract(f"{a}过敏")["allergens"])
    # 标签里没写过敏、规则却认出了：拿不准（可能是标签漏了），这一句的过敏不学
    rule = set(G.extract(text)["allergens"])
    allergens = sorted(al) if al or not rule else None
    return {"intent": T["intent"], "full": False, "m": m, "taste": None, "allergens": allergens, "diets": None}


def from_gen(kb):
    from .gen.common import read_jsonl, GEN
    from .gen.replay_state import replay
    out = []
    for c in read_jsonl(GEN / "main" / "convs.jsonl"):
        split = "val" if int(hashlib.md5(str(c["tree"]).encode()).hexdigest(), 16) % 10 == 0 else "train"
        for r in replay(c, kb):
            t = c["turns"][r["k"]]
            before = r["before"]
            f = before.focus_of(r["ref"])
            g = gen_gold(t["labels"], t["utterance"], before.have, kb)
            pre = prefix(f[1] if f else "", list(before.have), dict(before.avoid))
            for x in examples_of(t["utterance"], pre, g, kb, f is not None):
                out.append(dict(x, src="gen", split=split))
    return out


def main():
    from .gen.common import load_kb
    from collections import Counter
    kb = load_kb()
    tests = {json.loads(l)["text"] for l in open("data/nlu_test/test_v1.jsonl", encoding="utf-8")}
    rows = [x for x in from_aug(kb) + from_gen(kb) if re.sub(r"^\[[^ ]*\] ", "", x["input"]).replace("【", "").replace("】", "") not in tests]
    DIR.mkdir(parents=True, exist_ok=True)
    for sp in ("train", "val"):
        with open(DIR / f"{sp}_v1.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                if x["split"] == sp:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
    c = Counter((x["split"], x["src"], x["kind"]) for x in rows)
    print("样本数：", dict(sorted(c.items())))
    pols = Counter(POL[x["pol"]] for x in rows if x["kind"] == "mention" and x["split"] == "train")
    print("训练集里食材态度的分布：", dict(pols))
    print("训练集里有口味答案的整句：", sum(1 for x in rows if x["kind"] == "sent" and x["split"] == "train" and x["taste"] >= 0))


if __name__ == "__main__":
    main()
