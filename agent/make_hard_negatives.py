"""DPO 困难负例：拿一条满分示范，只把“最终推荐的菜”换成同一次检索结果里含过敏原/忌口的那道，其余一个字不改。
好坏两条只差在“推荐了不安全的菜”这一点上，DPO 学到的信号最干净（模型自己采样的好坏对，往往同时差在很多地方）。
用法（云端或本地都行，要知识库）：python -m agent.make_hard_negatives --n 400
输出 data/train/dpo_hard.jsonl（格式同 dpo.jsonl，可以和它一起喂给 train_dpo：--data a.jsonl,b.jsonl）。"""
import argparse, copy, json, random
from pathlib import Path
from . import tools as TL, tasks2


def constraints(msgs):
    al, di = set(), set()
    for m in msgs:
        for c in m.get("tool_calls") or []:
            a = c["function"].get("arguments") or {}
            if c["function"]["name"] in ("update_profile", "search_recipes", "search_by_name", "check_allergen"):
                al |= set(a.get("allergens") or [])
                di |= set(a.get("diets") or [])
    return sorted(al), sorted(di)


def seen_ids(msgs):
    out = []
    for m in msgs:
        if m["role"] != "tool":
            continue
        try:
            o = json.loads(m.get("content") or "")
        except Exception:
            continue
        for k in ("recipes", "results"):
            for x in (o.get(k) or []) if isinstance(o, dict) else []:
                if isinstance(x, dict) and x.get("id"):
                    out.append(x["id"])
    return list(dict.fromkeys(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train/sft.jsonl")
    ap.add_argument("--out", default="data/train/dpo_hard.jsonl")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--kb", default="data/processed/kb_merged.jsonl")
    a = ap.parse_args()
    kb = tasks2.load_full_kb(a.kb)
    tools = TL.Tools(kb)
    idx = tasks2.dish_index(kb)
    rows = [json.loads(l) for l in open(a.data, encoding="utf-8")]
    random.Random(0).shuffle(rows)
    out, stat = [], {}
    for x in rows:
        msgs = x["messages"]
        al, di = constraints(msgs)
        if not (al or di):
            continue
        # 最后一次交卷
        fi = next((i for i in range(len(msgs) - 1, -1, -1) if msgs[i]["role"] == "assistant" and
                   any(c["function"]["name"] == "final_answer" for c in msgs[i].get("tool_calls") or [])), None)
        if fi is None:
            continue
        call = next(c for c in msgs[fi]["tool_calls"] if c["function"]["name"] == "final_answer")
        rec = list(call["function"].get("arguments", {}).get("recipes") or [])
        if not rec:
            continue
        # 候选的“错误答案”：①对话里检索到过的菜 ②同名菜的其它版本 ③含同样食材的菜——都是模型真可能选错的
        cand = seen_ids(msgs[:fi])
        from .build_curated import clean_name
        cand += tasks2.versions_of(idx, clean_name(kb.recs.get(rec[0], {}).get("name") or ""))
        inc = [i for m in msgs for c in m.get("tool_calls") or [] for i in (c["function"].get("arguments") or {}).get("include") or []]
        if inc:
            cand += [r["id"] for r in tools.search_recipes(sorted(set(inc)), limit=50)["recipes"]]
        bad = [i for i in dict.fromkeys(cand) if i not in rec and i in kb.recs and
               tools.check_allergen(i, al, di)["verdict"] == "unsafe"]
        if not bad:
            continue
        b = bad[0]
        rej = copy.deepcopy(msgs)
        rc = next(c for c in rej[fi]["tool_calls"] if c["function"]["name"] == "final_answer")
        rc["function"]["arguments"]["recipes"] = [b] + rec[1:]
        good_name, bad_name = (kb.recs.get(rec[0]) or {}).get("name"), kb.recs[b].get("name")
        if good_name and bad_name and rej[fi].get("content"):                    # 回答文字里的菜名也一起换
            rej[fi]["content"] = rej[fi]["content"].replace(good_name, bad_name)
        msg = rc["function"]["arguments"].get("message")
        if good_name and bad_name and isinstance(msg, str):
            rc["function"]["arguments"]["message"] = msg.replace(good_name, bad_name)
        for m in rej:
            m.pop("train", None)
        chosen = [dict(m) for m in msgs]
        for m in chosen:
            m.pop("train", None)
        out.append({"task_id": x["task_id"], "type": x.get("type", "recommend"), "tools": x["tools"], "chosen": chosen,
                    "rejected": rej, "r_chosen": 1.0, "r_rejected": 0.0, "source": "hard_negative"})
        stat[x.get("type", "recommend")] = stat.get(x.get("type", "recommend"), 0) + 1
        if len(out) >= a.n:
            break
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"困难负例 {len(out)} 对 {stat} → {a.out}")


if __name__ == "__main__":
    main()
