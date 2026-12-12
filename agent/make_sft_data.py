"""训练数据：拒绝采样（rejection sampling）收集“好示范”。三种题型：
- recommend（按食材推荐，原评测题型）：评测循环 loop.run_episode，工具 v2 + 自检
- howto（问做法）、mt（多轮：mt_recommend / mt_followup）：前端同款 ChatSession，工具 v3 + 自检
流程：出训练题（只用训练划分：不含留出食材、和验证/测试集不重叠，见 splits.py / tasks2.py）
     → 老师模型（默认 Haiku 5.5）答题 → 打分器打分 → 全部存进 rollouts_*.jsonl
     → 满分的转成 Qwen 聊天格式写进 sft.jsonl。
“改错后满分”的也要：被自检退回 / 被提醒交卷之前的那几轮助手输出不学（train=False），只学改对之后的——教模型“错了怎么改”。
不满分的留着，以后做 DPO 当“差的那个”。
用法（项目根目录，需要 ANTHROPIC_API_KEY）：
  python -m agent.make_sft_data --types howto,mt --n 10              每种先跑 10 题看看
  python -m agent.make_sft_data --types recommend,howto,mt --resume  跑满（已跑过的跳过）
  python -m agent.make_sft_data --build-only                          只重新生成 sft.jsonl（不调 API）"""
import argparse, json, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from . import tools as TL, verifier, loop, splits, tasks2
from .local_llm import to_hf_messages, to_hf_tools
from .run_llm_eval import V2_NOTE

OUT = Path("data/train")
KB_PATH = "data/processed/kb_merged.jsonl"
N_DEFAULT = {"recommend": 500, "howto": 300, "mt": 200}
CORRECTION_MARKS = ("selfcheck_failed", "请把上面的回答用 final_answer", "提醒：下一轮是最后一轮")


def plain(x):
    """SDK 对象 → 普通 dict（存 JSON 用）。"""
    if isinstance(x, list):
        return [plain(i) for i in x]
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if hasattr(x, "model_dump"):
        return plain(x.model_dump(exclude_none=True))
    return x


def mark_repairs(msgs):
    """被纠正过的轮次：从这一轮开头到纠正消息之间的助手输出标 train=False（错的那几步不学，改对的学）。"""
    out = [dict(m) for m in msgs]
    turn_start = 0
    for i, m in enumerate(out):
        c = m.get("content") if isinstance(m.get("content"), str) else ""
        is_fix = any(k in c for k in CORRECTION_MARKS) and m["role"] in ("tool", "user")
        if is_fix:
            for j in range(turn_start, i):
                if out[j]["role"] == "assistant":
                    out[j]["train"] = False
        elif m["role"] == "user":
            turn_start = i
    return out


def to_example(task, tr, reward, detail, trajs, ttype):
    msgs = plain(tr["messages"])
    if msgs and msgs[-1]["role"] == "user":                     # 最后一条是交卷的工具结果，训练用不到
        msgs = msgs[:-1]
    flat = [c for t in trajs for c in t]
    clean = not any(c["tool"].startswith("_") or c["tool"] == "自检退回" for c in flat)
    return {"task_id": task["id"], "type": ttype, "query": task.get("query") or " / ".join(task.get("turns", [])),
            "solvable": task.get("solvable", task.get("kind") == "safe_exists"), "reward": reward, "clean": clean, "detail": detail,
            "hf_tools": to_hf_tools(tr["tools"]), "hf_messages": mark_repairs(to_hf_messages(tr["system"], msgs)),
            "rules": verifier.rules_fingerprint() if ttype == "recommend" else tasks2.rules_fingerprint()}


def _parse_out(txt):
    """工具结果（JSON 文本，可能被截断）→ dict；截断的就用正则把 id/verdict 抠出来（打分只需要这些）。"""
    import re
    try:
        return json.loads(txt)
    except Exception:
        pairs = re.findall(r'"id":\s*"([^"]+)"[^{}]*?"verdict":\s*"(\w+)"', txt or "")
        return {"recipes": [{"id": i, "verdict": v} for i, v in pairs], "results": [{"id": i, "verdict": v} for i, v in pairs]}


def replay(hf_messages):
    """从存下来的对话还原“每一轮的 final + 工具轨迹”，用新规则重新打分（不用再调 API）。"""
    finals, trajs, cur_t, cur_f, pending = [], [], [], None, []
    started = False
    for m in hf_messages[1:]:
        c = m.get("content") if isinstance(m.get("content"), str) else ""
        if m["role"] == "user" and not any(k in c for k in CORRECTION_MARKS):
            if started:
                finals.append(cur_f or {"error": "no_final_answer"}); trajs.append(cur_t)
            cur_t, cur_f, pending, started = [], None, [], True
        elif m["role"] == "user":
            cur_t.append({"tool": "_nudge", "args": {}, "out": {}})
        elif m["role"] == "assistant":
            pending = [c2["function"] for c2 in (m.get("tool_calls") or [])]
        elif m["role"] == "tool" and pending:
            fn = pending.pop(0)
            out = _parse_out(c)
            args = fn.get("arguments") or {}
            if fn["name"] == "final_answer":
                if isinstance(out, dict) and out.get("selfcheck_failed"):
                    cur_t.append({"tool": "_selfcheck_reject", "args": {}, "out": {}})
                else:
                    cur_f = dict(args)
            else:
                cur_t.append({"tool": fn["name"], "args": args, "out": out})
    if pending and pending[-1]["name"] == "final_answer":          # 最后一轮交卷的结果没存（训练用不到），直接算交了
        cur_f = dict(pending[-1].get("arguments") or {})
    if started:
        finals.append(cur_f or {"error": "no_final_answer"}); trajs.append(cur_t)
    return finals, trajs


def rescore(paths, tasks, kb, tools, full_kb, full_tools):
    """规则改了以后：用新规则给已有的 rollouts 重新打分；题目已不在新题集里的、或有一轮没交卷的删掉（--resume 时会重跑它们）。"""
    for ty in ("howto", "mt"):
        p = paths[ty]
        if not p.exists():
            continue
        by_id = {t["id"]: t for t in tasks.get(ty, [])}
        keep, drop, changed = [], 0, 0
        for l in open(p, encoding="utf-8"):
            x = json.loads(l)
            t = by_id.get(x["task_id"])
            if t is None or " / ".join(t["turns"]) != x["query"]:       # 题目内容对不上：不能拿新规则硬套
                drop += 1
                continue
            finals, trajs = replay(x["hf_messages"])
            if len(finals) != len(t["turns"]) or any(f.get("error") == "no_final_answer" for f in finals):
                drop += 1
                continue
            r, d = tasks2.score_task(t, finals, trajs, full_kb, full_tools)
            changed += abs(r - x["reward"]) > 1e-9
            x.update(reward=r, detail=d, rules=tasks2.rules_fingerprint())
            keep.append(x)
        with open(p, "w", encoding="utf-8") as f:
            for x in keep:
                f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
        print(f"  [{ty}] 重新打分 {len(keep)} 条（分数变化 {changed} 条），删除 {drop} 条（题目变了或没交卷，--resume 会重跑）")


def build_tasks(types, n, kb, tools, full_kb, full_tools):
    sp = splits.load_or_make(kb, tools)
    out = {}
    if "recommend" in types:
        out["recommend"] = sp["train"][:n.get("recommend", 500)]
    if "howto" in types:
        out["howto"] = tasks2.make_howto(full_kb, full_tools, n=n.get("howto", 300), seed=11, split="train")
    if "mt" in types:
        base = []
        for t in sp["train"]:                                   # 多轮题在“前端同款知识库”上跑：有没有解要重新算
            if not (t["allergens"] or t["diets"]):
                continue
            c = full_tools.search_recipes(t["include"], allergens=t["allergens"], diets=t["diets"], limit=1000)["recipes"]
            ok = any(full_tools.check_allergen(x["id"], t["allergens"], t["diets"])["verdict"] == "safe" for x in c)
            base.append(dict(t, solvable=ok))
        out["mt"] = tasks2.make_multiturn(full_kb, full_tools, n=n.get("mt", 200), seed=12, split="train", base_tasks=base)
    return out, sp


def build_sft(paths, train_ids=None):
    """所有 rollouts 里满分的 → sft.jsonl。recommend 题只要训练划分里的（老数据里含留出食材的题会被去掉）。"""
    good, stat, got = [], {}, set()
    for p in paths:
        if not Path(p).exists():
            continue
        for l in open(p, encoding="utf-8"):
            x = json.loads(l)
            ty = x.get("type", "recommend")
            s = stat.setdefault(ty, [0, 0, 0])
            s[0] += 1
            if ty == "recommend" and train_ids is not None and x["task_id"] not in train_ids:
                continue
            if x["reward"] >= 0.999 and (ty, x["task_id"]) not in got:     # 同一题多份满分（重试、换老师）只留一份
                got.add((ty, x["task_id"]))
                msgs = x["hf_messages"] if "type" in x else mark_repairs(x["hf_messages"])
                if not any(m["role"] == "assistant" and m.get("train", True) for m in msgs):
                    continue
                good.append({"task_id": x["task_id"], "type": ty, "repaired": not x["clean"], "tools": x["hf_tools"], "messages": msgs})
                s[1] += 1
                s[2] += not x["clean"]
    with open(OUT / "sft.jsonl", "w", encoding="utf-8") as g:
        for x in good:
            g.write(json.dumps(x, ensure_ascii=False) + "\n")
    for ty, (a, b, c) in stat.items():
        print(f"  {ty:10s} 跑过 {a} 题 → 进训练集 {b} 条（其中改错后满分 {c} 条）")
    print(f"共 {len(good)} 条 → {OUT / 'sft.jsonl'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default=KB_PATH)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--types", default="recommend,howto,mt")
    ap.add_argument("--n", type=int, default=0, help="每种题最多跑几题（0 = 默认：推荐 500、问做法 300、多轮 200）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--tries", type=int, default=1, help="配合 --hard：每道难题重试几次（Haiku 有随机性，重试常能答对，比换 Sonnet 便宜约 20 倍）")
    ap.add_argument("--hard", action="store_true", help="只跑 Haiku 没答满分的题（配合 --model claude-sonnet-5-5：用更强的老师补难题）")
    ap.add_argument("--rescore", action="store_true", help="规则改了：给已有的问做法/多轮 rollouts 重新打分（不调 API），再重建 sft.jsonl")
    a = ap.parse_args()
    from . import kb as K
    kb = K.load(a.path)
    tools = TL.Tools(kb)
    types = [t.strip() for t in a.types.split(",") if t.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    paths = {"recommend": OUT / f"rollouts_{a.model}.jsonl", "howto": OUT / f"rollouts_{a.model}_howto.jsonl",
             "mt": OUT / f"rollouts_{a.model}_mt.jsonl"}
    sp = splits.load_or_make(kb, tools)
    train_ids = {t["id"] for t in sp["train"]}
    if a.build_only:
        return build_sft(all_rollouts(), train_ids)

    full_kb = tasks2.load_full_kb(a.path)
    full_tools, agent_v3 = TL.Tools(full_kb), TL.ToolsV3(full_kb)
    tasks, _ = build_tasks(types, {t: (a.n or N_DEFAULT[t]) for t in types}, kb, tools, full_kb, full_tools)
    if a.hard:                                                # 难题：Haiku 跑过、但没拿满分的题
        hp = {"recommend": OUT / "rollouts_claude-haiku-5-5.jsonl", "howto": OUT / "rollouts_claude-haiku-5-5_howto.jsonl",
              "mt": OUT / "rollouts_claude-haiku-5-5_mt.jsonl"}
        for ty in types:
            failed = {json.loads(l)["task_id"] for l in open(hp[ty], encoding="utf-8") if json.loads(l)["reward"] < 0.999} \
                if hp[ty].exists() else set()
            if ty == "recommend":
                failed &= train_ids
            tasks[ty] = [t for t in tasks[ty] if t["id"] in failed]
        # 重试结果单独存（不覆盖原来的记录）；同一题重试多次
        paths = {ty: OUT / f"rollouts_{a.model}_{ty}_retry.jsonl" for ty in ("recommend", "howto", "mt")}
    if a.rescore:
        rescore(paths, tasks, kb, tools, full_kb, full_tools)
        return build_sft(all_rollouts(), train_ids)
    import anthropic
    client = anthropic.Anthropic(max_retries=5)
    usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    agent_v2 = TL.ToolsV2(kb)

    def one(ty, t):
        if ty == "recommend":
            tr, u = {}, {k: 0 for k in usage}
            final, traj = loop.run_episode(client, a.model, agent_v2, t["query"], TL.TOOL_SCHEMAS_V2, usage=u,
                                           memo=True, system_note=V2_NOTE, selfcheck=True, transcript=tr)
            r, d = tasks2.score_recommend(t, final, traj, kb, tools)
            return t, tr, r, d, [traj], u
        finals, trajs, tr = tasks2.run_chat_task(client, a.model, agent_v3, t)
        r, d = tasks2.score_task(t, finals, trajs, full_kb, full_tools)
        return t, tr, r, d, trajs, tr.get("usage", {})

    t0 = time.time()
    for ty in types:
        p = paths[ty]
        done = {json.loads(l)["task_id"] for l in open(p, encoding="utf-8")} if a.resume and p.exists() else set()
        todo = [t for t in tasks[ty] if t["id"] not in done] * (a.tries if a.hard else 1)
        print(f"[{ty}] {len(tasks[ty])} 题，待跑 {len(todo)}")
        with ThreadPoolExecutor(a.workers) as ex, open(p, "a", encoding="utf-8") as f:
            futs = [ex.submit(one, ty, t) for t in todo]
            for k, fu in enumerate(as_completed(futs), 1):
                try:
                    t, tr, r, d, trajs, u = fu.result()
                except Exception as e:
                    print(f"  ✗ {type(e).__name__}: {e}")
                    if type(e).__name__ in ("AuthenticationError", "PermissionDeniedError", "BadRequestError"):
                        raise
                    continue
                for kk in u:
                    usage[kk] += u.get(kk, 0)
                ex_ = to_example(t, tr, r, d, trajs, ty)
                f.write(json.dumps(ex_, ensure_ascii=False, default=str) + "\n")
                f.flush()
                print(f"  [{ty} {k}/{len(todo)}] 奖励 {r:.2f}{'' if ex_['clean'] else '（有纠正）'} | {ex_['query'][:30]}")
    pr = {"claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125), "claude-sonnet-5-5": (2, 10, 0.10, 2.50)}.get(a.model, (0, 0, 0, 0))
    cost = (usage["input_tokens"] * pr[0] + usage["output_tokens"] * pr[1] + usage["cache_read_input_tokens"] * pr[2]
            + usage["cache_creation_input_tokens"] * pr[3]) / 1e6
    print(f"\n用时 {time.time() - t0:.0f} 秒，花费约 ${cost:.2f}")
    build_sft(all_rollouts(), train_ids)


def all_rollouts():
    """所有老师（Haiku、Sonnet…）的答题记录都算：同一道题谁答对了都能进训练集。"""
    return sorted(OUT.glob("rollouts_claude-*.jsonl"))


if __name__ == "__main__":
    main()
