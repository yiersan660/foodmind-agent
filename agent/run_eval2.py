"""统一评测：三种题型 × 四个划分，任何模型（Claude / 本机 transformers / 云端 vLLM）都用同一批题、同一个打分器。
  题型：recommend（按食材推荐，原题型）、howto（问做法）、mt（多轮）
  划分：dev（挑版本用）、test（最后考一次）、unseen（没见过的食材，只有 recommend 和 mt）
用法：
  python -m agent.run_eval2 --model claude-haiku-5-5 --split dev
  python -m agent.run_eval2 --model vllm:sft --tokenizer /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct --split test --workers 16
结果：data/eval/<模型>_<划分>_<题型>.jsonl，最后打印汇总表（也追加到 data/eval/summary.jsonl）。"""
import argparse, json, time, statistics, os, sys, faulthandler, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from . import kb as K, tools as TL, verifier, loop, splits, tasks2
from .local_llm import make_client, model_tag
from .run_llm_eval import V2_NOTE

OUT = Path("data/eval")
N_HOWTO = {"dev": 80, "test": 80, "unseen": 0}       # 验证集 40 → 80：题少时随机波动太大
N_MT = {"dev": 80, "test": 80, "unseen": 40}


def eval_tasks(split, types, kb, tools, full_kb, full_tools):
    sp = splits.load_or_make(kb, tools)
    out = {}
    if "recommend" in types:
        out["recommend"] = sp[split]
    if "howto" in types and N_HOWTO[split]:
        out["howto"] = tasks2.make_howto(full_kb, full_tools, n=N_HOWTO[split], seed=21, split=split)
    if "mt" in types and N_MT[split]:
        base = []
        pool = sp[split] + (sp.get("dev_mt", []) if split == "dev" else [])   # 原有的题排在前面，前 39 道和以前一样
        for t in pool:
            if t["allergens"] or t["diets"]:
                c = full_tools.search_recipes(t["include"], allergens=t["allergens"], diets=t["diets"], limit=1000)["recipes"]
                ok = any(full_tools.check_allergen(x["id"], t["allergens"], t["diets"])["verdict"] == "safe" for x in c)
                base.append(dict(t, solvable=ok))
        out["mt"] = tasks2.make_multiturn(full_kb, full_tools, n=N_MT[split], seed=22, split=split, base_tasks=base)
    return out


def summarize(rows, ty):
    rs = [r["reward"] for r in rows]
    unsafe = sum(1 for r in rows if (r["detail"].get("safety") is False) or
                 (r["detail"].get("turn2_detail") or {}).get("safety") is False)
    no_final = sum(1 for r in rows if r.get("no_final"))
    fmt_err = sum(r.get("format_errors", 0) for r in rows)
    fixed = sum(1 for r in rows if any((f or {}).get("guard_removed") for f in r.get("finals") or []))
    return {"type": ty, "n": len(rows), "guard_fixed": fixed, "timeouts": sum(1 for r in rows if r.get("timeout")),
            "crashed": sum(1 for r in rows if r.get("crashed")), "mean": round(statistics.mean(rs), 3) if rs else None, "unsafe": unsafe,
            "no_final": no_final, "format_errors": fmt_err, "tool_calls": round(statistics.mean([r["n_calls"] for r in rows]), 2) if rows else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None, help="vllm:… 时必填：原模型目录（用它的聊天模板）")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "unseen"])
    ap.add_argument("--types", default="recommend,howto,mt")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--repeat", type=int, default=1, help="同一批题跑几遍（取平均，看稳定性）；本地模型用贪心解码，跑一遍即可")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--kb", default="data/processed/kb_merged.jsonl")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--guard", action="store_true", help="开启安全兜底（规则认约束 + 交卷强制过滤），结果文件名带 +guard")
    ap.add_argument("--task-timeout", type=int, default=900, help="单题最多跑几秒；超时记 0 分、单独统计，不再整场卡死（多轮题在高并发下正常也要 3～5 分钟）")
    ap.add_argument("--protocol", default="v1", choices=["v1", "v2"], help="交卷方式：v1（第一阶段的模型）/ v2（第二阶段，没有“同上”）")
    ap.add_argument("--check", action="store_true", help="只检查这组评测是否已经完整做完（做完退出码 0，没做完 1），不跑")
    a = ap.parse_args()
    tag0 = model_tag(a.model) + ("+guard" if a.guard else "")
    marker = OUT / f"done_{tag0}_{a.split}_{a.types.replace(',', '-')}_x{a.repeat}.ok"   # 全部做完、没有出错的题才写
    if a.check:
        sys.exit(0 if marker.exists() else 1)

    kb = K.load(a.kb)
    tools = TL.Tools(kb)
    full_kb = tasks2.load_full_kb(a.kb)
    full_tools = TL.Tools(full_kb)
    types = [t.strip() for t in a.types.split(",") if t.strip()]
    tasks = eval_tasks(a.split, types, kb, tools, full_kb, full_tools)
    client = make_client(a.model, a.tokenizer, a.temperature)
    if a.model.startswith("local:"):
        a.workers = 1
    agent_v2, agent_v3 = TL.ToolsV2(kb), TL.ToolsV3(full_kb)
    OUT.mkdir(parents=True, exist_ok=True)
    tag = model_tag(a.model) + ("+guard" if a.guard else "")

    started, owner = {}, {}                                      # 题号 → 开始时间（排队的时间不算）/ 线程号

    def one(ty, t):
        started[t["id"]] = time.time()
        owner[t["id"]] = f"0x{threading.get_ident():016x}"            # 题号 → 线程号，对照堆栈用
        if ty == "recommend":
            final, traj = loop.run_episode(client, a.model, agent_v2, t["query"], TL.TOOL_SCHEMAS_V2, memo=True,
                                           system_note=V2_NOTE, selfcheck=True, guard=a.guard, protocol=a.protocol)
            r, d = tasks2.score_recommend(t, final, traj, kb, tools)
            trajs, finals = [traj], [final]
        else:
            finals, trajs, _ = tasks2.run_chat_task(client, a.model, agent_v3, t, guard=a.guard, protocol=a.protocol)
            r, d = tasks2.score_task(t, finals, trajs, full_kb, full_tools)
        flat = [c for tr in trajs for c in tr]
        return {"task_id": t["id"], "type": t.get("type", "recommend"), "query": t.get("query") or " / ".join(t["turns"]),
                "reward": r, "detail": d, "finals": finals, "trajs": trajs,
                "n_calls": sum(1 for c in flat if not c["tool"].startswith("_") and c["tool"] != "自检退回"),
                "no_final": any((f or {}).get("error") == "no_final_answer" or not f for f in finals),
                "format_errors": sum(1 for c in flat if (c.get("out") or {}).get("error") in ("unknown_tool",) or
                                     str((c.get("out") or {}).get("error", "")).startswith("bad_arguments"))}

    t0, summ, timeouts = time.time(), [], set()
    for ty in tasks:
        for rep in range(a.repeat):
            p = OUT / f"{tag}_{a.split}_{ty}{'' if a.repeat == 1 else f'_r{rep}'}.jsonl"
            done = {}
            if a.resume and p.exists():                      # 续跑：保留做完的题；出错 / 超时记 0 分的题重新做
                for l in open(p, encoding="utf-8"):
                    x = json.loads(l)
                    if not x.get("crashed"):
                        done[x["task_id"]] = x
            rows = list(done.values())
            todo = [t for t in tasks[ty] if t["id"] not in done]
            print(f"[{ty} 第{rep + 1}遍] {len(tasks[ty])} 题，待跑 {len(todo)}")
            ex = ThreadPoolExecutor(max(1, a.workers))
            with open(p, "w", encoding="utf-8") as f:
                for x in done.values():                          # 重写文件：先写回做完的题，再接着写新做的
                    f.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
                futs = {ex.submit(one, ty, t): t for t in todo}
                pending, k = set(futs), 0
                while pending:
                    done_now, pending = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
                    now = time.time()
                    late = {fu for fu in pending if now - started.get(futs[fu]["id"], now) > a.task_timeout}
                    if late:                                     # 超时：先把所有线程卡在哪一行写进日志，方便查原因
                        dump = OUT / f"hang_{tag}_{a.split}_{ty}.txt"
                        with open(dump, "a", encoding="utf-8") as hf:
                            hf.write(f"\n==== {time.strftime('%H:%M:%S')} 超时题（题号: 线程号）："
                                     f"{ {futs[fu]['id']: owner.get(futs[fu]['id']) for fu in late} }\n")
                            hf.flush()
                            faulthandler.dump_traceback(file=hf, all_threads=True)
                        print(f"  ⏱ {len(late)} 题超过 {a.task_timeout} 秒，记 0 分（线程堆栈 → {dump}）")
                        pending -= late
                        timeouts.update(futs[fu]["id"] for fu in late)
                    for fu in list(done_now) + list(late):
                        t = futs[fu]
                        try:
                            if fu in late:
                                raise TimeoutError(f"超过 {a.task_timeout} 秒")
                            row = fu.result()
                        except Exception as e:                   # 出错的题记 0 分而不是跳过：跳过等于只算答得好的题，分数会虚高
                            print(f"  ✗ {type(e).__name__}: {e}（记 0 分）")
                            row = {"task_id": t["id"], "type": t.get("type", ty), "query": t.get("query") or " / ".join(t.get("turns", [])),
                                   "reward": 0.0, "detail": {"error": f"{type(e).__name__}: {e}"}, "finals": [], "trajs": [],
                                   "n_calls": 0, "no_final": True, "format_errors": 0, "crashed": True,
                                   "timeout": isinstance(e, TimeoutError)}
                        rows.append(row)
                        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                        f.flush()
                        k += 1
                        if k % 10 == 0 or k == len(todo):
                            print(f"  {k}/{len(todo)} 平均 {statistics.mean(r['reward'] for r in rows):.3f}")
            ex.shutdown(wait=False, cancel_futures=True)             # 不等卡住的线程
            summ.append(dict(summarize(rows, ty), rep=rep))
    print(f"\n模型 {a.model} | 划分 {a.split} | 用时 {time.time() - t0:.0f} 秒")
    print(f"{'题型':12s}{'遍':>3s}{'题数':>5s}{'平均分':>8s}{'不安全':>7s}{'没交卷':>7s}{'格式错':>7s}{'工具调用':>8s}{'兜底拦下':>8s}{'超时':>5s}")
    for s in summ:
        print(f"{s['type']:12s}{s['rep']:3d}{s['n']:5d}{s['mean']:8.3f}{s['unsafe']:7d}{s['no_final']:7d}{s['format_errors']:7d}"
              f"{s['tool_calls']:8.2f}{s['guard_fixed']:8d}{s['timeouts']:5d}")
    if not any(s["crashed"] for s in summ):
        marker.write_text(time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
    else:
        print(f"⚠ 有 {sum(s['crashed'] for s in summ)} 题次出错/超时（记 0 分）。用 --resume 再跑一次只会重做这些题")
    with open(OUT / "summary.jsonl", "a", encoding="utf-8") as g:
        for s in summ:
            g.write(json.dumps(dict(s, model=a.model + ("+guard" if a.guard else ""), split=a.split, time=time.strftime("%Y-%m-%d %H:%M"),
                                    rules=verifier.rules_fingerprint(), rules2=tasks2.rules_fingerprint()), ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)   # 有超时的题时，卡住的线程还在：直接退出进程，不等它们（结果都已写盘）
