"""P2 第 1 步：让 SFT 之后的小模型自己把每道训练题做 k 遍（温度 0.8，有随机性），打分器逐个打分。
一次采样，三个用途：
- RFT（拒绝采样微调 / Expert Iteration）：满分的答案拿来再训练它自己（每题最多留 2 条、去重）→ rft.jsonl
- DPO：同一道题里，满分的当“好的”，分最低的当“差的”（两者至少差 0.3 分）→ dpo.jsonl
  这是 on-policy 的偏好数据：差的答案是模型自己真会犯的错，比拿老师的答案配对更有针对性。
- 诊断 GRPO：如果一道题 k 遍全对或全错，组内没有差别，GRPO 学不到东西；“有对有错”的题占比越高，GRPO 越有用。
在云端跑（需要 vLLM 服务）：
  python -m agent.sample_rollouts --model vllm:sft --tokenizer /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct --k 8"""
import argparse, json, random, statistics, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from . import kb as K, tools as TL, loop, tasks2
from .local_llm import make_client, to_hf_messages, to_hf_tools, model_tag
from .make_sft_data import build_tasks, mark_repairs
from .run_llm_eval import V2_NOTE

OUT = Path("data/train")


def episode(client, model, ty, t, kb, tools, full_kb, full_tools, agent_v2, agent_v3):
    if ty == "recommend":
        tr = {}
        final, traj = loop.run_episode(client, model, agent_v2, t["query"], TL.TOOL_SCHEMAS_V2, memo=True,
                                       system_note=V2_NOTE, selfcheck=True, transcript=tr)
        r, d = tasks2.score_recommend(t, final, traj, kb, tools)
        trajs = [traj]
    else:
        finals, trajs, tr = tasks2.run_chat_task(client, model, agent_v3, t)
        r, d = tasks2.score_task(t, finals, trajs, full_kb, full_tools)
    msgs = list(tr["messages"])
    if msgs and msgs[-1]["role"] == "user":
        msgs = msgs[:-1]
    hf = to_hf_messages(tr["system"], msgs)                  # 助手消息用模型生成的原文（Blocks.raw）
    flat = [c for x in trajs for c in x]
    clean = not any(c["tool"].startswith("_") or c["tool"] == "自检退回" for c in flat)
    return {"task_id": t["id"], "type": ty, "reward": r, "clean": clean, "tools": to_hf_tools(tr["tools"]), "messages": hf,
            "text": json.dumps([m.get("content") for m in hf if m["role"] == "assistant"], ensure_ascii=False)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--types", default="recommend,howto,mt")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--kb", default="data/processed/kb_merged.jsonl")
    ap.add_argument("--margin", type=float, default=0.3, help="DPO 好坏两条至少差多少分")
    a = ap.parse_args()
    kb = K.load(a.kb)
    tools = TL.Tools(kb)
    full_kb = tasks2.load_full_kb(a.kb)
    full_tools = TL.Tools(full_kb)
    types = [x.strip() for x in a.types.split(",") if x.strip()]
    tasks, _ = build_tasks(types, {"recommend": 500, "howto": 300, "mt": 200}, kb, tools, full_kb, full_tools)
    client = make_client(a.model, a.tokenizer, a.temperature)
    agent_v2, agent_v3 = TL.ToolsV2(kb), TL.ToolsV3(full_kb)
    _ = agent_v3.engine                                          # 先把检索引擎建好，别让 32 个线程同时去建
    jobs = [(ty, t) for ty in tasks for t in tasks[ty] for _ in range(a.k)]
    random.Random(0).shuffle(jobs)
    tag = model_tag(a.model)
    raw = OUT / f"samples_{tag}_k{a.k}.jsonl"
    by_task, t0 = {}, time.time()
    with ThreadPoolExecutor(a.workers) as ex, open(raw, "w", encoding="utf-8") as f:
        futs = [ex.submit(episode, client, a.model, ty, t, kb, tools, full_kb, full_tools, agent_v2, agent_v3) for ty, t in jobs]
        for i, fu in enumerate(as_completed(futs), 1):
            try:
                x = fu.result()
            except Exception as e:
                print(f"  ✗ {type(e).__name__}: {e}")
                continue
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
            by_task.setdefault((x["type"], x["task_id"]), []).append(x)
            if i % 200 == 0:
                print(f"  {i}/{len(jobs)}  {time.time() - t0:.0f} 秒")
    rft, dpo, mixed, stat = [], [], 0, {}
    for (ty, tid), xs in by_task.items():
        rs = [x["reward"] for x in xs]
        st = stat.setdefault(ty, {"tasks": 0, "mean": [], "pass@k": 0, "mixed": 0})
        st["tasks"] += 1
        st["mean"].append(statistics.mean(rs))
        st["pass@k"] += max(rs) >= 0.999
        st["mixed"] += max(rs) - min(rs) > 1e-6
        good = [x for x in xs if x["reward"] >= 0.999]
        seen = set()
        for x in sorted(good, key=lambda x: not x["clean"]):    # 先要过程干净的
            if x["text"] in seen or len(seen) >= 2:
                continue
            seen.add(x["text"])
            rft.append({"task_id": tid, "type": ty, "tools": x["tools"], "messages": mark_repairs(x["messages"]), "source": "self"})
        if good:
            worst = min(xs, key=lambda x: x["reward"])
            if good[0]["reward"] - worst["reward"] >= a.margin:
                dpo.append({"task_id": tid, "type": ty, "tools": good[0]["tools"], "chosen": good[0]["messages"],
                            "rejected": worst["messages"], "r_chosen": good[0]["reward"], "r_rejected": worst["reward"]})
    for name, rows in (("rft.jsonl", rft), ("dpo.jsonl", dpo)):
        with open(OUT / name, "w", encoding="utf-8") as g:
            for x in rows:
                g.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(f"\n采样 {len(jobs)} 次，用时 {time.time() - t0:.0f} 秒（原始结果 {raw}）")
    print(f"{'题型':12s}{'题数':>6s}{'平均分':>8s}{'pass@k':>8s}{'有对有错':>8s}")
    for ty, st in stat.items():
        print(f"{ty:12s}{st['tasks']:6d}{statistics.mean(st['mean']):8.3f}{st['pass@k'] / st['tasks']:8.2f}{st['mixed'] / st['tasks']:8.2f}")
    print(f"RFT 数据 {len(rft)} 条 → {OUT / 'rft.jsonl'}；DPO 对 {len(dpo)} 对 → {OUT / 'dpo.jsonl'}")


if __name__ == "__main__":
    main()
