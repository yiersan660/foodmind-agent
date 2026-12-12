"""真模型回归：用真模型把多轮剧本（agent/scenarios.py）全部跑一遍，统计通过多少段、每种问题出现几次。
本地模型：先运行 start_local.ps1（它会开好 llama-server 并设好 FM_LLAMA），关掉网页后在同一个窗口运行：
  python -m agent.replay                  # 新流程（状态卡 + 必须动作 + 检查 + 程序兜底）
  python -m agent.replay --plain          # 旧流程（不记状态卡），用来对比改之前 / 改之后
  python -m agent.replay --only A1,B2     # 只跑几段（按编号开头匹配）
  python -m agent.replay --model claude-haiku-5-5   # 用 API 模型跑（要设 ANTHROPIC_API_KEY，会花钱）
每段大约 30 秒 ~ 2 分钟，全部 41 段约 30~60 分钟。
结果：data/replay/<时间>_<new|plain>.jsonl（每轮明细）+ 屏幕上的汇总表。
怎么算通过（看最后一轮推荐的菜）：
  有 goal 的段：use 里的食材至少有一道菜全用上；avoid 里的食材一道都没有；tool 里的厨具一道都不用
  没 goal 的段：最后一轮没有落到兜底（没答好 / 带着问题交卷）"""
import argparse, collections, json, os, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def judge(kb, sc, final, events):
    from .state import uses
    from .normalize import clean_term, canon
    g, recs = sc.get("goal") or {}, [r for r in (final.get("recipes") or []) if r in kb.recs]
    why = []
    if g.get("use"):
        need = [clean_term(canon(x)) for x in g["use"]]
        if not any(all(uses(kb, r, t) for t in need) for r in recs):
            why.append("没有一道菜同时用上 " + "、".join(g["use"]))
    for t in g.get("avoid") or []:
        bad = [kb.recs[r]["name"] for r in recs if uses(kb, r, clean_term(canon(t)))]
        if bad:
            why.append(f"「{bad[0]}」里有 {t}")
    for tool in g.get("tool") or []:
        bad = [kb.recs[r]["name"] for r in recs if tool in kb.steps_blob.get(r, "") or
               tool in " ".join(e.get("name", "") for e in kb.recs[r].get("equipment") or [])]
        if bad:
            why.append(f"「{bad[0]}」要用{tool}")
    if g.get("stay"):                                                   # 改 / 问这道菜：最后一轮还在讲第一轮那道菜
        first = sc.get("_first") or []
        if first and not set(first) & set(recs):
            why.append("换成了别的菜")
        g = {k: v for k, v in g.items() if k != "stay"}
    if not g and any(e in events for e in ("fallback", "accepted_with_issues", "error")):
        why.append("最后一轮没答好")
    return why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plain", action="store_true", help="旧流程：不记状态卡、不按状态检查")
    ap.add_argument("--only", default="", help="只跑这些编号开头的剧本，逗号分隔，如 A1,B")
    ap.add_argument("--model", default="", help="默认用 FM_LLAMA 指向的本地模型")
    a = ap.parse_args()
    import app
    from .chat import ChatSession
    from .scenarios import SCENARIOS
    model = a.model or ("llamacpp:" + os.environ["FM_LLAMA"] if os.environ.get("FM_LLAMA") else "")
    if not model:
        sys.exit("没有找到本地模型：先运行 start_local.ps1（它会设好 FM_LLAMA），或者用 --model 指定")
    tools, client = app.get_tools(), app.client_for(model)
    scs = [s for s in SCENARIOS if not a.only or any(s["id"].startswith(x.strip()) for x in a.only.split(","))]
    mode = "plain" if a.plain else "new"
    out = Path("data/replay") / f"{time.strftime('%m%d_%H%M')}_{mode}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"模型 {model}，{mode} 流程，{len(scs)} 段剧本 → {out}\n")
    stats, kinds, t_all = collections.Counter(), collections.defaultdict(lambda: [0, 0]), time.time()
    with open(out, "w", encoding="utf-8") as f:
        for i, sc in enumerate(scs, 1):
            s = ChatSession(client, tools, model=model, guard=True, robust=True, time_budget=120, track=not a.plain,
                            protocol=os.environ.get("FM_PROTOCOL", "v2"))    # 交卷格式：默认第二阶段的 v2（第一阶段的 sft 设 FM_PROTOCOL=v1）
            final, events = {}, []
            for k, (text, _, _) in enumerate(sc["turns"]):
                t0 = time.time()
                try:
                    msg, traj, final = s.ask(text)
                except Exception as e:                                   # noqa：一段出错不影响其它段
                    msg, traj, final = f"出错：{type(e).__name__}: {e}", [], {"message": "", "recipes": []}
                    s.events.append("error")
                events = list(s.events)
                if k == 0:
                    sc["_first"] = [r for r in final.get("recipes") or [] if r in tools.kb.recs][:1]
                for e in events:
                    if not (e.startswith("soft:") or (":" in e and not e.startswith("check:"))):   # 出错的详细说明不计数
                        stats[e] += 1
                stats["program_search"] += sum(1 for x in traj if x["tool"] == "_program_search")
                stats["turns"] += 1
                f.write(json.dumps({"id": sc["id"], "user": text, "answer": msg[:600], "secs": round(time.time() - t0, 1),
                                    "recipes": [tools.kb.recs[r]["name"] for r in final.get("recipes") or [] if r in tools.kb.recs],
                                    "events": events, "steps": [x["tool"] for x in traj]}, ensure_ascii=False) + "\n")
                f.flush()
            why = judge(tools.kb, sc, final, events)
            kinds[sc["kind"]][0] += 1
            kinds[sc["kind"]][1] += not why
            print(f"[{i}/{len(scs)}] {'✓' if not why else '✗'} {sc['id']}" + (f"  —— {'；'.join(why)}" if why else ""))
            f.write(json.dumps({"id": sc["id"], "summary": True, "pass": not why, "why": why}, ensure_ascii=False) + "\n")
    ok = sum(v[1] for v in kinds.values())
    print(f"\n==== {mode} 流程：通过 {ok}/{len(scs)} 段，{stats['turns']} 轮，用时 {(time.time() - t_all) / 60:.0f} 分钟")
    for k, (n, p) in sorted(kinds.items()):
        print(f"  {k:<6} {p}/{n}")
    names = {"check:coverage": "推荐没用上用户的食材", "check:search_all": "没按全部食材搜", "check:copy": "照抄之前的回答",
             "check:ungrounded": "点了没查到过的菜", "check:avoid": "推荐了不要/没有的食材", "check:equipment": "用了没有的厨具",
             "check:read_recipe": "没读菜谱原文就讲做法", "check:claims_none": "说没有但其实有", "program_search": "程序补查",
             "check:denies_known": "说没有某道菜（其实查到过）", "check:number": "做法里的时间对不上原文", "append": "末尾补了一句",
             "check:unanswered": "没回应用户问到的东西", "fallback_facts": "程序直接给出事实（没换菜）", "dedupe_lines": "删了重复的提示",
             "fallback_list": "直接列出程序查到的菜", "fallback": "没答好", "accepted_with_issues": "带着问题交卷",
             "consistency": "旧检查退回", "degenerate": "复读截断", "broken_call": "工具调用写坏", "same_above": "只交“同上”",
             "timeout": "超时", "error": "出错"}
    print("  问题 / 兜底次数：")
    for k, v in stats.most_common():
        if k != "turns":
            print(f"    {names.get(k, k)}：{v}")
    os._exit(0)


if __name__ == "__main__":
    main()
