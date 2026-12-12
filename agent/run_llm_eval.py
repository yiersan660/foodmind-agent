"""真实 LLM 评测：让模型自己调用工具完成推荐任务，用同一套规则打分，和 naive / careful 基线对比。

用法（项目根目录）：
  先演练（不花钱、不需要 key，用假模型走一遍全流程）：
    python -m agent.run_llm_eval data\\processed\\kb_merged.jsonl --n 10 --dry-run
  真跑（需要 pip install anthropic，并设置环境变量 ANTHROPIC_API_KEY）：
    python -m agent.run_llm_eval data\\processed\\kb_merged.jsonl --n 10
  消融：--ablate no_check | no_memory | no_substitute
  换模型：--model claude-haiku-5-5

每做完一题就写一行到结果文件，中途报错不会丢掉已经花钱跑出来的结果。"""
import json, time, argparse
from pathlib import Path
from types import SimpleNamespace as NS
from . import kb as K, tools as TL, verifier, loop, baseline


class ReplayClient:
    """--dry-run 用的假模型：照着 careful 基线的操作顺序发出工具调用。只用来检查流程能跑通，分数没有意义。"""
    def __init__(self, task, tools):
        _, traj = baseline.run(task, tools, "careful")
        fin, _ = baseline.run(task, tools, "careful")
        self.script = [(x["tool"], x["args"]) for x in traj]
        self.script.append(("final_answer", {"recipes": fin.get("recipes", []), "no_solution": bool(fin.get("no_solution")), "message": "dry-run"}))
        self.messages, self.n = self, 0

    def create(self, **kw):
        # 第一次把所有查询/检查一次性发出，第二次交卷（真模型也能一轮调多个工具；这样不会被轮数上限卡住）
        self.n += 1
        batch = self.script[:-1] if self.n == 1 else self.script[-1:]
        self.script = self.script[len(batch):] if self.n == 1 else []
        blocks = [NS(type="tool_use", id=f"d{self.n}_{k}", name=name, input=args) for k, (name, args) in enumerate(batch)]
        return NS(content=blocks, stop_reason="tool_use", usage=NS(input_tokens=0, output_tokens=0))


V2_NOTE = ("\n补充：search_recipes 传入过敏原/忌口时，结果自带 verdict，可直接当作检查结果；需要再查时用 check_allergen 的 recipe_ids 一次查多道。"
            "\n注意：verdict=safe 只说明安全，不说明符合要求。recipes 里的每道菜都必须包含用户提到的每一样食材；"
            "只包含其中一部分的，放进 alternatives。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ablate", default="", choices=["", "no_check", "no_memory", "no_substitute"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="接着上次没跑完的继续，已完成的题不再调用 API")
    ap.add_argument("--tools", default="v1", choices=["v1", "v2"], help="v2：检索带 verdict 和主要食材、按相关度排序、可批量检查、重复调用直接复用")
    ap.add_argument("--selfcheck", action="store_true", help="交卷前自检：推荐不含要求的食材或不符合过敏忌口就退回修改（最多 2 次）")
    ap.add_argument("--workers", type=int, default=4, help="同时跑几道题（默认 4；遇到频率限制就调小）")
    ap.add_argument("--plain", action="store_true", help="全部用原来的“我想用X做菜”问法（对照组；题目条件和默认完全一样）")
    a = ap.parse_args()

    kb = K.load(a.path)
    tools = TL.Tools(kb)
    tasks = verifier.pick_subset(verifier.make_tasks(kb, tools, n=300, seed=0, plain=a.plain), a.n)   # 和 run_eval 同一批题（seed=0）
    FP = verifier.rules_fingerprint()
    print(f"规则版本 {FP} | 知识库 {len(kb)} 道菜 | 本次 {len(tasks)} 题（有解 {sum(t['solvable'] for t in tasks)}，无解 {sum(not t['solvable'] for t in tasks)}）")

    if a.model.startswith("local:") and not a.dry_run:          # 本地模型（见 local_llm.py）：不需要 API key，一张卡只能一次跑一题
        from .local_llm import LocalClient
        print(f"加载本地模型 {a.model} …")
        client = LocalClient(a.model)
        a.workers = 1
    elif not a.dry_run:
        try:
            import anthropic
        except ImportError:
            raise SystemExit("没装 anthropic 包。先运行：python -m pip install anthropic")
        import os
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise SystemExit('没设置 ANTHROPIC_API_KEY。PowerShell 里先运行：$env:ANTHROPIC_API_KEY="你的key"')
        client = anthropic.Anthropic(max_retries=5)

    agent_tools = TL.ToolsV2(kb) if a.tools == "v2" else tools          # 给模型用的工具；出题和打分始终用第一版 tools
    note = V2_NOTE if a.tools == "v2" else ""
    schemas = [s for s in (TL.TOOL_SCHEMAS_V2 if a.tools == "v2" else TL.TOOL_SCHEMAS) if not (a.ablate == "no_check" and s["name"] == "check_allergen")
               and not (a.ablate == "no_substitute" and s["name"] == "substitute")]
    tag = ("dryrun_" if a.dry_run else "") + (a.ablate or "full") + ("_plain" if a.plain else "") + ("_v2" if a.tools == "v2" else "") + ("_sc" if a.selfcheck else "")
    from .local_llm import model_tag
    outp = Path(a.path).parent / f"agent_llm_{model_tag(a.model)}_{tag}.jsonl"
    rs, viol, errs, usage = [], 0, 0, {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    done, new_rows = {}, []
    if a.resume and outp.exists():                                      # 断点续跑：读回已完成的题（题目必须一模一样才算）
        want = {t["id"]: t for t in tasks}
        for l in open(outp, encoding="utf-8"):
            if l.strip():
                x = json.loads(l)
                t = want.get(x["task"]["id"])
                if t and t["query"] == x["task"]["query"]:
                    x["task"] = t                                         # 用当前题目（“有没有解”可能被新规则改过）
                    x["reward"], x["detail"] = verifier.score(t, x["final"], x["trajectory"], kb, tools)   # 按当前规则重新打分
                    done[t["id"]] = x
        print(f"续跑：已完成 {len(done)} 题，跳过；还剩 {len(tasks) - len(done)} 题")
    t0 = time.time()
    with open(outp, "w", encoding="utf-8") as g:
        for x in done.values():                                         # 先把旧结果原样写回
            g.write(json.dumps(x, ensure_ascii=False, default=str) + "\n")
            rs.append(x["reward"]); viol += x["detail"].get("safety") is False
            for k in usage:
                usage[k] += (x.get("usage") or {}).get(k, 0)
        g.flush()
        todo = [(i, t) for i, t in enumerate(tasks, 1) if t["id"] not in done]

        def one(i, t):
            """跑一道题；每道题自己的 token 计数，最后再汇总（多线程同时改同一个字典会出错）。"""
            c = ReplayClient(t, tools) if a.dry_run else client
            u = {k: 0 for k in usage}
            final, traj = loop.run_episode(c, a.model, agent_tools, t["query"], schemas,
                                           use_memory=a.ablate != "no_memory", usage=u,
                                           memo=a.tools == "v2", system_note=note, selfcheck=a.selfcheck)
            return i, t, final, traj, u

        from concurrent.futures import ThreadPoolExecutor, as_completed
        fatal = None
        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            futs = {ex.submit(one, i, t): (i, t) for i, t in todo}
            for f in as_completed(futs):
                i, t = futs[f]
                try:
                    _, _, final, traj, u = f.result()
                except Exception as e:
                    name = type(e).__name__
                    if name in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError"):
                        hint = "\n额度不足：去 Console 的 Billing 充值后，在原命令后面加 --resume 接着跑。" if "credit balance" in str(e) else ""
                        fatal = f"API 报错（{name}），停止：{e}\n已完成的 {len(rs)} 题保存在 {outp}{hint}"
                        for other in futs:
                            other.cancel()
                        continue
                    errs += 1
                    print(f"  第 {i} 题出错，跳过：{name}: {e}")
                    if errs >= 5:
                        fatal = f"出错太多，停止。已完成的保存在 {outp}"
                        for other in futs:
                            other.cancel()
                    continue
                r, d = verifier.score(t, final, traj, kb, tools)
                rs.append(r)
                viol += d.get("safety") is False
                for k in usage:
                    usage[k] += u.get(k, 0)
                row = {"task": t, "final": final, "trajectory": traj, "reward": r, "detail": d, "usage": u, "rules": FP}
                new_rows.append(row)
                g.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                g.flush()
                print(f"  [{len(rs)}/{len(tasks)}] 第{i}题 奖励 {r:.2f} | 工具调用 {sum(1 for c in traj if not c['tool'].startswith('_'))} 次 | {t['query'][:30]}")
        if fatal:
            raise SystemExit(fatal)

    if not rs:
        raise SystemExit("一题都没跑完。")
    done_rows = list(done.values())
    base = {}
    for mode in ("naive", "careful"):                                   # 同一批题上的两个基线，方便并排比较
        br, bv = [], 0
        for t in tasks:
            fin, tr = baseline.run(t, tools, mode)
            r, d = verifier.score(t, fin, tr, kb, tools)
            br.append(r); bv += d.get("safety") is False
        base[mode] = (sum(br) / len(br), bv)
    print(f"\n同一批 {len(tasks)} 题：")
    print(f"  naive   平均奖励 {base['naive'][0]:.3f} | 安全违规 {base['naive'][1]}")
    print(f"  careful 平均奖励 {base['careful'][0]:.3f} | 安全违规 {base['careful'][1]}")
    print(f"  {a.model}/{tag}  平均奖励 {sum(rs) / len(rs):.3f} | 安全违规 {viol} | 完成 {len(rs)} 题 | 出错跳过 {errs}")
    # 美元/百万 token：(输入, 输出, 缓存读, 缓存写5分钟)
    price = {"claude-sonnet-5-5": (2, 10, 0.10, 2.50), "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),
             "claude-opus-5-5": (4, 20, 0.20, 5)}.get(a.model)
    U = usage
    cr, cw = U.get("cache_read_input_tokens", 0), U.get("cache_creation_input_tokens", 0)
    cost = ""
    if price:
        c = (U["input_tokens"] * price[0] + U["output_tokens"] * price[1] + cr * price[2] + cw * price[3]) / 1e6
        nocache = ((U["input_tokens"] + cr + cw) * price[0] + U["output_tokens"] * price[1]) / 1e6
        cost = f" | 约 ${c:.2f}（不用缓存约 ${nocache:.2f}）"
    rows = done_rows + new_rows
    calls = [sum(1 for c in x["trajectory"] if not c["tool"].startswith("_")) for x in rows]
    turns = [1 + max([c.get("turn", 0) for c in x["trajectory"]] or [0]) for x in rows]
    nudged = sum(any(c["tool"] == "_nudge_final" for c in x["trajectory"]) for x in rows)
    nudged_text = sum(any(c["tool"] == "_nudge_text" for c in x["trajectory"]) for x in rows)
    rejected = sum(any(c["tool"] == "_selfcheck_reject" for c in x["trajectory"]) for x in rows)
    flagged = [x for x in rows if x["detail"].get("message_flags")]
    nofinal = sum(x["final"].get("error") == "no_final_answer" for x in rows)
    print(f"  效率：平均工具调用 {sum(calls) / len(calls):.1f} 次 | 平均轮数 {sum(turns) / len(turns):.1f} | "
          f"最后一轮被提醒 {nudged} 题 | 文字回答被提醒交卷 {nudged_text} 题 | 自检退回过 {rejected} 题 | 最终没交卷 {nofinal} 题")
    if flagged:
        print(f"  回答文字疑似建议了过敏原/忌口（只记录、不扣分，请人工看）：{len(flagged)} 题，例如：{flagged[0]['detail']['message_flags'][:2]}")
    print(f"  token：输入 {U['input_tokens']:,} | 缓存命中 {cr:,} | 写入缓存 {cw:,} | 输出 {U['output_tokens']:,}{cost} | 本次用时 {time.time() - t0:.0f} 秒")
    if len(rs) < len(tasks):
        print(f"  注意：只完成 {len(rs)}/{len(tasks)} 题，上面的模型分数只基于已完成的题")
    print(f"  轨迹 -> {outp}")


if __name__ == "__main__":
    main()
