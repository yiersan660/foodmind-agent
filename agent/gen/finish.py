"""救数据 + 补跑：一条命令跑完，不用人看着。
  python -m agent.gen.finish
步骤（每一步做完会记下来，中途断了再运行同一条命令，从断的地方接着做）：
  1 救数据      用新程序重新生成昨晚数据的状态卡、重新检查（rescue.py，不花钱）→ data/gen/main_v2
  2 校准评审    拿昨晚 Sonnet 评过的那些轮，让 Haiku 和 Sonnet 都用新评审方式评一遍，看两者结论一致多少
               一致 ≥ 80%：照常（Haiku 全评 + Sonnet 抽查）；不到 80%：再加一步 Sonnet 复核 Haiku 拿不准的轮次
  3 评审 main_v2
  4 算配额      救回来以后每类已经有多少轮要学的、各类评审合格率 → 每类还差多少
  5 补跑        只补缺的类别（data/gen/boost），各类够了或预算用完就停
  6 评审补跑的数据
  7 报告 + 拼训练数据（不带分词器，长度按字数粗估；有分词器时再单独跑 build 看真实长度）
总预算：全部加起来不超过 $20（其中 $1.5 留给以后的评测集）；每一步都有单独的上限（caps.json）。
结论写在 data/gen/finish/summary.md，进度在 data/gen/finish/progress.log。"""
import argparse, collections, json, os, subprocess, sys, time
from .common import GEN, read_jsonl
from .select import verdicts, statuses, to_judge
from .plan import TARGETS
from .overnight import keep_awake, run as run_cmd
from . import overnight as O

OUT = GEN / "finish"
TOTAL, EVAL_RESERVE = 20.0, 1.5
AGREE_OK = 0.80


def say(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "progress.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def spent(name):
    p = GEN / name / "ledger.json"
    return sum(json.loads(p.read_text(encoding="utf-8")).get("spent", {}).values()) if p.exists() else 0.0


def judge_state(name, out="judge.jsonl"):
    p = GEN / name / (out.replace(".jsonl", "") + "_state.json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"batches": []}


def judge_done(name, stages, out="judge.jsonl"):
    """这几步都提交过、而且全部收回了。"""
    bs = judge_state(name, out)["batches"]
    return set(stages.split(",")) <= {b["stage"] for b in bs} and all(b["collected"] for b in bs)


def judge(name, stages, out="judge.jsonl", items="", hours=8):
    args = ["agent.gen.judge", "--name", name, "--stages", stages, "--out", out, "--wait", "30"] + (["--items", items] if items else [])
    end, errors = time.time() + hours * 3600, 0
    while time.time() < end:
        code = run_cmd(f"judge_{name}.log", *args)
        if judge_done(name, stages, out):
            say(f"{name} 评审（{stages}）全部收回")
            return True
        if code != 0:
            errors += 1
            say(f"{name} 评审出错（第 {errors} 次，见 judge_{name}.log），1 分钟后接着收")
            if errors >= 8:
                return False
            time.sleep(60)
    say(f"{name} 评审等了 {hours} 小时还没收齐")
    return False


def agreement(name, out):
    g = read_jsonl(GEN / name / out)
    h = {(x["conv"], x["turn"]): x["pass"] for x in g if x["judge"] == "haiku"}
    s = {(x["conv"], x["turn"]): x["pass"] for x in g if x["judge"] == "sonnet"}
    both = set(h) & set(s)
    return {"n": len(both), "agree": sum(h[k] == s[k] for k in both) / max(1, len(both)),
            "haiku_pass": sum(h[k] for k in both) / max(1, len(both)), "sonnet_pass": sum(s[k] for k in both) / max(1, len(both))}


def kept_by_class(name):
    convs = read_jsonl(GEN / name / "convs.jsonl")
    ver = verdicts(read_jsonl(GEN / name / "judge.jsonl"))
    kept, judged, passed = collections.Counter(), collections.Counter(), collections.Counter()
    for c in convs:
        sts = statuses(c, ver)
        for k, (t, s) in enumerate(zip(c["turns"], sts)):
            kept[t["cls"]] += s == "keep"
            if (c["id"], k) in ver:
                judged[t["cls"]] += 1
                passed[t["cls"]] += ver[(c["id"], k)]["pass"]
    rate = {c: round(passed[c] / judged[c], 3) if judged[c] else 0.5 for c in TARGETS}
    return dict(kept), rate


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-gen", type=float, default=5.0, help="补跑生成部分最多花多少（美元）")
    a = ap.parse_args(argv)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("没有设置 ANTHROPIC_API_KEY：先运行 $env:ANTHROPIC_API_KEY=\"你的key\"，再运行这条命令")
    OUT.mkdir(parents=True, exist_ok=True)
    O.OUT = OUT                                                     # 子命令的日志也写到 data/gen/finish/
    keep_awake(True)
    t0 = time.time()
    S = ["# 救数据 + 补跑（" + time.strftime("%Y-%m-%d %H:%M") + " 开始）", ""]
    try:
        # 1 救数据
        if not (GEN / "main_v2" / "rescue.json").exists():
            say("1 救数据：重新生成状态卡、重新检查（不花钱）")
            run_cmd("rescue.log", "agent.gen.rescue", "--src", "main", "--dst", "main_v2")
        r = json.loads((GEN / "main_v2" / "rescue.json").read_text(encoding="utf-8"))
        S += ["## 1 救数据", f"重放 {r['turns']} 轮：状态卡变了 {r['changed']} 轮（和老师当时做法冲突、不学 {r['conflict']} 轮）；"
              f"规则合格 {r['ok_before']} → {r['ok_after']}；状态卡说错 {r['card_bad_before']} → {r['card_bad_after']}", ""]
        # 预算：main_v2 接着 main 的账本记；评审上限 = 昨晚花的 + 这次给的（只在第一次定，中途断了重跑不会再加）
        if not (GEN / "main_v2" / "caps.json").exists():
            led = json.loads((GEN / "main_v2" / "ledger.json").read_text(encoding="utf-8"))["spent"]
            caps = {"haiku_gen": 0, "sonnet_user": 0, "eval_users": 0,
                    "haiku_judge": led.get("haiku_judge", 0) + 1.3, "sonnet_judge": led.get("sonnet_judge", 0) + 3.4}
            (GEN / "main_v2" / "caps.json").write_text(json.dumps(caps), encoding="utf-8")
        # 2 校准
        calib = GEN / "main_v2" / "calib.json"
        if not calib.exists():
            old = {(g["conv"], g["turn"]) for g in read_jsonl(GEN / "main" / "judge.jsonl") if g["judge"] == "sonnet"}
            ok = {(c["id"], k) for c, k in to_judge(read_jsonl(GEN / "main_v2" / "convs.jsonl"))}
            calib.write_text(json.dumps(sorted(old & ok), ensure_ascii=False), encoding="utf-8")
        if not judge_done("main_v2", "haiku,sonnet_all", "calib.jsonl"):
            say("2 校准新评审：Haiku 和 Sonnet 评同一批轮次")
            judge("main_v2", "haiku,sonnet_all", out="calib.jsonl", items="calib.json")
        ag = agreement("main_v2", "calib.jsonl")
        review = ag["agree"] < AGREE_OK
        S += ["## 2 新评审校准", f"{ag['n']} 轮两个都评：一致 {ag['agree']:.0%}（Haiku 合格 {ag['haiku_pass']:.0%}，Sonnet 合格 {ag['sonnet_pass']:.0%}）；"
              + ("不到 80%：加一步 Sonnet 复核 Haiku 拿不准的轮次" if review else "达到 80%：Haiku 全评（校准时 Sonnet 评的那批算抽查，并进正式结果）"), ""]
        say(f"校准：一致 {ag['agree']:.0%}" + ("，加 Sonnet 复核" if review else ""))
        merged = GEN / "main_v2" / "calib_merged"
        if not merged.exists():                                     # 校准时 Sonnet 评的那批就是抽查：并进正式结果（Sonnet 的结论优先）
            with open(GEN / "main_v2" / "judge.jsonl", "a", encoding="utf-8") as f:
                for g in read_jsonl(GEN / "main_v2" / "calib.jsonl"):
                    if g["judge"] == "sonnet":
                        f.write(json.dumps(dict(g, stage="audit"), ensure_ascii=False) + "\n")
            merged.write_text("ok", encoding="utf-8")
        # 3 评审 main_v2：校准已经拿 Sonnet 评过一批（就是抽查），这里不再抽查；一致率不够时 Sonnet 复核拿不准的
        stages = "haiku" + (",review" if review else "")
        if not judge_done("main_v2", stages):
            say(f"3 评审 main_v2（{stages}）")
            judge("main_v2", stages)
        run_cmd("report.log", "agent.gen.report", "--name", "main_v2")
        # 4 配额
        have, rate = kept_by_class("main_v2")
        need = {c: max(0, n - have.get(c, 0)) for c, n in TARGETS.items()}
        S += ["## 3 救回来的数据（main_v2）", "| 类 | 要学的轮次 | 目标 | 还差 | 评审合格率 |", "|---|---|---|---|---|"] + \
             [f"| {c} | {have.get(c, 0)} | {n} | {need[c]} | {rate[c]:.0%} |" for c, n in TARGETS.items()] + ["", f"报告 data/gen/main_v2/report.md", ""]
        # 5 补跑：钱按剩下的分
        used = spent("main_v2")                                     # 已经包含 main 花的
        left = TOTAL - EVAL_RESERVE - used
        boost_caps = {"sonnet_user": 0.6, "haiku_judge": 0.6, "sonnet_judge": 0.8 + (0.6 if review else 0), "eval_users": 0}
        gen = max(0.0, min(a.max_gen, left - sum(boost_caps.values())))   # 先留出补跑数据的评审和 Sonnet 扮演用户的钱
        b_stages = "haiku,audit" + (",review" if review else "")
        if (GEN / "boost" / "gen_done").exists() or (sum(need.values()) and gen > 0.3):
            (GEN / "boost").mkdir(parents=True, exist_ok=True)
            quota = GEN / "boost" / "quota.json"
            if not (GEN / "boost" / "caps.json").exists():               # 只在第一次定（中途断了重跑不会再加钱）
                (GEN / "boost" / "caps.json").write_text(json.dumps(dict(boost_caps, haiku_gen=round(gen, 2))), encoding="utf-8")
                quota.write_text(json.dumps({"targets": TARGETS, "have": have, "keep_rate": rate}, ensure_ascii=False), encoding="utf-8")
            if not (GEN / "boost" / "gen_done").exists():
                cap = json.loads((GEN / "boost" / "caps.json").read_text(encoding="utf-8"))["haiku_gen"]
                say(f"5 补跑：生成最多 ${cap:.2f}，只补缺的类别：" + "，".join(f"{c} 差 {n}" for c, n in need.items() if n))
                for i in range(4):                                       # 断网 / 接口连续出错（退出码 2）：等 2 分钟接着生成
                    code = run_cmd("gen_boost.log", "agent.gen.run", "--name", "boost", "--quota", str(quota), "--target", "100000",
                                   "--workers", str(a.workers), "--budget", "20", "--seed", "7")   # 换个随机种子：不重复昨晚的设定和路线
                    if code == 0:
                        (GEN / "boost" / "gen_done").write_text(time.strftime("%Y-%m-%d %H:%M"), encoding="utf-8")
                        break
                    say(f"补跑出错（退出码 {code}，见 gen_boost.log），2 分钟后接着生成")
                    time.sleep(120)
            # 6 评审补跑的数据（生成全部结束后才评：不会漏评后来生成的）
            if (GEN / "boost" / "gen_done").exists() and not judge_done("boost", b_stages):
                say(f"6 评审补跑的数据（{b_stages}）")
                judge("boost", b_stages)
            run_cmd("report.log", "agent.gen.report", "--name", "boost")
        else:
            S += ["## 补跑", "不用补跑（各类都够了）或者预算不够了", ""]
        if (GEN / "boost").exists() and not (GEN / "boost" / "gen_done").exists():
            S += ["⚠️ 补跑没有正常结束（见 data/gen/finish/gen_boost.log）：再运行一次同一条命令会接着生成", ""]
        # 7 汇总 + 拼数据
        have2, _ = kept_by_class("boost") if (GEN / "boost" / "judge.jsonl").exists() else ({}, {})
        total = {c: have.get(c, 0) + have2.get(c, 0) for c in TARGETS}
        hard = sum(total[c] for c in ("改菜", "复合", "追问", "更新状态", "纠正"))
        S += ["## 合计（救回来的 + 补跑的）", "| 类 | main_v2 | boost | 合计 | 目标 |", "|---|---|---|---|---|"] + \
             [f"| {c} | {have.get(c, 0)} | {have2.get(c, 0)} | {total[c]} | {n} |" for c, n in TARGETS.items()] + \
             ["", f"合计 {sum(total.values())} 轮，改菜 / 复合 / 追问 / 更新状态 / 纠正 占 {hard / max(1, sum(total.values())):.0%}", ""]
        names = "main_v2" + (",boost" if (GEN / "boost" / "judge.jsonl").exists() else "")
        run_cmd("build.log", "agent.gen.build", "--name", names, "--max-len", "16384")
        S += [f"训练数据：data/train/sft2_*.jsonl（{names}；长度按字数粗估，有分词器时再跑一次 build 看真实长度）", ""]
        S += ["## 花费", f"main（昨晚 + 这次重评）${spent('main_v2'):.2f}，boost ${spent('boost'):.2f}，"
              f"合计 ${spent('main_v2') + spent('boost'):.2f}（上限 ${TOTAL - EVAL_RESERVE:.1f}，另留 ${EVAL_RESERVE} 给评测集）", ""]
    except Exception:
        import traceback
        S += ["## 出错", "```", traceback.format_exc()[-3000:], "```"]
        say("出错了，见 summary.md")
    finally:
        keep_awake(False)
        S.append(f"总用时 {(time.time() - t0) / 3600:.1f} 小时。")
        (OUT / "summary.md").write_text("\n".join(S), encoding="utf-8")
        say("全部结束。结论在 data/gen/finish/summary.md")


if __name__ == "__main__":
    main()
