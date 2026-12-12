"""一条命令跑完放大生成的整晚流程，不用人看着：
  python -m agent.gen.overnight
同时做两件事：
  A. 用新评审器重评试跑数据（--fresh 只用一次），收齐后出试跑报告；
  B. 放大生成（目标 1000 段有效对话，8 段同时跑；中途出错 / 断网会自动接着跑）。
B 跑完、A 也收齐后看试跑结果：新评审器靠谱（Sonnet 合格率 ≥ 50% 且两个评审一致率 ≥ 70%）才评主数据并出报告；
不靠谱就停在这里（生成的数据都保存着），早上调好评审再评，免得把评审的钱花在没校准的评审器上。
每一步的输出照常显示在窗口里（前面标着【生成】【评审】），同时存进 data/gen/overnight/*.log，结论写在 data/gen/overnight/summary.md。
运行期间阻止电脑睡眠（只在 Windows 上；结束后恢复），不会关机。"""
import argparse, json, os, subprocess, sys, threading, time
from .common import GEN, read_jsonl
from .select import is_valid

OUT = GEN / "overnight"
GATE_PASS, GATE_AGREE = 0.50, 0.70


def now():
    return time.strftime("%H:%M:%S")


def say(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "progress.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def keep_awake(on):
    """Windows：运行期间不让系统睡眠（屏幕可以关）。别的系统什么都不做。"""
    if os.name != "nt":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception as e:                                          # noqa
        say(f"（没能阻止睡眠：{e}。请在系统设置里把“睡眠”改成“从不”）")


TAG = {"agent.gen.run": "生成", "agent.gen.judge": "评审", "agent.gen.report": "报告"}


def run(log, *args):
    """跑一个子命令：输出照常显示在窗口里（前面标上是哪一步），同时存进日志文件；返回退出码。"""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    tag = TAG.get(args[0], args[0]) + ("·" + args[args.index("--name") + 1] if "--name" in args else "")
    with open(OUT / log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {time.strftime('%m-%d %H:%M:%S')} python -m {' '.join(args)}\n")
        p = subprocess.Popen([sys.executable, "-u", "-m", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             encoding="utf-8", errors="replace")
        for line in p.stdout:
            f.write(line)
            f.flush()
            try:
                print(f"[{tag}] {line}", end="", flush=True)
            except Exception:                                       # 窗口显示不了的字符：只存日志
                pass
        return p.wait()


def judge_done(name):
    p = GEN / name / "judge_state.json"
    if not p.exists():
        return False
    bs = json.loads(p.read_text(encoding="utf-8")).get("batches", [])
    return bool(bs) and all(b["collected"] for b in bs) and {"haiku", "sonnet"} <= {b["judge"] for b in bs}


def judge_until_done(name, fresh, hours):
    log = f"judge_{name}.log"
    end, errors, first = time.time() + hours * 3600, 0, True
    while time.time() < end:
        args = ["agent.gen.judge", "--name", name, "--wait", "30"] + (["--fresh"] if fresh and first else [])
        code = run(log, *args)
        first = False
        if judge_done(name):
            say(f"{name} 评审全部收回")
            return True
        if code != 0:
            errors += 1
            say(f"{name} 评审这一次出错（第 {errors} 次，详见 {log}），1 分钟后接着收")
            if errors >= 8:
                say(f"{name} 评审连续出错太多次，停止")
                return False
            time.sleep(60)
        else:
            say(f"{name} 评审还在处理，接着等")
    say(f"{name} 评审等了 {hours} 小时还没收齐（再运行 python -m agent.gen.judge --name {name} --wait 60 接着收）")
    return False


def gen_status(name):
    convs = read_jsonl(GEN / name / "convs.jsonl")
    valid = sum(1 for c in convs if is_valid(c))
    p = GEN / name / "ledger.json"
    led = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    spent, limit = led.get("spent", {}), led.get("limit", {})
    broke = bool(limit) and spent.get("haiku_gen", 0) >= limit.get("haiku_gen", 1e9) - 0.01
    return len(convs), valid, sum(spent.values()), broke


def gen_until_done(name, target, workers, restarts=6):
    for k in range(restarts + 1):
        code = run(f"gen_{name}.log", "agent.gen.run", "--name", name, "--target", str(target), "--workers", str(workers))
        n, valid, spent, broke = gen_status(name)
        say(f"生成结束一次（退出码 {code}）：共 {n} 段，有效 {valid} 段，已花 ${spent:.2f}")
        if valid >= target:
            return True
        if broke:
            say("生成预算花完，停止生成")
            return True
        if k < restarts:
            say("还没凑够（可能是断网或接口出错），2 分钟后接着生成")
            time.sleep(120)
    return valid > 0


def pilot_metrics():
    J = read_jsonl(GEN / "pilot" / "judge.jsonl")
    h = {(j["conv"], j["turn"]): j["pass"] for j in J if j["judge"] == "haiku"}
    s = {(j["conv"], j["turn"]): j["pass"] for j in J if j["judge"] == "sonnet"}
    both = set(h) & set(s)
    m = {"haiku_n": len(h), "sonnet_n": len(s),
         "haiku_pass": sum(h.values()) / max(1, len(h)), "sonnet_pass": sum(s.values()) / max(1, len(s)),
         "agree": sum(h[k] == s[k] for k in both) / max(1, len(both))}
    m["ok"] = len(s) >= 30 and m["sonnet_pass"] >= GATE_PASS and m["agree"] >= GATE_AGREE
    return m


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip-pilot", action="store_true", help="不重评试跑数据（已经重评过）")
    ap.add_argument("--no-gate", action="store_true", help="不看试跑结果，生成完直接评主数据")
    a = ap.parse_args(argv)
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("没有设置 ANTHROPIC_API_KEY：先运行 $env:ANTHROPIC_API_KEY=\"你的key\"，再运行这条命令")
    OUT.mkdir(parents=True, exist_ok=True)
    keep_awake(True)
    t0 = time.time()
    summary = [f"# 放大生成整晚流程（{time.strftime('%Y-%m-%d %H:%M')} 开始）", ""]
    try:
        say(f"开始：A 重评试跑数据 + B 放大生成（目标 {a.target} 段，{a.workers} 段同时跑）。进度见 data/gen/overnight/")
        pilot_ok = {"done": a.skip_pilot}

        def pilot():
            try:
                done = judge_until_done("pilot", fresh=not (GEN / "pilot" / "judge_old1.jsonl").exists(), hours=8)
                run("report_pilot.log", "agent.gen.report", "--name", "pilot")
                pilot_ok["done"] = done
                say("试跑报告已更新：data/gen/pilot/report.md")
            except Exception as e:                                  # 试跑重评出错不影响生成
                say(f"试跑重评出错：{type(e).__name__}: {e}")

        th = None
        if not a.skip_pilot:
            th = threading.Thread(target=pilot, daemon=True)
            th.start()
        gen_until_done(a.name, a.target, a.workers)
        n, valid, spent, _ = gen_status(a.name)
        summary += [f"## 生成", f"共 {n} 段，有效（第一轮合格）{valid} 段，生成已花 ${spent:.2f}。日志 gen_{a.name}.log", ""]
        if th:
            say("生成完了，等试跑重评收齐……")
            th.join(timeout=8 * 3600)
        go = a.no_gate
        if not a.skip_pilot:
            m = pilot_metrics()
            summary += ["## 试跑重评（新评审器）",
                        f"Haiku 评 {m['haiku_n']} 轮，合格 {m['haiku_pass']:.0%}；Sonnet 评 {m['sonnet_n']} 轮，合格 {m['sonnet_pass']:.0%}；"
                        f"两者一致 {m['agree']:.0%}（旧评审器：Haiku 36%、Sonnet 31%、一致 69%）。报告 data/gen/pilot/report.md", ""]
            go = go or m["ok"]
            say(f"试跑重评：Sonnet 合格 {m['sonnet_pass']:.0%}，一致 {m['agree']:.0%} → {'评审器可用，开始评主数据' if go else '评审器还不够准，先不评主数据'}")
        else:
            go = True
        if go:
            done = judge_until_done(a.name, fresh=False, hours=10)
            run(f"report_{a.name}.log", "agent.gen.report", "--name", a.name)
            summary += ["## 主数据评审", ("全部收回。" if done else "没收齐，见 judge_main.log。") + f"报告 data/gen/{a.name}/report.md", ""]
        else:
            summary += ["## 主数据评审", f"没有评：新评审器在试跑上还不够准（要求 Sonnet 合格 ≥ {GATE_PASS:.0%}、一致 ≥ {GATE_AGREE:.0%}）。",
                        "生成的数据都保存着；调好评审后运行：python -m agent.gen.judge --name main --wait 120", ""]
    except Exception as e:
        import traceback
        summary += ["## 出错", "```", traceback.format_exc()[-3000:], "```"]
        say(f"出错：{type(e).__name__}: {e}")
    finally:
        keep_awake(False)
        summary.append(f"总用时 {(time.time() - t0) / 3600:.1f} 小时。")
        (OUT / "summary.md").write_text("\n".join(summary), encoding="utf-8")
        say("全部结束。结论在 data/gen/overnight/summary.md")


if __name__ == "__main__":
    main()
