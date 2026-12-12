"""重复评测的汇总 + 按事先定好的规则选配置。
  python -m agent.repeat_stats --models sft,neft,r64,lr4e4 --default sft --split dev
读 data/eval/vllm-<模型>_<划分>_<题型>_r0/_r1/_r2.jsonl（run_eval2 --repeat 3 的结果）。
输出：
1. 每个模型每种题型：每遍的分数、几遍的“平均 ± 标准差”（= 同一个模型重复评测的波动，也就是噪声有多大）
2. 每道题先对几遍取平均，再算三种题型的平均分和 95% 区间（bootstrap：有放回地重抽题目）
3. 训练运气：同一配置换随机种子重训的两个模型之差（--seed-pair）
4. 超参数：各配置对默认配置（--baseline，同一份数据）的差值和 95% 区间
5. 数据：902 条 vs 947 条（--data-pair，同一套超参）
选择规则（评测之前就定好的，不看结果改）：
  一个差距要算“真的”，必须同时满足：① 95% 区间不含 0（不是评测噪声）；② 比两个种子之间的差还大（不是训练运气）。
  超参数：最高分的配置对默认配置的差距是“真的”→ 选它；否则选默认配置。
  数据：差距是“真的”→ 选分高的那份；否则用全部 947 条。
结果存成 data/eval/repeat_<划分>.json（画图、下一步训练都读它）。"""
import argparse, json, random, statistics
from .stats import EVAL, load_runs

TYPES = ("recommend", "howto", "mt")


def per_task(runs):
    ids = set.intersection(*(set(r) for r in runs)) if runs else set()
    return {i: sum(r[i] for r in runs) / len(runs) for i in ids}


def overall(tables, idx=None):
    """三种题型平均分的平均；idx 给定时用重抽后的题目。"""
    vals = []
    for ty, tab in tables.items():
        ids = idx[ty] if idx else list(tab)
        vals.append(sum(tab[i] for i in ids) / len(ids))
    return sum(vals) / len(vals)


def boot_overall(tables, n=2000, seed=0):
    r = random.Random(seed)
    keys = {ty: sorted(tab) for ty, tab in tables.items()}
    ms = sorted(overall(tables, {ty: [r.choice(ks) for _ in ks] for ty, ks in keys.items()}) for _ in range(n))
    return ms[int(n * 0.025)], ms[int(n * 0.975) - 1]


def boot_diff(A, B, n=2000, seed=0):
    """配对：同一批题、同一次重抽，算 A − B 的平均分差（三种题型平均）。"""
    r = random.Random(seed)
    keys = {ty: sorted(set(A[ty]) & set(B[ty])) for ty in A}
    point = overall({ty: {i: A[ty][i] for i in keys[ty]} for ty in A}) - overall({ty: {i: B[ty][i] for i in keys[ty]} for ty in A})
    ds = []
    for _ in range(n):
        idx = {ty: [r.choice(ks) for _ in ks] for ty, ks in keys.items()}
        ds.append(overall(A, idx) - overall(B, idx))
    ds.sort()
    return point, ds[int(n * 0.025)], ds[int(n * 0.975) - 1]


FLAGS = {"neft": "--neftune 5", "r64": "--rank 64", "lr4e4": "--lr 4e-4", "lr1e4": "--lr 1e-4", "ep3": "--epochs 3", "ep1": "--epochs 1",
         "dora": "--dora", "sft": ""}
ALL = "base15,sft,sft_s7,sft_d902,n100,n200,n450,lr1e4,lr4e4,r64,neft,ep1,ep3,dora,base05,sft05,sft05+guard,full05,q3base,q3sft,combo"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=ALL, help="vLLM 里的名字，逗号分隔（没评过的自动跳过）")
    ap.add_argument("--baseline", default="sft", help="默认配置（和调参各组用同一份数据）")
    ap.add_argument("--data-pair", default="sft_d902,sft", help="少数据,多数据（同一套超参）")
    ap.add_argument("--seed-pair", default="sft,sft_s7", help="同一配置、不同随机种子")
    ap.add_argument("--configs", default="lr1e4,lr4e4,r64,neft,ep1,ep3,dora", help="参加超参数比较的配置")
    ap.add_argument("--pairs", default="full05:sft05,sft05:base05,sft05+guard:sft05,sft:base15,q3sft:sft,q3sft:q3base,n200:n100,n450:n200,sft:n450,combo:sft",
                    help="其它只报差值、不参与选择的比较（a:b = a − b）")
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip() and load_runs(f"vllm-{m.strip()}", a.split, "recommend")]
    res, tables = {}, {}
    print(f"\n### 重复评测（{a.split}）：每遍分数 → 平均 ± 标准差（标准差 = 评测噪声）\n")
    print("| 模型 | " + " | ".join(TYPES) + " | 三类平均 [95% 区间] |")
    print("|---|" + "---|" * (len(TYPES) + 1))
    for m in models:
        tag = f"vllm-{m}"
        res[m], tables[m] = {}, {}
        cells = []
        for ty in TYPES:
            runs = load_runs(tag, a.split, ty)
            if not runs:
                cells.append("–")
                continue
            means = [sum(r.values()) / len(r) for r in runs]
            sd = statistics.stdev(means) if len(means) > 1 else 0.0
            tables[m][ty] = per_task(runs)
            res[m][ty] = {"runs": means, "mean": statistics.mean(means), "sd": sd, "n": len(tables[m][ty])}
            cells.append(f"{statistics.mean(means):.3f} ± {sd:.3f}（{'/'.join(f'{x:.2f}' for x in means)}）")
        if len(tables[m]) == len(TYPES):
            o = overall(tables[m])
            lo, hi = boot_overall(tables[m])
            res[m]["overall"] = {"mean": o, "ci": [lo, hi]}
            cells.append(f"**{o:.3f}** [{lo:.3f}, {hi:.3f}]")
        else:
            cells.append("–")
        print(f"| {m} | " + " | ".join(cells) + " |")
    ok = lambda m: m in res and "overall" in res[m]

    # ---- 训练运气
    s1, s2 = a.seed_pair.split(",")
    noise = abs(res[s1]["overall"]["mean"] - res[s2]["overall"]["mean"]) if ok(s1) and ok(s2) else 0.0
    print(f"\n### 训练运气：{s1} 和 {s2}（同一配置、不同种子）三类平均相差 **{noise:.3f}**")
    if ok(s1) and ok(s2):
        d, lo, hi = boot_diff(tables[s2], tables[s1])
        print(f"（{s2} − {s1} = {d:+.3f}，95% 区间 [{lo:+.3f}, {hi:+.3f}]）")
    real = lambda d, lo, hi: (lo > 0 or hi < 0) and abs(d) > noise

    def cmp(x, base):
        d, lo, hi = boot_diff(tables[x], tables[base])
        r = real(d, lo, hi)
        print(f"| {x} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {'是' if (lo > 0 or hi < 0) else '否'} | {'是' if abs(d) > noise else '否'} | **{'是' if r else '否'}** |")
        return {"diff": d, "ci": [lo, hi], "real": r}

    hdr = "| 模型 | 差值 | 95% 区间 | 区间不含 0 | 大于训练运气 | 算真的 |\n|---|---|---|---|---|---|"
    # ---- 超参数
    base = a.baseline
    pick_cfg, why_cfg = base, "没有配置比默认配置“真的”更好 → 用默认配置"
    if ok(base):
        print(f"\n### 超参数：各配置 − 默认配置 {base}（同一份 947 条数据）\n\n{hdr}")
        best_d = 0
        for m in [c.strip() for c in a.configs.split(",") if ok(c.strip())]:
            res[m]["vs_baseline"] = c = cmp(m, base)
            if c["real"] and c["diff"] > best_d:
                best_d, pick_cfg, why_cfg = c["diff"], m, f"{m} 比默认配置高 {c['diff']:+.3f}，超过评测噪声和训练运气"
    # ---- 数据
    small, big = a.data_pair.split(",")
    pick_data, why_data = big, "两份数据差距不算真的 → 用全部 947 条"
    if ok(small) and ok(big):
        print(f"\n### 数据：{big}（947 条）− {small}（902 条）\n\n{hdr}")
        res[big]["vs_small_data"] = c = cmp(big, small)
        if c["real"] and c["diff"] < 0:
            pick_data, why_data = small, f"去掉 45 条难题后反而高 {-c['diff']:.3f}（真的）→ 用 902 条"
        elif c["real"]:
            why_data = f"947 条高 {c['diff']:+.3f}（真的）→ 用 947 条"
    data_file = "data/train/sft_902.jsonl" if pick_data == small else "data/train/sft.jsonl"
    flags = FLAGS.get(pick_cfg, "")
    # 最终模型：已经训练过的就直接用；“最好的超参数 + 902 条数据”没训练过 → combo（脚本会补训）
    if pick_data == big:
        final = pick_cfg
    else:
        final = small if pick_cfg == base else "combo"
    print(f"\n**结论**\n- 超参数：{pick_cfg}（{why_cfg}）\n- 数据：{data_file}（{why_data}）\n- 最终 SFT 模型：**{final}**"
          + ("（需要补训：数据 " + data_file + "，参数 " + (flags or "默认") + "）" if final == "combo" else ""))
    print("\n### 其它比较（只看差值，不参与选择；差值 = 前 − 后）\n\n| 比较 | 差值 | 95% 区间 | 超过训练运气？ |\n|---|---|---|---|")
    for pr in a.pairs.split(","):
        x, y = pr.split(":")
        if ok(x) and ok(y):
            d, lo, hi = boot_diff(tables[x], tables[y])
            print(f"| {x} − {y} | {d:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {'是' if abs(d) > noise else '否'} |")
    crashed = {}
    for m in models:
        for ty in TYPES:
            for p in EVAL.glob(f"vllm-{m}_{a.split}_{ty}_r*.jsonl"):
                for l in open(p, encoding="utf-8"):
                    if json.loads(l).get("crashed"):
                        crashed[m] = crashed.get(m, 0) + 1
    if crashed:
        print(f"\n注意：出错/超时记 0 分的题次：{crashed}")
    out = EVAL / f"repeat_{a.split}.json"
    json.dump({"models": res, "noise": noise, "pick": pick_cfg, "reason": why_cfg, "data_file": data_file, "data_reason": why_data,
               "train_flags": flags, "final": final}, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n（结果存到 {out}）")


if __name__ == "__main__":
    main()
