"""把训练和评测的指标画成图（在云端跑，图存到 data/plots/，下载到本地看）。
  python -m agent.plot_training --ckpt /root/autodl-tmp/ckpt
读的东西：
- 每个训练目录里的 trainer_state.json（新训练的在目录根上；旧的在最后一个 checkpoint-*/ 里）：
  训练 loss、学习率、梯度范数；新训练的还有 token 准确率、验证集 loss / 准确率
- DPO 目录里的 log.jsonl：偏好准确率、margin、loss；GRPO 目录里的 log.jsonl：平均奖励、KL、无效组
- data/eval/summary.jsonl + 每题分数：评测分数和 95% 区间
画出来的图：
  sft_loss.png        各组 SFT 的训练 loss 曲线（按实验分组画几个小图）
  sft_dynamics.png    学习率曲线、梯度范数
  sft_acc.png         训练 / 验证 token 准确率、验证 loss（有验证集的训练才有）
  eval_scores.png     各模型在开发集三种题型上的分数 + 95% 区间
  dpo.png / grpo.png  有 DPO / GRPO 记录时才画"""
import argparse, json
from pathlib import Path

# 实验分组：目录名 → 图例里的名字。没列出来的目录归到“其它”
HYPER = "Hyper-parameters (Qwen2.5-1.5B, 947 rows)"
GROUPS = {
    "Training seed & data (Qwen2.5-1.5B, default config)": {"sft": "947 rows, seed 42", "sft_s7": "947 rows, seed 7",
                                                            "sft_d902": "902 rows (no hard 45), seed 42"},
    HYPER: {"sft": "default (lr 2e-4, 2 ep, r16)", "lr1e4": "lr 1e-4", "lr4e4": "lr 4e-4", "r64": "rank 64",
            "neft": "NEFTune 5", "ep1": "1 epoch", "ep3": "3 epochs", "dora": "DoRA"},
    "Data size (Qwen2.5-1.5B)": {"n100": "100 rows", "n200": "200 rows", "n450": "450 rows", "sft": "947 rows"},
    "Base model & method": {"sft05": "Qwen2.5-0.5B LoRA", "full05": "Qwen2.5-0.5B full FT (lr 2e-5)",
                            "sft": "Qwen2.5-1.5B LoRA", "q3sft": "Qwen3-1.7B LoRA"},
    "Final": {"combo": "final (best config + best data)"},
}
# 参考配色（已验证色盲可分的 8 色，按固定顺序分配，不循环）
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def find_state(d):
    """新训练：<目录>/trainer_state.json；旧训练：最后一个 checkpoint-*/trainer_state.json（里面有全部历史）。"""
    p = d / "trainer_state.json"
    if p.exists():
        return p
    cks = sorted(d.glob("checkpoint-*/trainer_state.json"), key=lambda q: int(q.parent.name.split("-")[1]))
    return cks[-1] if cks else None


def load_runs(ckpt, accum):
    runs = {}
    for d in sorted(Path(ckpt).iterdir()):
        if not d.is_dir():
            continue
        p = find_state(d)
        if not p:
            continue
        hist = json.load(open(p, encoding="utf-8"))["log_history"]
        tr = [h for h in hist if "loss" in h]
        for h in tr:   # 旧训练没有 loss_mb：transformers 5 打印的是 accum 条样本的 loss 之和，除回去
            h["loss_true"] = h.get("loss_mb", h["loss"] / accum)
        runs[d.name] = {"train": tr, "val": [h for h in hist if "val_loss" in h]}
    return runs


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)


def ema(xs, k=0.6):
    out, m = [], None
    for x in xs:
        m = x if m is None else k * m + (1 - k) * x
        out.append(m)
    return out


def group_runs(runs):
    used, groups = set(), []
    for title, members in GROUPS.items():
        g = [(d, lab) for d, lab in members.items() if d in runs]
        if g:
            groups.append((title, g))
            used |= {d for d, _ in g}
    other = [(d, d) for d in runs if d not in used and runs[d]["train"]]
    if other:
        groups.append(("Other runs", other[:8]))
    return groups


def plot_loss(plt, runs, out):
    groups = group_runs(runs)
    if not groups:
        return
    fig, axes = plt.subplots(len(groups), 1, figsize=(9, 3.6 * len(groups)), squeeze=False)
    for ax, (title, members) in zip(axes[:, 0], groups):
        for i, (d, lab) in enumerate(members):
            tr = runs[d]["train"]
            x = [h.get("epoch", 0) for h in tr]
            y = [h["loss_true"] for h in tr]
            ax.plot(x, y, color=COLORS[i], alpha=0.18, linewidth=1)            # 原始值（浅）
            ax.plot(x, ema(y), color=COLORS[i], linewidth=2, label=f"{lab}  (end {ema(y)[-1]:.3f})")   # 平滑后（深）
        style(ax, title, "epoch", "train loss (per sample)")
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("SFT training loss  (faint = raw, bold = smoothed)", x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out / "sft_loss.png", dpi=160)
    plt.close(fig)


def plot_dynamics(plt, runs, out):
    members = [(d, lab) for d, lab in GROUPS[HYPER].items() if d in runs] or \
              [(d, d) for d in list(runs)[:8]]
    if not members:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    for i, (d, lab) in enumerate(members):
        tr = runs[d]["train"]
        x = [h.get("epoch", 0) for h in tr]
        if any("learning_rate" in h for h in tr):
            a1.plot(x, [h.get("learning_rate", 0) for h in tr], color=COLORS[i], linewidth=2, label=lab)
        if any("grad_norm" in h for h in tr):
            a2.plot(x, ema([h.get("grad_norm", 0) for h in tr]), color=COLORS[i], linewidth=2, label=lab)
    style(a1, "Learning rate (warm-up 5% + cosine decay)", "epoch", "learning rate")
    style(a2, "Gradient norm (smoothed)", "epoch", "grad norm")
    a1.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "sft_dynamics.png", dpi=160)
    plt.close(fig)


def plot_acc(plt, runs, out):
    has = lambda d: any("token_acc" in h for h in runs[d]["train"]) or runs[d]["val"]
    have = [d for d in GROUPS[HYPER] if d in runs and has(d)] or [d for d in runs if has(d)]
    if not have:
        print("  （还没有带准确率 / 验证集记录的训练：用 --val-frac 0.05 重新训练后才有 sft_acc.png）")
        return
    have = have[:8]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    for i, d in enumerate(have):
        tr, va = runs[d]["train"], runs[d]["val"]
        t = [h for h in tr if "token_acc" in h]
        if t:
            a1.plot([h.get("epoch", 0) for h in t], ema([h["token_acc"] for h in t]), color=COLORS[i], linewidth=1.5, alpha=0.5)
        if va:
            a1.plot([h.get("epoch", 0) for h in va], [h["val_token_acc"] for h in va], color=COLORS[i], linewidth=2.2,
                    marker="o", markersize=4, label=d)
            a2.plot([h.get("epoch", 0) for h in t], ema([h["loss_true"] for h in t]) if t else [], color=COLORS[i], linewidth=1.5, alpha=0.5)
            a2.plot([h.get("epoch", 0) for h in va], [h["val_loss"] for h in va], color=COLORS[i], linewidth=2.2,
                    marker="o", markersize=4, label=d)
    style(a1, "Next-token accuracy on assistant turns", "epoch", "token accuracy")
    style(a2, "Train vs validation loss", "epoch", "loss")
    a1.text(0.01, 0.02, "faint = train, line with dots = validation", transform=a1.transAxes, fontsize=8, color=INK2)
    a2.text(0.01, 0.02, "validation rising while train falls = overfitting", transform=a2.transAxes, fontsize=8, color=INK2)
    a1.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "sft_acc.png", dpi=160)
    plt.close(fig)


def plot_eval(plt, out, split):
    from .stats import load, boot_ci
    from .report import NAMES, ORDER, tag
    p = Path("data/eval/summary.jsonl")
    if not p.exists():
        return
    last = {}
    for l in open(p, encoding="utf-8"):
        x = json.loads(l)
        if x["split"] == split:
            last[(tag(x["model"]), x["type"])] = x
    import re
    models = sorted({m for m, _ in last if not re.search(r"_e\d", m)}, key=lambda m: (ORDER.index(m.replace("+guard", "")) if m.replace("+guard", "") in ORDER else 99, m))
    types = [t for t in ("recommend", "howto", "mt") if any((m, t) in last for m in models)]
    if not models:
        return
    import matplotlib.ticker as mt
    fig, axes = plt.subplots(1, len(types), figsize=(5 * len(types), 0.42 * len(models) + 1.6), sharey=True, squeeze=False)
    labels = [m for m in models]
    for ax, t in zip(axes[0], types):
        for j, m in enumerate(models):
            x = last.get((m, t))
            if not x:
                continue
            rs = list(load(m, split, t).values())               # 重复评测过的：每题几遍取平均
            mean = sum(rs) / len(rs) if rs else x["mean"]
            lo, hi = boot_ci(rs) if rs else (mean, mean)
            col = COLORS[0] if "+guard" not in m else COLORS[2]
            ax.barh(j, mean, color=col, height=0.62)
            ax.errorbar(mean, j, xerr=[[max(0, mean - lo)], [max(0, hi - mean)]], fmt="none", ecolor=INK, elinewidth=1, capsize=2)
            ax.text(min(hi + 0.02, 1.02), j, f"{mean:.2f}" + (f"  ⚠{x['unsafe']}" if x.get("unsafe") else ""),
                    va="center", fontsize=7.5, color=INK)
        style(ax, t, "score (0–1)", "")
        ax.set_xlim(0, 1.15)
        ax.xaxis.set_major_locator(mt.MultipleLocator(0.25))
        ax.grid(axis="y", visible=False)
    axes[0][0].set_yticks(range(len(models)))
    axes[0][0].set_yticklabels(labels, fontsize=8)
    axes[0][0].invert_yaxis()
    fig.suptitle(f"Evaluation on {split} split  (bar = mean, whisker = 95% bootstrap CI, ⚠ = unsafe answers; green = +guard)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / f"eval_scores_{split}.png", dpi=160)
    plt.close(fig)


def plot_repeat(plt, out, split):
    """重复评测：每遍一个点（看噪声），竖线 = 几遍的平均，横线 = 95% 区间（三类平均那一栏）。"""
    p = Path(f"data/eval/repeat_{split}.json")
    if not p.exists():
        return
    R = json.load(open(p, encoding="utf-8"))
    models = [m for m in R["models"] if "overall" in R["models"][m]               # 只画重复评测过的（原版等只评了 1 遍）
              and len(R["models"][m].get("recommend", {}).get("runs", [])) > 1]
    if not models:
        return
    cols = list(("recommend", "howto", "mt")) + ["overall"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 0.55 * len(models) + 1.8), sharey=True)
    for ax, ty in zip(axes, cols):
        for j, m in enumerate(models):
            x = R["models"][m]
            if ty == "overall":
                o = x["overall"]
                ax.errorbar(o["mean"], j, xerr=[[o["mean"] - o["ci"][0]], [o["ci"][1] - o["mean"]]], fmt="o", color=COLORS[0],
                            ecolor=COLORS[0], elinewidth=2, capsize=3, markersize=7)
                ax.text(o["ci"][1] + 0.01, j, f"{o['mean']:.3f}" + ("  ← pick" if m == R["pick"] else ""), va="center", fontsize=8, color=INK)
            elif ty in x:
                ax.scatter(x[ty]["runs"], [j] * len(x[ty]["runs"]), s=36, color=COLORS[1], alpha=0.75, zorder=3,
                           edgecolors="white", linewidths=1)
                ax.plot([x[ty]["mean"]] * 2, [j - 0.3, j + 0.3], color=INK, linewidth=2)
                ax.text(max(x[ty]["runs"]) + 0.01, j, f"{x[ty]['mean']:.3f} ± {x[ty]['sd']:.3f}", va="center", fontsize=7.5, color=INK2)
        style(ax, ty if ty != "overall" else "mean of 3 types (95% CI)", "score", "")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(models)))
    axes[0].set_yticklabels(models, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle(f"Repeated evaluation on {split}  (orange dot = one run, black tick = mean of runs)   pick: {R['pick']}",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / f"repeat_{split}.png", dpi=160)
    plt.close(fig)


def plot_ckpt_curve(plt, out, split, ckpt="."):
    """任务得分随训练变化：评测名形如 vllm-d902_e1.5（d902 这次训练、第 1.5 轮的存档）。"""
    import re
    from .stats import load
    pat = re.compile(r"^vllm-(\w+?)_e(\d+(?:\.\d+)?)_" + split + r"_(recommend|howto|mt)(?:_r\d+)?\.jsonl$")
    pts = {}
    for p in Path("data/eval").glob(f"vllm-*_e*_{split}_*.jsonl"):
        mm = pat.match(p.name)
        if mm:
            pts.setdefault(mm.group(1), {}).setdefault(float(mm.group(2)), set()).add(mm.group(3))
    if not pts:
        return
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for i, (name, eps) in enumerate(sorted(pts.items())):
        tags = {e: f"vllm-{name}_e{e:.1f}" for e in eps}
        st = Path(ckpt) / name / "trainer_state.json"            # 最后一个点 = 训练好的模型本身（评了 3 遍）
        if st.exists() and load(f"vllm-{name}", split, "recommend"):
            tags[round(json.load(open(st))["epoch"] * 2) / 2] = f"vllm-{name}"
        xs = sorted(tags)
        per = {ty: [] for ty in ("recommend", "howto", "mt")}
        for e in xs:
            for ty in per:
                r = load(tags[e], split, ty)
                per[ty].append(sum(r.values()) / len(r) if r else float("nan"))
        avg = [sum(v) / 3 for v in zip(*per.values())]
        for ax, (ty, ys) in zip(axes, list(per.items()) + [("mean of 3 types", avg)]):
            ax.plot(xs, ys, color=COLORS[i], linewidth=2, marker="o", markersize=6, label=name)
            ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), textcoords="offset points", xytext=(6, 0), fontsize=8, color=INK)
    for ax, ty in zip(axes, ("recommend", "howto", "mt", "mean of 3 types")):
        style(ax, ty, "epoch (checkpoint)", "score")
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Task score vs training progress ({split})", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / f"score_vs_epoch_{split}.png", dpi=160)
    plt.close(fig)


def plot_data_size(plt, out, split):
    """数据量曲线：横轴 = 训练用的示范条数（留出 5% 验证集之后），纵轴 = 三类平均分。"""
    from .stats import load
    pts = []
    for name, n in (("base15", 0), ("n100", 95), ("n200", 190), ("n450", 428), ("sft", 900)):
        rs = [load(f"vllm-{name}", split, ty) for ty in ("recommend", "howto", "mt")]
        if all(rs):
            pts.append((n, sum(sum(r.values()) / len(r) for r in rs) / 3))
    if len(pts) < 3:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=COLORS[0], linewidth=2, marker="o", markersize=7)
    for x, y in pts:
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(6, -12), fontsize=9, color=INK)
    style(ax, "Score vs number of SFT demonstrations (Qwen2.5-1.5B)", "training demonstrations", "mean score of 3 types")
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out / f"data_size_{split}.png", dpi=160)
    plt.close(fig)


def plot_jsonl(plt, ckpt, out):
    for kind, keys in (("dpo", [("acc", "preference accuracy (chosen > rejected)"), ("margin", "reward margin"), ("loss", "DPO loss")]),
                       ("grpo", [("reward", "mean reward"), ("kl", "KL to reference"), ("zero_std_groups", "groups with no signal")])):
        logs = {}
        for p in Path(ckpt).glob("*/log.jsonl"):
            rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
            if rows and keys[0][0] in rows[0] and (kind == "dpo") == ("step" in rows[0]):
                logs[p.parent.name] = rows
        if not logs:
            continue
        fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
        xk = "step" if kind == "dpo" else "iter"
        for ax, (k, title) in zip(axes, keys):
            for i, (name, rows) in enumerate(list(logs.items())[:8]):
                r = [x for x in rows if x.get(k) is not None]
                ax.plot([x[xk] for x in r], ema([x[k] for x in r]), color=COLORS[i], linewidth=2, label=name)
                if kind == "grpo" and k == "reward":
                    for jt, ty in enumerate(("r_recommend", "r_howto", "r_mt")):
                        rr = [x for x in rows if ty in x]
                        if rr and len(logs) == 1:
                            ax.plot([x[xk] for x in rr], ema([x[ty] for x in rr]), color=COLORS[jt + 1], linewidth=1.2,
                                    alpha=0.8, label=ty[2:])
            style(ax, title, xk, "")
        axes[0].legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / f"{kind}.png", dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/root/autodl-tmp/ckpt", help="训练输出的总目录")
    ap.add_argument("--out", default="data/plots")
    ap.add_argument("--accum", type=int, default=8, help="旧训练日志里的 loss 要除以梯度累积步数")
    ap.add_argument("--split", default="dev")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(a.ckpt, a.accum)
    print(f"找到 {len(runs)} 个训练记录：{', '.join(runs)}")
    plot_loss(plt, runs, out)
    plot_dynamics(plt, runs, out)
    plot_acc(plt, runs, out)
    plot_eval(plt, out, a.split)
    plot_repeat(plt, out, a.split)
    plot_ckpt_curve(plt, out, a.split, a.ckpt)
    plot_data_size(plt, out, a.split)
    plot_jsonl(plt, a.ckpt, out)
    print(f"图已保存到 {out}/：" + "、".join(sorted(p.name for p in out.glob("*.png"))))


if __name__ == "__main__":
    main()
