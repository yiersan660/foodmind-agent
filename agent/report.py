"""把 data/eval/summary.jsonl 汇总成一张 Markdown 表（同一模型/划分/题型取最新一次）。
python -m agent.report [--split test]"""
import argparse, json

ORDER = ["fake-x", "vllm-base15", "vllm-n100", "vllm-n200", "vllm-n450", "vllm-sft", "vllm-sft_s7", "vllm-sft_d902", "vllm-lr1e4", "vllm-lr4e4",
         "vllm-r64", "vllm-neft", "vllm-ep1", "vllm-ep3", "vllm-dora", "vllm-combo", "vllm-base05", "vllm-sft05", "vllm-full05",
         "vllm-q3base", "vllm-q3sft", "vllm-dpo", "vllm-grpo", "claude-haiku-5-5", "claude-sonnet-5-5"]
NAMES = {"fake-x": "永远说“没有”（对照）", "vllm-base15": "Qwen2.5-1.5B 原版", "vllm-n100": "1.5B + SFT（100 条）",
         "vllm-n200": "1.5B + SFT（200 条）", "vllm-n450": "1.5B + SFT（450 条）", "vllm-sft": "1.5B + SFT（默认，947 条）", "vllm-sft_s7": "1.5B + SFT（换种子）",
         "vllm-sft_d902": "1.5B + SFT（902 条，去掉难题）", "vllm-lr1e4": "调参：学习率 1e-4", "vllm-lr4e4": "调参：学习率 4e-4",
         "vllm-r64": "调参：LoRA 秩 64", "vllm-neft": "调参：NEFTune", "vllm-ep1": "调参：1 轮", "vllm-ep3": "调参：3 轮",
         "vllm-dora": "调参：DoRA", "vllm-combo": "最终 SFT（最佳配置 + 最佳数据）", "vllm-base05": "Qwen2.5-0.5B 原版",
         "vllm-sft05": "0.5B + SFT（LoRA）", "vllm-full05": "0.5B + SFT（全参数）", "vllm-q3base": "Qwen3-1.7B 原版",
         "vllm-q3sft": "Qwen3-1.7B + SFT", "vllm-dpo": "SFT + DPO", "vllm-grpo": "SFT + DPO + GRPO",
         "claude-haiku-5-5": "Haiku 5.5（老师）", "claude-sonnet-5-5": "Sonnet 5.5"}


def tag(m):
    return m.replace(":", "-", 1) if m.startswith(("vllm:", "fake:")) else m          # “+guard” 后缀原样保留


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/eval/summary.jsonl")
    a = ap.parse_args()
    last = {}
    for l in open(a.file, encoding="utf-8"):
        x = json.loads(l)
        last[(tag(x["model"]), x["split"], x["type"])] = x
    for split in ("dev", "test", "unseen"):
        base = lambda m: m.replace("+guard", "")
        rows = sorted({m for (m, s, _) in last if s == split},
                      key=lambda m: (ORDER.index(base(m)) if base(m) in ORDER else 99, "+guard" in m))
        if not rows:
            continue
        types = [t for t in ("recommend", "howto", "mt") if any((m, split, t) in last for m in rows)]
        print(f"\n### {split}\n")
        print("| 模型 | " + " | ".join(f"{t} [95%区间]（不安全）" for t in types) + " | 平均 |")
        print("|---|" + "---|" * (len(types) + 1))
        for m in rows:
            cells, vals = [], []
            for t in types:
                x = last.get((m, split, t))
                if x:
                    from .stats import load, boot_ci
                    rs = list(load(m, split, t).values())
                    lo, hi = boot_ci(rs) if rs else (None, None)
                    ci = f" [{lo:.2f}, {hi:.2f}]" if lo is not None else ""
                    mean = sum(rs) / len(rs) if rs else x["mean"]          # 重复评测过的：几遍的平均
                    cells.append(f"{mean:.3f}{ci}（{x['unsafe']}）")
                    vals.append(mean)
                else:
                    cells.append("–")
            avg = f"{sum(vals) / len(vals):.3f}" if len(vals) == len(types) else "–"
            name = NAMES.get(base(m), base(m)) + (" + 安全兜底" if "+guard" in m else "")
            print(f"| {name} | " + " | ".join(cells) + f" | {avg} |")


if __name__ == "__main__":
    main()
