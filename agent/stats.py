"""统计小工具：bootstrap 置信区间、配对比较（符号检验 + 差值的 bootstrap 区间）。不依赖 numpy/scipy。"""
import json, math, random
from pathlib import Path

EVAL = Path("data/eval")


def boot_ci(xs, n=2000, seed=0, alpha=0.05):
    """均值的 95% 置信区间：有放回地重抽 n 次题目，看均值的 2.5% 和 97.5% 分位。"""
    if not xs:
        return (None, None)
    r = random.Random(seed)
    ms = sorted(sum(r.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return ms[int(n * alpha / 2)], ms[int(n * (1 - alpha / 2)) - 1]


def sign_test(wins, losses):
    """双侧符号检验 p 值：只看“谁赢了”，平局不算。"""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load_runs(tag, split, ty):
    """每遍的逐题分数：[{题号: 分数}, …]。重复评测（--repeat）的文件名带 _r0/_r1/…；没有重复的就只有一遍。"""
    reps = sorted(EVAL.glob(f"{tag}_{split}_{ty}_r[0-9]*.jsonl"), key=lambda q: int(q.stem.rsplit("_r", 1)[1]))
    ps = reps or [EVAL / f"{tag}_{split}_{ty}.jsonl"]
    return [{json.loads(l)["task_id"]: json.loads(l)["reward"] for l in open(p, encoding="utf-8")} for p in ps if p.exists()]


def load(tag, split, ty):
    """逐题分数；重复评测过的，取每道题几遍的平均（单题的随机波动被平均掉一部分）。"""
    runs = load_runs(tag, split, ty)
    if not runs:
        return {}
    ids = set.intersection(*(set(r) for r in runs))
    return {i: sum(r[i] for r in runs) / len(runs) for i in ids}


def compare(a, b, split, types=("recommend", "howto", "mt")):
    """b 相对 a：每个题型的胜/负/平、符号检验 p、平均分差及其 95% 区间。"""
    out = []
    for ty in types:
        A, B = load(a, split, ty), load(b, split, ty)
        ids = sorted(set(A) & set(B))
        if not ids:
            continue
        d = [B[i] - A[i] for i in ids]
        w, l = sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d)
        lo, hi = boot_ci(d)
        out.append({"type": ty, "n": len(ids), "a": sum(A[i] for i in ids) / len(ids), "b": sum(B[i] for i in ids) / len(ids),
                    "diff": sum(d) / len(d), "ci": (lo, hi), "wins": w, "losses": l, "p": sign_test(w, l)})
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="两个模型逐题配对比较：python -m agent.stats vllm-sft vllm-dpo --split dev")
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--split", default="dev")
    x = ap.parse_args()
    print(f"{x.b}  相对  {x.a}（{x.split}）")
    print(f"{'题型':10s}{'题数':>5s}{'A':>7s}{'B':>7s}{'差值':>8s}{'95%区间':>18s}{'好/差':>8s}{'p':>8s}")
    for r in compare(x.a, x.b, x.split):
        print(f"{r['type']:10s}{r['n']:5d}{r['a']:7.3f}{r['b']:7.3f}{r['diff']:+8.3f}   [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
              f"{r['wins']:>4d}/{r['losses']:<3d}{r['p']:8.3f}")
