"""P0 数据划分：训练 / 验证 / 测试 / “没见过的食材”测试，互不重叠。
为什么要这样分：
- 测试集（原来的 100 题，seed=0）只在最后考一次；挑“训练几轮、哪个版本好”用验证集。用测试集挑 = 偷看考卷，分数虚高。
- “没见过的食材”测试集：随机留出一批食材（H），训练题里一次都不出现，只在这个测试集里出现。
  它回答的问题是：模型学会的是“用工具的方法”，还是“背下了某些食材对应哪些菜”。
- 所有划分都由固定的随机种子决定，任何时候重跑结果都一样。
不改 verifier.py（改了会让规则指纹变化、之前的评测结果没法比）：这里只在出题结果上做过滤。"""
import random
from . import verifier

H_SEED, H_FRAC = 7, 0.10          # 留出 10% 的出题食材
TEST_SEED = 0                     # 原测试集
TRAIN_SEEDS = range(101, 200)     # 训练题（make_sft_data 用的就是这一段）
DEV_SEEDS = range(2000, 2050)
DEV_MT_SEEDS = range(2050, 2150)  # 只给“多轮”验证题当底子（原验证集里带过敏/忌口的题只有 39 道，不够 80）
UNSEEN_SEEDS = range(1000, 1100)


def task_key(t):
    c = t.get("constraints") or t
    pick = lambda k: tuple(sorted(c.get(k) or t.get(k) or []))
    return (pick("include"), pick("allergens"), pick("diets"))


def ingredient_pool(kb, tools, seeds=TRAIN_SEEDS[:5]):
    """出题器会用到的食材（从几批题里收集）。"""
    pool = set()
    for s in seeds:
        for t in verifier.make_tasks(kb, tools, n=300, seed=s):
            pool |= set(t["include"])
    return sorted(pool)


def heldout_ingredients(kb, tools):
    pool = ingredient_pool(kb, tools)
    k = max(10, int(len(pool) * H_FRAC))
    return set(random.Random(H_SEED).sample(pool, k))


def _collect(kb, tools, seeds, n, keep, seen, prefix):
    out = []
    for s in seeds:
        for t in verifier.make_tasks(kb, tools, n=300, seed=s):
            k = task_key(t)
            if k in seen or not keep(t):
                continue
            seen.add(k)
            out.append(dict(t, id=f"{prefix}{s}_{t['id']}"))
            if len(out) >= n:
                return out
    return out


def balance(tasks, n, unsolvable_frac=0.15):
    """取 n 题，无解题约占 15%（和测试集一致）。"""
    un = [t for t in tasks if not t["solvable"]][:max(1, round(n * unsolvable_frac))]
    so = [t for t in tasks if t["solvable"]][:n - len(un)]
    return so + un


def make_splits(kb, tools, n_train=500, n_dev=50, n_unseen=60):
    """返回 {train, dev, test, unseen, H}。train 和 make_sft_data.train_tasks 用同样的种子和编号，只是去掉了含 H 的题。"""
    H = heldout_ingredients(kb, tools)
    test = verifier.pick_subset(verifier.make_tasks(kb, tools, n=300, seed=TEST_SEED), 100)
    seen = {task_key(t) for t in verifier.make_tasks(kb, tools, n=300, seed=TEST_SEED)}
    no_h = lambda t: not (set(t["include"]) & H)
    has_h = lambda t: bool(set(t["include"]) & H)
    train = _collect(kb, tools, TRAIN_SEEDS, n_train, no_h, seen, "tr")
    dev = balance(_collect(kb, tools, DEV_SEEDS, n_dev * 3, no_h, seen, "dv"), n_dev)
    unseen = balance(_collect(kb, tools, UNSEEN_SEEDS, n_unseen * 3, has_h, seen, "us"), n_unseen)
    return {"train": train, "dev": dev, "test": test, "unseen": unseen, "H": H}


def extra_dev_mt(kb, tools, sp, n=60):
    """多轮验证题的额外底子：新种子出的、带过敏/忌口的题，不含留出食材，和所有已有划分都不重叠。"""
    seen = {task_key(t) for k in ("train", "dev", "test", "unseen") for t in sp[k]}
    seen |= {task_key(t) for t in verifier.make_tasks(kb, tools, n=300, seed=TEST_SEED)}
    keep = lambda t: not (set(t["include"]) & set(sp["H"])) and bool(t["allergens"] or t["diets"])
    return _collect(kb, tools, DEV_MT_SEEDS, n, keep, seen, "dm")


SPLITS_PATH = "data/train/splits.json"


def load_or_make(kb, tools, path=SPLITS_PATH):
    """划分算一次约 2 分钟，算完存成文件；之后（包括云端）直接读，保证到哪里都是同一份划分。"""
    import json
    from pathlib import Path
    p = Path(path)
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        d["H"] = set(d["H"])
        if "dev_mt" not in d:                                  # 老的划分文件：补上多轮验证题的底子，写回文件（原有划分一字不改）
            d["dev_mt"] = extra_dev_mt(kb, tools, d)
            check_disjoint(d)
            p.write_text(json.dumps(dict(d, H=sorted(d["H"])), ensure_ascii=False), encoding="utf-8")
        return d
    sp = make_splits(kb, tools)
    sp["dev_mt"] = extra_dev_mt(kb, tools, sp)
    check_disjoint(sp)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(sp, H=sorted(sp["H"])), ensure_ascii=False), encoding="utf-8")
    return sp


def check_disjoint(sp):
    keys = {k: {task_key(t) for t in sp[k]} for k in ("train", "dev", "test", "unseen", "dev_mt") if k in sp}
    for a in keys:
        for b in keys:
            if a < b:
                assert not (keys[a] & keys[b]), (a, b)
    assert all(not (set(t["include"]) & set(sp["H"])) for t in sp["train"] + sp["dev"] + sp.get("dev_mt", []))
    assert all(set(t["include"]) & set(sp["H"]) for t in sp["unseen"])
    return True


if __name__ == "__main__":
    import sys
    from . import kb as K, tools as TL
    kb = K.load(sys.argv[1] if len(sys.argv) > 1 else "data/processed/kb_merged.jsonl")
    tools = TL.Tools(kb)
    sp = load_or_make(kb, tools)
    check_disjoint(sp)
    test_h = sum(bool(set(t["include"]) & sp["H"]) for t in sp["test"])
    print(f"留出食材 {len(sp['H'])} 个：{'、'.join(sorted(sp['H'])[:15])}…")
    for k in ("train", "dev", "test", "unseen"):
        print(f"  {k:7s} {len(sp[k]):4d} 题（无解 {sum(not t['solvable'] for t in sp[k])}）")
    print(f"  原测试集里含留出食材的题：{test_h}（报告时单独列出）")
