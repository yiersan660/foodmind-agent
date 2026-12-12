"""DPO 开训前检查（服务器，约 15 分钟）：python -m agent.check_dpo --model <原版模型> --init <ckpt/s2-all> --data data/train/dpo2.jsonl
  ① 数据：多少对、训练 / 验证、太长被跳过的、长度分布
  ② 格式（只用分词器，不用显卡）：抽 30 对 ——
     · 提示词 + 好回答拼出来的全文，开头 == 答题时发给模型的提示词（答题时模型看到的 == 训练时看到的）
     · 要学的字全在提示词之后（历史回答、工具结果不学），而且这一轮模型写的字都在要学的范围里
  ③ 显卡：加载 s2-all（关掉 dropout）
     · 训练模式下算的分数 == 训练前（参考）的分数：开头的差距应该≈0（每个 token 平均差 < 0.001）
     · 最长的一对、要学的字最多的一对：完整算一遍损失 + 反向，量显存峰值
     · 训 16 对量速度 → 估全部时间（参考分数 + 2 个种子 × 2 轮 + 对照组 + 每次存档的验证）
     · 拿 4 对反复训 8 步（学习率调大，只为看方向）：损失应该下降、好坏差距应该变大
写 logs/dpo_check.md；全部通过时最后一行是“全部通过”（cloud/run_dpo.sh train 会看它）。"""
import argparse, json, random, statistics, time
from pathlib import Path


def fmt_check(tok, rows, enc, n=30, seed=0):
    """返回 (问题列表, 检查了几对)。"""
    from .train_sft import render
    bad, rng = [], random.Random(seed)
    idx = [i for i, e in enumerate(enc) if e is not None]
    for i in rng.sample(idx, min(n, len(idx))):
        r = rows[i]
        for side in ("chosen", "rejected"):
            e = enc[i][0 if side == "chosen" else 1]
            full = render(tok, r["prompt"] + r[side], r["tools"])
            head = render(tok, r["prompt"], r["tools"], add_generation_prompt=True)
            if not full.startswith(head):
                bad.append(f"{r['qid']} {side}：全文开头和答题时的提示词不一样")
                continue
            n_head = len(tok(head, add_special_tokens=False).input_ids)
            first = next(k for k, x in enumerate(e["labels"]) if x != -100)
            if first < n_head - 1:
                bad.append(f"{r['qid']} {side}：提示词里有字被当成要学的（第 {first} 个 token，提示词 {n_head} 个）")
            learned = tok.decode([x for x in e["labels"] if x != -100])
            for m in r[side]:
                if m["role"] == "assistant" and (m.get("content") or "").strip() and m["content"].strip()[:30] not in learned:
                    bad.append(f"{r['qid']} {side}：这一轮的回答没在要学的范围里：{m['content'][:30]}")
    return bad, min(n, len(idx))


def main(argv=None):
    from .train_dpo2 import load_rows, encode_rows, load_policy, seq_logp, pair_loss
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--data", default="data/train/dpo2.jsonl")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args(argv)
    L, ok = ["# DPO 开训前检查", "", f"数据：{a.data}", ""], True

    import torch
    import torch.nn.functional as F
    t0 = time.time()
    tok, model, causal = load_policy(a.model, a.init, torch)
    rows = load_rows(a.data)
    enc = encode_rows(tok, rows, a.max_len)
    good = [i for i, e in enumerate(enc) if e is not None]
    tr = [i for i in good if rows[i]["split"] == "train"]
    va = [i for i in good if rows[i]["split"] == "val"]
    ln = lambda i: len(enc[i][0]["input_ids"]) + len(enc[i][1]["input_ids"])
    lab = lambda i: sum(x != -100 for x in enc[i][0]["labels"]) + sum(x != -100 for x in enc[i][1]["labels"])
    toks = sorted(ln(i) for i in good)
    L += ["## ① 数据", "", f"- {len(rows)} 对：训练 {len(tr)}，验证 {len(va)}，太长跳过 {len(rows) - len(good)}",
          f"- 每对（好 + 差）token：中位 {statistics.median(toks):.0f}，90% {toks[int(0.9 * len(toks))]}，最长 {toks[-1]}；"
          f"要学的 token 中位 {statistics.median(lab(i) for i in good):.0f}", ""]
    if len(tr) < 300:
        ok = False
        L.append("- ❌ 训练配对太少（< 300）")

    bad, n = fmt_check(tok, rows, enc)
    L += ["## ② 格式", "", f"- 抽 {n} 对（好、差各查）：{'✅ 都对' if not bad else '❌ ' + str(len(bad)) + ' 处问题'}"] + [f"  - {b}" for b in bad[:10]] + [""]
    ok &= not bad

    # ③ 显卡
    class A:                                                       # pair_loss 要的参数
        mode, beta, sft_alpha = "dpo", 0.1, 0.2
    L += ["## ③ 显卡", ""]
    rng = random.Random(0)
    probe = rng.sample(tr, min(3, len(tr)))
    model.eval()
    with torch.no_grad():
        refs = {i: [float(seq_logp(causal, enc[i][0], torch)[0]), float(seq_logp(causal, enc[i][1], torch)[0])] for i in probe}
    model.train()
    diffs = []
    with torch.no_grad():
        for i in probe:
            for s in (0, 1):
                lp, n_t = seq_logp(causal, enc[i][s], torch)
                diffs.append(abs(float(lp) - refs[i][s]) / max(1, n_t))
    d_ok = max(diffs) < 1e-3
    ok &= d_ok
    L.append(f"- 开头的差距（训练模式 vs 参考，每 token 平均）：最大 {max(diffs):.2e} {'✅' if d_ok else '❌（dropout 没关掉？）'}")

    torch.cuda.reset_peak_memory_stats()
    worst = list(dict.fromkeys([max(good, key=ln), max(good, key=lab)]))
    with torch.no_grad():
        for i in worst:
            if i not in refs:
                refs[i] = [float(seq_logp(causal, enc[i][0], torch)[0]), float(seq_logp(causal, enc[i][1], torch)[0])]
    for i in worst:
        loss, _ = pair_loss(causal, enc[i], refs[i], A, torch, F)
        loss.backward()
        model.zero_grad(set_to_none=True)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    cap = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    m_ok = peak < 0.9 * cap
    ok &= m_ok
    L.append(f"- 显存峰值（最长 {ln(worst[0])} token 的一对、要学的最多的一对）：{peak:.1f} / {cap:.0f} GB {'✅' if m_ok else '❌'}")

    # 速度：参考分数（只前向）和训练（前向 + 反向）
    spd = rng.sample(tr, min(16, len(tr)))
    torch.cuda.synchronize(); t1 = time.time()
    model.eval()
    with torch.no_grad():
        for i in spd:
            refs[i] = [float(seq_logp(causal, enc[i][0], torch)[0]), float(seq_logp(causal, enc[i][1], torch)[0])]
    torch.cuda.synchronize(); fwd_tps = sum(ln(i) for i in spd) / (time.time() - t1)
    model.train()
    torch.cuda.synchronize(); t1 = time.time()
    for i in spd:
        loss, _ = pair_loss(causal, enc[i], refs[i], A, torch, F)
        loss.backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); trn_tps = sum(ln(i) for i in spd) / (time.time() - t1)
    all_t, tr_t, va_t = sum(ln(i) for i in good), sum(ln(i) for i in tr), sum(ln(i) for i in va)
    h_ref = all_t / fwd_tps / 3600
    h_ep = tr_t / trn_tps / 3600
    h_val = va_t / fwd_tps / 3600 * (2 * a.epochs + 1)              # 每次存档 + 训练前各验证一次
    h_sft = tr_t / 2 / trn_tps / 3600 + tr_t / 2 / fwd_tps / 3600    # 对照组：好回答前向 + 反向，差回答只前向（记录用）
    total = h_ref + a.seeds * (a.epochs * h_ep + h_val) + a.epochs * h_sft + h_val
    L += [f"- 速度：只前向 {fwd_tps:.0f} token/秒，训练 {trn_tps:.0f} token/秒",
          f"- 估计时间：参考分数 {h_ref * 60:.0f} 分钟（只算一次）；DPO 每轮 {h_ep * 60:.0f} 分钟 × {a.epochs} 轮 × {a.seeds} 个种子；"
          f"对照组每轮 {h_sft * 60:.0f} 分钟 × {a.epochs} 轮；验证共约 {h_val * 60 * (a.seeds + 1):.0f} 分钟 → **合计约 {total:.1f} 小时**"]

    # 方向：拿 4 对反复训 8 步，损失应该下降
    few = rng.sample(tr, min(4, len(tr)))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

    def run_few():
        tot, mg = 0.0, 0.0
        for i in few:
            loss, s = pair_loss(causal, enc[i], refs.get(i) or [0, 0], A, torch, F)
            loss.backward()
            tot, mg = tot + s["loss"], mg + s["margin"]
        return tot / len(few), mg / len(few)
    model.eval()
    with torch.no_grad():
        for i in few:
            refs[i] = [float(seq_logp(causal, enc[i][0], torch)[0]), float(seq_logp(causal, enc[i][1], torch)[0])]
    model.train()
    hist = []
    for _ in range(8):
        hist.append(run_few())
        opt.step(); opt.zero_grad(set_to_none=True)
    l_ok = hist[-1][0] < hist[0][0] and hist[-1][1] > hist[0][1]
    ok &= l_ok
    L.append(f"- 拿 4 对反复训 8 步：损失 {hist[0][0]:.3f} → {hist[-1][0]:.3f}，好坏差距 {hist[0][1]:.2f} → {hist[-1][1]:.2f} {'✅' if l_ok else '❌'}")
    L += ["", f"检查用时 {(time.time() - t0) / 60:.1f} 分钟", "", "全部通过" if ok else "有没通过的项，先别训"]
    Path("logs").mkdir(exist_ok=True)
    Path("logs/dpo_check.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
