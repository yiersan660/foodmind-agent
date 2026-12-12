"""第二阶段 DPO：在 s2-all 的 LoRA 上接着训（不合并、不另加 LoRA）→ 训出来仍是“原版 Qwen + LoRA”，能和 s2-all、sft 挂在同一个推理服务里比较。
数据：agent/dpo_pairs.py 的 data/train/dpo2.jsonl（提示词 + 好 + 差；split = train / val，按整棵树分）。
  loss = -log σ( β · [ (logπ(好) - logπref(好)) - (logπ(差) - logπref(差)) ] ) + α · 好回答的平均 NLL
细节：
- 参考模型 = 训练前的 s2-all。它对每条回答的 log 概率开训前算一次，存到 --ref-cache（两个种子、对照组共用），训练时不用再算、也不用第二份模型。
- 加载 s2-all 时把 LoRA 的随机丢弃（dropout）关掉：开着的话同一段回答每次算出来的分数都有随机误差，
  和事先算好的参考分数对不上（开头的差距就不是 0），DPO 会把误差也当成要学的东西。
- logπ(y) 只算这一轮模型写的字（和 SFT 一样的掩码：提示词里的历史回答、工具结果都不算）。
- --mode sft = 对照组：同一批“好”的回答，只做普通训练（只有 NLL），其它设置全一样。用来回答“DPO 的提升是对比好坏带来的，还是只是多学了一遍好回答”。
- 每半轮存一个档（checkpoint-<步数>/，trainer_state.json 里写第几轮，agent/ckpts.py 能列出来），存档时在验证配对上算：
  acc（隐式奖励里好 > 差的比例）、margin（两者差距）、好 / 差回答的 log 概率相对训练前变了多少（好的也在降 = 危险信号）。
用法（服务器，见 cloud/run_dpo.sh train）：
  python -m agent.train_dpo2 --model <Qwen2.5-1.5B-Instruct> --init <ckpt/s2-all> --data data/train/dpo2.jsonl --out <ckpt/dpo-s0> --seed 0"""
import argparse, hashlib, json, math, random, time
from pathlib import Path


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def encode_rows(tok, rows, max_len):
    """每对 → (好, 差) 两条 {"input_ids", "labels"}；太长的（任何一条超过 max_len）返回 None。"""
    from .train_sft import encode
    out = []
    for r in rows:
        c = encode(tok, r["tools"], r["prompt"] + r["chosen"], max_len)
        j = encode(tok, r["tools"], r["prompt"] + r["rejected"], max_len)
        ok = c and j and any(x != -100 for x in c["labels"]) and any(x != -100 for x in j["labels"])
        out.append((c, j) if ok else None)
    return out


def no_dropout(model, torch):
    """把 LoRA 的 dropout 换成什么都不做（返回换了几处）。"""
    n = 0
    for m in model.modules():
        d = getattr(m, "lora_dropout", None)
        if isinstance(d, torch.nn.ModuleDict):
            for k in list(d.keys()):
                d[k] = torch.nn.Identity()
                n += 1
    return n


def load_policy(base_dir, init, torch):
    """原版模型 + s2-all 的 LoRA（可训练、关掉 dropout、开梯度检查点）。返回 (分词器, PeftModel, 带 LoRA 的 CausalLM)。"""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(base_dir)
    try:                                                       # transformers 5 把 torch_dtype 改名为 dtype
        base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.bfloat16, device_map="cuda")
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(base_dir, torch_dtype=torch.bfloat16, device_map="cuda")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    base.config.use_cache = False
    model = PeftModel.from_pretrained(base, init, is_trainable=True)
    n = no_dropout(model, torch)
    if n == 0:
        raise SystemExit("没找到 LoRA 的 dropout 层：PEFT 版本不一样？先别训")
    return tok, model, model.get_base_model()


def seq_logp(causal, e, torch):
    """一条序列里“要学的位置”的 log 概率之和、token 数（只在这些位置算词表打分，省显存）。"""
    from .train_dpo import label_logp
    ids = torch.tensor([e["input_ids"]], device="cuda")
    labels = torch.tensor([e["labels"]], device="cuda")
    return label_logp(causal, ids, labels, torch)


def save_points(per_ep, epochs):
    """第几步（全程计）存档 → 第几轮（0.5, 1.0, …）。每轮正好 per_ep 步（最后不满 accum 的那几对也算一步）。"""
    return {max(1, round(per_ep * h / 2)): h / 2 for h in range(1, 2 * epochs + 1)}


def fingerprint(path, init, max_len):
    h = hashlib.md5(Path(path).read_bytes())
    h.update(f"{Path(init).resolve()}|{max_len}".encode())
    return h.hexdigest()


def ref_logps(model, causal, enc, torch, cache, fp):
    """训练前（= s2-all）每对好 / 差的 log 概率；算过（同一份数据、同一个起点）就直接读。"""
    if cache.exists():
        d = json.loads(cache.read_text())
        if d.get("fp") == fp and len(d["ref"]) == len(enc):
            print(f"参考分数：读缓存 {cache}")
            return d["ref"]
    model.eval()
    out, t0 = [], time.time()
    with torch.no_grad():
        for i, p in enumerate(enc, 1):
            if p is None:
                out.append(None)
                continue
            rc, _ = seq_logp(causal, p[0], torch)
            rr, _ = seq_logp(causal, p[1], torch)
            out.append([float(rc), float(rr)])
            if i % 200 == 0:
                print(f"  参考分数 {i}/{len(enc)}（{time.time() - t0:.0f} 秒）", flush=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"fp": fp, "ref": out}))
    print(f"参考分数算完：{len(enc)} 对，{time.time() - t0:.0f} 秒 → {cache}")
    return out


def pair_loss(causal, p, ref, a, torch, F):
    """一对的损失和记录。返回 (loss, {acc, margin, d_chosen, d_rejected})。"""
    pc, nc = seq_logp(causal, p[0], torch)
    if a.mode == "sft":
        loss = -pc / max(nc, 1)
        with torch.no_grad():
            pr, _ = seq_logp(causal, p[1], torch)
    else:
        pr, _ = seq_logp(causal, p[1], torch)
    dc, dr = pc - ref[0], pr - ref[1]
    z = a.beta * (dc - dr)
    if a.mode != "sft":
        loss = -F.logsigmoid(z) + a.sft_alpha * (-pc / max(nc, 1))
    return loss, {"acc": float(z > 0), "margin": float(z.detach()) / a.beta, "d_chosen": float(dc.detach()), "d_rejected": float(dr.detach()),
                  "loss": float(loss.detach())}


def evaluate(model, causal, enc, ref, idx, a, torch, F):
    model.eval()
    logs = []
    with torch.no_grad():
        for i in idx:
            _, s = pair_loss(causal, enc[i], ref[i], a, torch, F)
            logs.append(s)
    model.train()
    return {k: sum(x[k] for x in logs) / max(1, len(logs)) for k in ("acc", "margin", "d_chosen", "d_rejected", "loss")} | {"n": len(logs)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="原版模型目录（和 s2-all 训练时一样）")
    ap.add_argument("--init", required=True, help="起点 LoRA（s2-all）")
    ap.add_argument("--data", default="data/train/dpo2.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-cache", default="data/train/dpo2_ref.json")
    ap.add_argument("--mode", default="dpo", choices=["dpo", "sft"], help="sft = 对照组：只学“好”的回答")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-alpha", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8, help="几对更新一次")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="只训几步（检查用）")
    a = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok, model, causal = load_policy(a.model, a.init, torch)
    rows = load_rows(a.data)
    enc = encode_rows(tok, rows, a.max_len)
    ref = ref_logps(model, causal, enc, torch, Path(a.ref_cache), fingerprint(a.data, a.init, a.max_len))
    train = [i for i, r in enumerate(rows) if r["split"] == "train" and enc[i] is not None]
    val = [i for i, r in enumerate(rows) if r["split"] == "val" and enc[i] is not None]
    print(f"{a.mode}：训练 {len(train)} 对，验证 {len(val)} 对（太长跳过 {sum(e is None for e in enc)} 对）；"
          f"β={a.beta} α={a.sft_alpha} 学习率 {a.lr} 每 {a.accum} 对更新一次，{a.epochs} 轮，种子 {a.seed}")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    per_ep = math.ceil(len(train) / a.accum)
    total = per_ep * a.epochs
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    saves = save_points(per_ep, a.epochs)

    def save(step, ep):
        d = out / f"checkpoint-{step}"
        model.save_pretrained(d)
        v = evaluate(model, causal, enc, ref, val, a, torch, F)
        (d / "trainer_state.json").write_text(json.dumps({"epoch": ep, "global_step": step, "val": v}))
        with open(out / "val.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"step": step, "epoch": ep, **v}) + "\n")
        print(f"  存档 第 {ep} 轮（步 {step}）| 验证：acc {v['acc']:.2f} margin {v['margin']:.2f} "
              f"好回答 {v['d_chosen']:+.1f} 差回答 {v['d_rejected']:+.1f}（log 概率相对训练前）", flush=True)

    v0 = evaluate(model, causal, enc, ref, val, a, torch, F)
    with open(out / "val.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"step": 0, "epoch": 0, **v0}) + "\n")
    print(f"训练前验证：acc {v0['acc']:.2f} margin {v0['margin']:.3f}（应该≈0：起点就是参考模型）")
    model.train()
    step, t0, log = 0, time.time(), []
    open(out / "log.jsonl", "w").close()
    for ep in range(a.epochs):
        order = list(train)
        random.Random(a.seed * 1000 + ep).shuffle(order)
        for i, k in enumerate(order, 1):
            loss, s = pair_loss(causal, enc[k], ref[k], a, torch, F)
            (loss / a.accum).backward()
            log.append(s)
            if i % a.accum == 0 or i == len(order):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 5 == 0:
                    w = log[-a.accum * 5:]
                    m = {x: sum(r[x] for r in w) / len(w) for x in ("acc", "margin", "d_chosen", "d_rejected", "loss")}
                    with open(out / "log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps({"step": step, "epoch": round(ep + i / len(order), 3), "lr": sched.get_last_lr()[0], **m}) + "\n")
                    el = time.time() - t0
                    print(f"  第 {ep + 1} 轮 步 {step}/{total} | acc {m['acc']:.2f} margin {m['margin']:.2f} 好 {m['d_chosen']:+.1f} 差 {m['d_rejected']:+.1f} "
                          f"loss {m['loss']:.3f} | {el / 60:.0f} 分钟，还要约 {el / step * (total - step) / 60:.0f} 分钟", flush=True)
                if step in saves:
                    save(step, saves[step])
                if a.max_steps and step >= a.max_steps:
                    print(f"只训 {a.max_steps} 步（检查用），停")
                    return
    model.save_pretrained(out)
    (out / "trainer_state.json").write_text(json.dumps({"epoch": float(a.epochs), "global_step": step, "mode": a.mode, "seed": a.seed,
                                                       "minutes": round((time.time() - t0) / 60, 1)}))
    print(f"完成：{out}（{(time.time() - t0) / 60:.0f} 分钟）")


if __name__ == "__main__":
    main()
