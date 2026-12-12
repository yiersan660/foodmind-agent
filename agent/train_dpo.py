"""P2 第 2 步：DPO（直接偏好优化），在 SFT 模型的基础上继续训练。
原理（一句话）：同一道题有一个好答案 y+ 和一个差答案 y-，让模型提高 y+ 的概率、降低 y- 的概率，
但“提高/降低”是相对于参考模型（训练前的 SFT 模型）来算的，所以不会把模型推离 SFT 太远：
    loss = -log σ( β · [ (logπ(y+) - logπref(y+)) - (logπ(y-) - logπref(y-)) ] )
细节：
- logπ(y) 只算助手说的话（和 SFT 一样的掩码），工具返回的结果不算——那不是模型写的。
- 参考模型 = SFT 模型。做法：把 SFT 的 LoRA 合并进原模型得到“SFT 底座”，在它上面加一个新 LoRA 训练；
  关掉新 LoRA（disable_adapter）就是参考模型，不用再加载第二份模型，省一半显存。
- 加一点 SFT 损失（--sft-alpha，默认 0.2，即 RPO 的做法）：纯 DPO 可能把好答案的概率也一起压低，加上它更稳。
- 日志里看 acc（隐式奖励里好答案 > 差答案的比例）和 margin（两者差距），都应该上升。
用法（云端）：
  python -m agent.train_dpo --model /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct --sft /root/autodl-tmp/ckpt/sft-1.5b \\
      --data data/train/dpo.jsonl --out /root/autodl-tmp/ckpt/dpo-1.5b
产物：<out>/base_merged（SFT 合并后的底座，vLLM 加载它）+ <out>（DPO 的 LoRA）。"""
import argparse, json, math, random, time
from .train_sft import encode


def label_logp(causal, ids, labels, torch):
    """序列里“要学的位置”的 log 概率之和，以及 token 数。只在这些位置算词表打分，省显存。"""
    h = causal.model(input_ids=ids).last_hidden_state
    tgt = labels[:, 1:]
    keep = tgt != -100
    logits = causal.lm_head(h[:, :-1][keep]).float()
    lp = torch.log_softmax(logits, -1).gather(-1, tgt[keep].unsqueeze(-1)).squeeze(-1)
    return lp.sum(), int(keep.sum())


def load_sft_base(a, torch):
    """原模型 + SFT 的 LoRA → 合并成一个普通模型，存到 <out>/base_merged（vLLM 以后直接加载它）。"""
    from pathlib import Path
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.model)
    merged = Path(a.out) / "base_merged"
    if merged.exists():
        base = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.bfloat16, device_map="cuda")
    else:
        base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
        if a.sft:
            base = PeftModel.from_pretrained(base, a.sft).merge_and_unload()
        base.save_pretrained(merged)
        tok.save_pretrained(merged)
    return base, tok, str(merged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sft", default="", help="SFT 的 LoRA 目录（空 = 直接在原模型上做 DPO）")
    ap.add_argument("--data", default="data/train/dpo.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--sft-alpha", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=6144)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    base, tok, merged = load_sft_base(a, torch)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = get_peft_model(base, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    causal = model.get_base_model()
    pairs = []
    lines = [l for path in a.data.split(",") for l in open(path, encoding="utf-8")]   # 可以给多个文件，逗号分隔
    for l in lines:
        x = json.loads(l)
        c = encode(tok, x["tools"], x["chosen"], a.max_len)
        r = encode(tok, x["tools"], x["rejected"], a.max_len)
        if c and r:
            pairs.append((c, r))
    print(f"DPO 对 {len(pairs)} 对；β={a.beta}，SFT 损失系数 {a.sft_alpha}")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    total = math.ceil(len(pairs) / a.accum) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, int(0.1 * total))) *
                                              0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    T = lambda e: (torch.tensor([e["input_ids"]], device="cuda"), torch.tensor([e["labels"]], device="cuda"))
    step, t0, log = 0, time.time(), []
    model.train()
    for ep in range(a.epochs):
        random.Random(ep).shuffle(pairs)
        for i, (c, r) in enumerate(pairs, 1):
            (ic, lc), (ir, lr_) = T(c), T(r)
            with torch.no_grad(), model.disable_adapter():      # 参考模型 = 关掉新 LoRA 的 SFT 底座
                rc, _ = label_logp(causal, ic, lc, torch)
                rr, _ = label_logp(causal, ir, lr_, torch)
            pc, nc = label_logp(causal, ic, lc, torch)
            pr, _ = label_logp(causal, ir, lr_, torch)
            z = a.beta * ((pc - rc) - (pr - rr))
            loss = -F.logsigmoid(z) + a.sft_alpha * (-pc / max(nc, 1))
            (loss / a.accum).backward()
            log.append((float(z > 0), float(z.detach()) / a.beta, float(loss.detach())))
            if i % a.accum == 0 or i == len(pairs):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 5 == 0:
                    w = log[-a.accum * 5:]
                    with open(f"{a.out}/log.jsonl", "a", encoding="utf-8") as lf:   # 画图用
                        lf.write(json.dumps({"step": step, "epoch": round(ep + i / len(pairs), 3), "lr": sched.get_last_lr()[0],
                                             "acc": sum(x[0] for x in w) / len(w), "margin": sum(x[1] for x in w) / len(w),
                                             "loss": sum(x[2] for x in w) / len(w)}) + "\n")
                    print(f"  第 {ep + 1} 轮 步 {step}/{total} | acc {sum(x[0] for x in w) / len(w):.2f} | "
                          f"margin {sum(x[1] for x in w) / len(w):.2f} | loss {sum(x[2] for x in w) / len(w):.3f} | {time.time() - t0:.0f} 秒")
        model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"完成。vLLM 加载：底座 {merged}，LoRA {a.out}")


if __name__ == "__main__":
    main()
