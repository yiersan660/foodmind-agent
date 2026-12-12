"""训练第 2 步：SFT + LoRA（在训练环境里跑：D:\\venvs\\ft）。
原理：
- SFT（监督微调）：让小模型照着老师的满分示范学“先检索 → 查过敏 → 交卷”的做法。
- 只在“助手说的话”上算损失：系统提示、用户问题、工具返回的结果都是给定的输入，不需要模型学会生成它们；
  只学每一轮助手输出的文字和 <tool_call>。实现：逐条渲染聊天模板，记下每段助手输出在全文里的字符范围，范围外的 token 标签设为 -100。
- LoRA：不改原模型的 15 亿个参数，只在注意力和 MLP 的线性层旁边加一对小矩阵（秩 r=16），只训练这部分（约 1% 参数），
  8GB 显存就能训练，存下来的也只是几十 MB 的“补丁”。
用法：
  $tp -m agent.train_sft --model D:/models/Qwen2.5-0.5B-Instruct --data data/train/sft.jsonl --out D:/ckpt/sft-0.5b
  $tp -m agent.train_sft --model D:/models/Qwen2.5-1.5B-Instruct --data data/train/sft.jsonl --out D:/ckpt/sft-1.5b"""
import argparse, json, random


def render(tok, messages, tools, add_generation_prompt=False):
    """渲染聊天模板。enable_thinking=False：Qwen3 这类“会思考”的模型关掉思考模式（Qwen2.5 的模板会忽略这个参数）。"""
    try:
        return tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt)


START, END, EMPTY_THINK = "<|im_start|>assistant\n", "<|im_end|>", "<think>\n\n</think>\n\n"


def assistant_spans(tok, tools, messages):
    """渲染全文，返回每段助手输出的 [开始, 结束) 字符范围（含结尾的 <|im_end|>，让模型学会停）。
    做法：在全文里依次找每个“<|im_start|>assistant\\n … <|im_end|>”，和消息列表里的助手消息一一对应。
    这对所有 ChatML 格式的模板都成立（Qwen2.5、Qwen3）；Qwen3 关掉思考时自动插的空思考块 <think></think> 不学（推理时它在提示里）。"""
    full = render(tok, messages, tools)
    asst = [m for m in messages if m["role"] == "assistant"]
    starts, pos = [], 0
    while True:
        i = full.find(START, pos)
        if i < 0:
            break
        starts.append(i + len(START))
        pos = i + len(START)
    if len(starts) != len(asst):
        raise ValueError(f"模板里找到 {len(starts)} 段助手输出，消息里有 {len(asst)} 条，对不上")
    spans = []
    for st, m in zip(starts, asst):
        if m.get("train", True) is False:                     # train=False：改错之前的错误输出，不学
            continue
        en = full.find(END, st)
        if full.startswith(EMPTY_THINK, st):
            st += len(EMPTY_THINK)
        spans.append((st, en + len(END)))
    return full, spans


def encode(tok, tools, messages, max_len):
    full, spans = assistant_spans(tok, tools, messages)
    enc = tok(full, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    if len(ids) > max_len:
        return None
    labels = [t if any(s <= a and b <= e for s, e in spans) and b > a else -100 for t, (a, b) in zip(ids, offs)]
    return {"input_ids": ids, "labels": labels}


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def lora_config(rank, dora=False):
    """训练用的 LoRA 设置（开训前检查 check_stage2 也用这一份，保证试跑和正式训练一样）。"""
    from peft import LoraConfig
    return LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, task_type="CAUSAL_LM", use_dora=dora, target_modules=LORA_TARGETS)


def sparse_loss(model, inputs, chunk=0):
    """只对“要学的位置”算 loss；顺便数一下这些位置猜对了几个。返回 (loss, 猜对数, 位置数)。
    chunk > 0：每次只算 chunk 个位置的词表打分（logits），反向时重算（checkpoint）。
      不分块时，临时显存和“这一条要学的 token 数”成正比（15 万词表 × 4 字节 × 要学的 token 数，几千个就是几 GB），
      要学的特别多的样本会让显存突然涨很多；分块后最多只占 chunk 个位置的。结果（loss、梯度）数学上一样，只是加法顺序不同。
      默认 0（不分块，和以前的训练完全一样）；开之前先用 check_stage2 在显卡上核对两种算法一致。"""
    import torch
    labels = inputs["labels"]
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model   # LoRA 已经插在里面的层上
    h = causal.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).last_hidden_state
    tgt = labels[:, 1:]                                                # 第 t 个位置预测第 t+1 个 token
    keep = tgt != -100
    hs, ts = h[:, :-1][keep], tgt[keep]
    n = int(keep.sum())
    if not chunk or n <= chunk:
        logits = causal.lm_head(hs).float()
        loss = torch.nn.functional.cross_entropy(logits, ts)
        correct = int((logits.detach().argmax(-1) == ts).sum())
        return loss, correct, n
    from torch.utils.checkpoint import checkpoint

    def part(x, y):
        return torch.nn.functional.cross_entropy(causal.lm_head(x).float(), y, reduction="sum")

    total, correct = 0.0, 0
    for i in range(0, n, chunk):
        x, y = hs[i:i + chunk], ts[i:i + chunk]
        total = total + checkpoint(part, x, y, use_reentrant=False)
        with torch.no_grad():
            correct += int((causal.lm_head(x).argmax(-1) == y).sum())
    return total / n, correct, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", default="data/train/sft.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--dora", action="store_true", help="DoRA：把权重拆成“方向 + 大小”，LoRA 只学方向、大小单独学；同样参数量常比 LoRA 好")
    ap.add_argument("--neftune", type=float, default=0, help="NEFTune：训练时给词向量加均匀噪声（常用 5），小数据 SFT 的一种数据增强")
    ap.add_argument("--accum", type=int, default=8, help="梯度累积：每 8 条样本更新一次参数（相当于 batch=8，但显存只占 1 条）")
    ap.add_argument("--limit", type=int, default=0, help="只用前 N 条（调试用）")
    ap.add_argument("--full", action="store_true", help="全参数微调（不用 LoRA；学习率要小得多，例如 2e-5）")
    ap.add_argument("--val-frac", type=float, default=0,
                    help="留出这么多比例的示范不训练，用来画验证集 loss / 准确率曲线（例如 0.05）；默认 0 = 和以前的实验一致")
    ap.add_argument("--val-every", type=int, default=10, help="每多少步在验证集上算一次")
    ap.add_argument("--seed", type=int, default=42, help="随机种子（LoRA 初始值、数据顺序）；换种子重训一次 = 量一量“训练运气”有多大")
    ap.add_argument("--loss-chunk", type=int, default=0, help="算 loss 时每次只算这么多个位置（省显存，结果一样）；0 = 不分块（默认，和以前一样）")
    ap.add_argument("--save-half", action="store_true", help="每半轮存一个档（画“任务得分随训练变化”的曲线用）；默认每轮存一个")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import get_peft_model

    tok = AutoTokenizer.from_pretrained(a.model)
    rows = []
    for path in a.data.split(","):                             # 可以给多个文件，逗号分隔（例如 sft.jsonl,rft.jsonl）
        rows += [json.loads(l) for l in open(path, encoding="utf-8")]
    random.Random(0).shuffle(rows)                             # 先打乱再截取，--limit 时各题型比例不变
    if a.limit:
        rows = rows[:a.limit]
    data, too_long, groups = [], 0, []
    for i, r in enumerate(rows):
        e = encode(tok, r["tools"], r["messages"], a.max_len)
        if e is None:
            too_long += 1
        else:
            data.append(e)
            groups.append(r.get("tree") or f"row{i}")
    order = list(range(len(data)))
    random.Random(0).shuffle(order)
    data, groups = [data[i] for i in order], [groups[i] for i in order]
    n_val = int(len(data) * a.val_frac)
    if any(r.get("tree") for r in rows):
        # 第二阶段数据：同一棵树分出来的几条对话开头一样，要整棵树一起放进验证集（不然验证集里的开头训练时见过，验证 loss 偏低、看不出过拟合）
        tree_order = list(dict.fromkeys(groups))
        val_g, cnt = set(), 0
        for g in tree_order:
            if cnt >= n_val:
                break
            val_g.add(g)
            cnt += groups.count(g)
        val = [e for e, g in zip(data, groups) if g in val_g]
        data = [e for e, g in zip(data, groups) if g not in val_g]
    else:
        val, data = data[:n_val], data[n_val:]                 # 验证集：这些示范不参与训练，只用来看有没有过拟合
    if n_val:
        print(f"留出 {n_val} 条做验证集，训练用 {len(data)} 条")
    n_lab = sum(sum(1 for x in e["labels"] if x != -100) for e in data)
    n_tok = sum(len(e["input_ids"]) for e in data)
    print(f"样本 {len(data)} 条（超过 {a.max_len} token 丢弃 {too_long} 条）；平均长度 {n_tok / max(len(data), 1):.0f} token，"
          f"其中要学的（助手输出）占 {n_lab / max(n_tok, 1):.0%}")

    # 全参数微调用 float32 存权重（计算仍用 bf16 混合精度）：bf16 只有约 3 位有效数字，
    # 学习率 2e-5 的小步更新会被“四舍五入”吃掉，全参数微调就白训了。LoRA 的补丁权重 PEFT 自动用 float32，不受影响。
    dt = torch.float32 if a.full else torch.bfloat16
    try:                                                       # transformers 5 把 torch_dtype 改名为 dtype
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt, device_map="cuda")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dt, device_map="cuda")
    model.gradient_checkpointing_enable()                      # 用时间换显存：不存中间结果，反向传播时重算
    model.enable_input_require_grads()
    if a.full:
        lora = None
    else:
        lora = lora_config(a.rank, a.dora)
    if a.seed != 42:                                           # 默认 42 时保持和以前的训练完全一样
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)
    if lora is not None:
        model = get_peft_model(model, lora)
        model.print_trainable_parameters()
    else:
        print(f"全参数微调：{sum(p.numel() for p in model.parameters()):,} 个参数全部训练")

    def collate(batch):
        L = max(len(b["input_ids"]) for b in batch)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = [b["input_ids"] + [pad] * (L - len(b["input_ids"])) for b in batch]
        lab = [b["labels"] + [-100] * (L - len(b["labels"])) for b in batch]
        att = [[1] * len(b["input_ids"]) + [0] * (L - len(b["input_ids"])) for b in batch]
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(lab), "attention_mask": torch.tensor(att)}

    import inspect, math
    steps_per_epoch = math.ceil(len(data) / a.accum)
    total_steps = steps_per_epoch * a.epochs
    want = dict(output_dir=a.out, per_device_train_batch_size=1, gradient_accumulation_steps=a.accum,
                neftune_noise_alpha=a.neftune or None,
                num_train_epochs=a.epochs, seed=a.seed, learning_rate=a.lr, lr_scheduler_type="cosine",
                warmup_steps=max(1, int(0.05 * total_steps)),             # 前 5% 的步数学习率从 0 慢慢升上来，避免一开始步子太大
                logging_steps=5,
                **(dict(save_strategy="steps", save_steps=math.ceil(steps_per_epoch / 2)) if a.save_half else dict(save_strategy="epoch")), bf16=True, report_to=[], dataloader_num_workers=0,
                remove_unused_columns=False, gradient_checkpointing=True,
                save_only_model=True,                                     # 存档只存模型，不存优化器状态（不需要断点续训，省硬盘）
                gradient_checkpointing_kwargs={"use_reentrant": False})
    ok = set(inspect.signature(TrainingArguments.__init__).parameters)
    skipped = [k for k in want if k not in ok]                            # 不同版本的 transformers 参数名不一样：不认识的跳过并提示
    if skipped:
        print(f"[提示] 当前 transformers 不支持这些参数，已跳过：{skipped}")
    args = TrainingArguments(**{k: v for k, v in want.items() if k in ok})
    print(f"共 {total_steps:.0f} 步（每步 = {a.accum} 条样本），每 5 步打印一次 loss")

    class SparseLossTrainer(Trainer):
        """只对“要学的位置”算词表打分（logits）。
        原因：Qwen 的词表有 15 万个词，6000 个 token 的整段 logits 转成 float32 要 3.6GB，8GB 显存直接爆；
        而要学的助手输出只占 10%~20%，只算这些位置，显存省一个数量级，结果（损失）完全一样。"""
        _acc = [0.0, 0, 0, 0]                                              # 自上次打印以来：loss 之和、猜对 token 数、token 数、样本数

        def compute_loss(self, model, inputs, return_outputs=False, **kw):
            loss, correct, n = token_loss(model, inputs)
            if model.training:
                self._acc[0] += float(loss.detach()); self._acc[1] += correct; self._acc[2] += n; self._acc[3] += 1
            return (loss, {}) if return_outputs else loss

        def log(self, logs, *args, **kw):
            """在 transformers 自带的日志里加两项：
            loss_mb   每条样本的平均 loss（transformers 5 打印的 loss 是梯度累积 8 条的和，看着是真实值的 8 倍）
            token_acc 助手输出里，模型“下一个 token 猜对”的比例（训练准确率）"""
            if "loss" in logs and self._acc[3]:
                logs["loss_mb"] = round(self._acc[0] / self._acc[3], 4)
                logs["token_acc"] = round(self._acc[1] / max(self._acc[2], 1), 4)
                self._acc[:] = [0.0, 0, 0, 0]
            return super().log(logs, *args, **kw)

    def token_loss(model, inputs):
        return sparse_loss(model, inputs, a.loss_chunk)

    from transformers import TrainerCallback

    class ValCallback(TrainerCallback):
        """每 val_every 步在留出的验证集上算一次 loss 和 token 准确率（不更新参数）。
        训练 loss 一直降、验证 loss 却开始升 = 过拟合，说明轮数太多或学习率太大。"""
        trainer = None

        def on_train_begin(self, args_, state, control, **kw):
            self.run(state)                                                # 第 0 步：训练前的起点

        def on_step_end(self, args_, state, control, **kw):
            if state.global_step % a.val_every == 0 or state.global_step >= state.max_steps:
                self.run(state)

        def run(self, state):
            if not val:
                return
            m = self.trainer.model
            m.eval()
            tl, tc, tn = 0.0, 0, 0
            with torch.no_grad():
                for e in val:
                    b = {k: v.to(m.device) for k, v in collate([e]).items()}
                    l, c, n = token_loss(m, b)
                    tl += float(l); tc += c; tn += n
            m.train()
            # 直接写进日志历史，不走 trainer.log()：trainer.log() 会把“这一步该打印训练 loss”的标记清掉，
            # 导致和验证同一步的训练 loss / 准确率记录丢失（冒烟测试发现的问题）
            rec = {"val_loss": round(tl / len(val), 4), "val_token_acc": round(tc / max(tn, 1), 4),
                   "epoch": round(state.epoch or 0, 4), "step": state.global_step}
            state.log_history.append(rec)
            print(rec)

    cb = ValCallback()
    trainer = SparseLossTrainer(model=model, args=args, train_dataset=data, data_collator=collate, callbacks=[cb])
    cb.trainer = trainer
    trainer.train()
    from pathlib import Path
    Path(a.out).mkdir(parents=True, exist_ok=True)
    trainer.state.save_to_json(f"{a.out}/trainer_state.json")       # 全部日志（loss、准确率、学习率…），画图用
    if a.full:
        model = model.to(torch.bfloat16)                       # 存成 bf16：体积减半，推理服务本来就用 bf16
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    print(f"LoRA 已保存到 {a.out}。评测：--model local:{a.model}@{a.out}")


if __name__ == "__main__":
    main()
