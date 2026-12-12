"""第二阶段开训前检查（服务器上跑，约 10 分钟，只用显卡试跑几步）。四项都过了才开始正式训练：
  1. 数据：每份训练数据多少条、要学几条助手回答、真实长度（Qwen 分词器）、超过训练长度会被跳过几条、要学的 token 占比
  2. 格式一致：训练时模型看到的文字 == 推理时实际喂给它的文字（不一样的话训练白做）
     a. 训练数据自己：每条助手回答之前的部分，按推理的方式拼（加“轮到助手说话”）→ 必须正好是训练全文的开头（文字和 token 都一致），
        而且要学的范围正好从这里开始
     b. 推理那条路：拿评测集的对话，按网页 / 评测时的方式（整段一起转成聊天格式）拼第 k 轮的输入，
        和造训练数据的方式（去掉被退回的回答、一条一条转）拼出来的必须一模一样
  3. 显存和速度：用和正式训练一样的 LoRA 设置，拿最长的几条 + 随机几条各训一步，量最高显存、每秒多少 token → 估每次训练要多久
  4. 硬盘：数据盘剩余空间
用法（服务器上，cloud/run_stage2.sh check 会调用）：
  python -m agent.check_stage2 --model /root/autodl-tmp/models/Qwen2.5-1.5B-Instruct \\
      --data data/train/sft2_250.jsonl,data/train/sft2_500.jsonl,data/train/sft2_1000.jsonl,data/train/sft2_all.jsonl \\
      --eval-convs data/eval_mt/dev/convs.jsonl
结果打印出来，也写到 logs/stage2_check.md。全部通过退出码 0，有问题非 0。"""
import argparse, json, random, shutil, statistics, sys, time
from pathlib import Path


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def check_data(tok, files, max_len):
    """每份数据：条数、超长、长度分布、要学的占比、助手回答要学 / 不学的条数。返回 {文件: {...}}（含每条的 token 数，估时间用）。"""
    from .train_sft import encode
    out = {}
    for f in files:
        rows = load_rows(f)
        lens, lab, tot, too_long, n_tr, n_skip = [], 0, 0, 0, 0, 0
        for r in rows:
            for m in r["messages"]:
                if m["role"] == "assistant":
                    if m.get("train", True) is False:
                        n_skip += 1
                    else:
                        n_tr += 1
            e = encode(tok, r["tools"], r["messages"], max_len)
            if e is None:
                too_long += 1
                continue
            lens.append(len(e["input_ids"]))
            lab += sum(1 for x in e["labels"] if x != -100)
            tot += len(e["input_ids"])
        out[f] = {"rows": len(rows), "kept": len(lens), "too_long": too_long, "tokens": tot, "label_share": lab / max(1, tot),
                  "median": int(statistics.median(lens)) if lens else 0, "p90": sorted(lens)[int(len(lens) * 0.9)] if lens else 0,
                  "max": max(lens) if lens else 0, "asst_train": n_tr, "asst_skip": n_skip,
                  "old": sum(1 for r in rows if r.get("source") != "stage2")}
    return out


def check_rows_format(tok, rows, n, seed=0):
    """2a：训练数据里每条助手回答之前的部分（推理时的输入）必须正好是训练全文的开头；要学的范围正好从那里开始。"""
    from .train_sft import render, assistant_spans
    rng = random.Random(seed)
    pick = [r for r in rows if sum(m["role"] == "assistant" for m in r["messages"]) >= 2]
    rng.shuffle(pick)
    checked, bad = 0, []
    for r in pick[:n]:
        full, spans = assistant_spans(tok, r["tools"], r["messages"])
        ids_full = tok(full, add_special_tokens=False)["input_ids"]
        starts = {s for s, _ in spans}
        for i, m in enumerate(r["messages"]):
            if m["role"] != "assistant":
                continue
            prompt = render(tok, r["messages"][:i], r["tools"], add_generation_prompt=True)
            checked += 1
            why = None
            if not full.startswith(prompt):
                k = next((j for j, (a, b) in enumerate(zip(prompt, full)) if a != b), min(len(prompt), len(full)))
                why = f"文字在第 {k} 个字不一样：推理「{prompt[max(0, k - 30):k + 30]!r}」 训练「{full[max(0, k - 30):k + 30]!r}」"
            else:
                ids_p = tok(prompt, add_special_tokens=False)["input_ids"]
                if ids_full[:len(ids_p)] != ids_p:
                    why = "文字一致，但切成 token 后开头不一致"
                elif m.get("train", True) is not False and len(prompt) not in starts and \
                        not any(s - len(prompt) in (len("<think>\n\n</think>\n\n"),) for s in starts):
                    why = f"要学的范围没有从推理输入的结尾开始（输入结尾 {len(prompt)}，要学的开始位置 {sorted(starts)[:5]}…）"
            if why:
                bad.append(f"{r.get('task_id')} 第 {i} 条消息：{why}")
    return checked, bad


def check_infer_path(tok, convs, n, seed=0):
    """2b：同一段对话的第 k 轮，按推理的方式（整段一起转）和造训练数据的方式（去掉被退回的、一条一条转）拼出来必须一样。"""
    from .train_sft import render
    from .local_llm import to_hf_messages, to_hf_tools
    from .gen.build import tidy
    rng = random.Random(seed)
    convs = list(convs)
    rng.shuffle(convs)
    checked, bad = 0, []
    for c in convs[:n]:
        tools = to_hf_tools(c["tools"])
        for k, t in enumerate(c["turns"]):
            msgs = tidy([dict(m) for m in c["messages"][:t["msg_start"] + 1]])        # 第 k 轮：用户说完这一句，轮到助手
            infer = render(tok, to_hf_messages(c["system"], msgs), tools, add_generation_prompt=True)
            hf = to_hf_messages(c["system"], [])
            for m in msgs:
                hf += to_hf_messages(None, [m])
            train = render(tok, hf, tools, add_generation_prompt=True)
            checked += 1
            if infer != train:
                j = next((x for x, (a, b) in enumerate(zip(infer, train)) if a != b), min(len(infer), len(train)))
                bad.append(f"{c['id']} 第 {k + 1} 轮：第 {j} 个字开始不一样：推理「{infer[max(0, j - 30):j + 30]!r}」 训练「{train[max(0, j - 30):j + 30]!r}」")
    return checked, bad


def smoke(model_dir, tok, rows, max_len, rank, chunk=0, n_long=3, n_lab=3, n_rand=4, seed=0):
    """3：和正式训练同样的 LoRA 设置，最长的几条 + 要学的 token 最多的几条 + 随机几条各训一步（前向 + 反向），量最高显存和速度。
    要学的 token 多的样本更费显存（算 loss 时的临时显存和它成正比），第一次检查只挑了最长的，漏了这一种（训练时出现过一次显存差点不够）。
    chunk > 0：再在“要学的最多”那条上核对分块算 loss 和不分块的 loss、梯度一致，显存确实变小。"""
    import torch
    from transformers import AutoModelForCausalLM
    from peft import get_peft_model
    from .train_sft import encode, lora_config, sparse_loss
    enc = [e for e in (encode(tok, r["tools"], r["messages"], max_len) for r in rows) if e]
    n_label = lambda e: sum(1 for x in e["labels"] if x != -100)
    by_len = sorted(enc, key=lambda e: -len(e["input_ids"]))[:n_long]
    by_lab = [e for e in sorted(enc, key=lambda e: -n_label(e)) if e not in by_len][:n_lab]
    rest = [e for e in enc if e not in by_len and e not in by_lab]
    rng = random.Random(seed)
    sample = by_len + by_lab + rng.sample(rest, min(n_rand, len(rest)))
    try:
        model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda")
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, device_map="cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, lora_config(rank))
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    torch.cuda.reset_peak_memory_stats()
    times, toks, fwd_times = [], [], []
    for i, e in enumerate(sample):
        b = {"input_ids": torch.tensor([e["input_ids"]], device="cuda"), "labels": torch.tensor([e["labels"]], device="cuda"),
             "attention_mask": torch.ones(1, len(e["input_ids"]), dtype=torch.long, device="cuda")}
        torch.cuda.synchronize()
        t0 = time.time()
        loss, _, _ = sparse_loss(model, b, chunk)
        loss.backward()
        opt.step()
        opt.zero_grad()
        torch.cuda.synchronize()
        dt = time.time() - t0
        if i:                                                          # 第一步含预热，不算速度
            times.append(dt)
            toks.append(len(e["input_ids"]))
        with torch.no_grad():                                          # 只前向（验证集算 loss 用）的速度
            model.eval()
            torch.cuda.synchronize()
            t1 = time.time()
            sparse_loss(model, b, chunk)
            torch.cuda.synchronize()
            fwd_times.append((time.time() - t1, len(e["input_ids"])))
            model.train()
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    tps = sum(toks) / max(1e-9, sum(times))
    fwd_tps = sum(n for _, n in fwd_times[1:]) / max(1e-9, sum(t for t, _ in fwd_times[1:]))
    out = {"peak_gb": peak, "total_gb": total, "train_tps": tps, "fwd_tps": fwd_tps, "longest": len(by_len[0]["input_ids"]),
           "most_label": n_label(by_lab[0]) if by_lab else 0, "gpu": torch.cuda.get_device_name(0)}
    if chunk and by_lab:
        out["chunk_check"] = check_chunk(model, by_lab[0], chunk)
    return out


def check_chunk(model, e, chunk):
    """同一条样本：不分块 / 分块各算一次 loss 和 LoRA 梯度，比较是否一致、各自最高显存。"""
    import torch
    from .train_sft import sparse_loss
    b = {"input_ids": torch.tensor([e["input_ids"]], device="cuda"), "labels": torch.tensor([e["labels"]], device="cuda"),
         "attention_mask": torch.ones(1, len(e["input_ids"]), dtype=torch.long, device="cuda")}
    params = [p for p in model.parameters() if p.requires_grad]
    res = []
    for c in (0, chunk):
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        loss, _, _ = sparse_loss(model, b, c)
        loss.backward()
        torch.cuda.synchronize()
        g = torch.cat([p.grad.detach().float().flatten() for p in params if p.grad is not None])
        res.append((float(loss), g.clone(), (torch.cuda.max_memory_allocated() - base) / 2 ** 30))
    model.zero_grad(set_to_none=True)
    (l0, g0, m0), (l1, g1, m1) = res
    rel = float((g0 - g1).norm() / g0.norm().clamp_min(1e-12))
    return {"loss": (l0, l1), "grad_rel_diff": rel, "mem_gb": (m0, m1), "ok": abs(l0 - l1) <= 1e-3 * max(1.0, abs(l0)) and rel < 1e-2}


def estimate(stats, sm, epochs, accum, val_frac, val_every, price):
    """每份数据：训练 token × 轮数 ÷ 训练速度 + 验证（每 val_every 步把验证集过一遍，只前向）。"""
    out = {}
    for f, s in stats.items():
        train_tok = s["tokens"] * (1 - val_frac)
        steps = s["kept"] * (1 - val_frac) / accum * epochs
        n_val = steps / val_every + 2
        val_tok = s["tokens"] * val_frac * n_val
        h = (train_tok * epochs / sm["train_tps"] + val_tok / sm["fwd_tps"]) / 3600
        out[f] = {"hours": h, "steps": steps, "cost": h * price}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="逗号分隔的几份训练数据")
    ap.add_argument("--eval-convs", default="data/eval_mt/dev/convs.jsonl")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--seeds-all", type=int, default=2, help="最大那份数据训几个种子（估总时间用）")
    ap.add_argument("--n-format", type=int, default=200)
    ap.add_argument("--price", type=float, default=3.0, help="显卡每小时多少元（估花费用）")
    ap.add_argument("--no-smoke", action="store_true", help="不试跑显卡（没有显卡的电脑上只查数据和格式）")
    ap.add_argument("--loss-chunk", type=int, default=0, help="试跑时算 loss 分块（和训练的 --loss-chunk 一样）；同时核对分块和不分块结果一致")
    ap.add_argument("--out", default="logs/stage2_check.md")
    a = ap.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    files = a.data.split(",")
    L, ok = ["# 第二阶段开训前检查", ""], True

    print("== 1/4 数据 …", flush=True)
    stats = check_data(tok, files, a.max_len)
    L += ["## 1. 数据（Qwen 分词器的真实长度）", "", "| 数据 | 条数 | 其中第一阶段旧数据 | 超过 %d 被跳过 | 长度中位数 / 九成 / 最长 | 要学的 token 占比 | 助手回答：要学 / 不学 |" % a.max_len,
          "|---|---|---|---|---|---|---|"]
    for f, s in stats.items():
        L.append(f"| {Path(f).name} | {s['rows']} | {s['old']} | {s['too_long']}（{s['too_long'] / max(1, s['rows']):.1%}） | "
                 f"{s['median']} / {s['p90']} / {s['max']} | {s['label_share']:.0%} | {s['asst_train']} / {s['asst_skip']} |")
        if s["too_long"] / max(1, s["rows"]) > 0.03:
            L.append(f"\n⚠️ {Path(f).name} 超长被跳过的超过 3%")
            ok = False

    print("== 2/4 格式一致 …", flush=True)
    rows_all = load_rows(files[-1])
    n1, bad1 = check_rows_format(tok, rows_all, a.n_format)
    convs = load_rows(a.eval_convs) if Path(a.eval_convs).exists() else []
    n2, bad2 = check_infer_path(tok, convs, a.n_format) if convs else (0, ["找不到评测集对话，没法查"])
    L += ["", "## 2. 格式一致（训练时看到的 == 推理时喂进去的）", "",
          f"- 2a 训练数据：查了 {n1} 处“轮到助手说话”的位置，不一致 **{len(bad1)}** 处",
          f"- 2b 推理那条路（评测集 {min(len(convs), a.n_format)} 段对话的每一轮）：查了 {n2} 轮，不一致 **{len(bad2)}** 处"]
    for b in (bad1 + bad2)[:5]:
        L.append(f"  - {b}")
    if bad1 or bad2:
        ok = False

    sm, est = None, None
    if not a.no_smoke:
        print("== 3/4 显存和速度（试跑 10 步）…", flush=True)
        try:
            sm = smoke(a.model, tok, rows_all, a.max_len, a.rank, a.loss_chunk)
            est = estimate(stats, sm, a.epochs, a.accum, a.val_frac, a.val_every, a.price)
            L += ["", "## 3. 显存和速度（和正式训练同样的设置）", "",
                  f"- 显卡：{sm['gpu']}，显存 {sm['total_gb']:.0f} GB；试跑里最长一条 {sm['longest']} token、要学的最多一条 {sm['most_label']} 个 token，"
                  f"**最高占用 {sm['peak_gb']:.1f} GB**" + (f"（算 loss 分块：每次 {a.loss_chunk} 个位置）" if a.loss_chunk else ""),
                  f"- 训练速度约 {sm['train_tps']:.0f} token/秒（只前向约 {sm['fwd_tps']:.0f} token/秒）", "",
                  "| 数据 | 估计步数 | 估计时间 | 估计花费 |", "|---|---|---|---|"]
            tot_h = 0
            for f, e in est.items():
                k = a.seeds_all if f == files[-1] else 1
                tot_h += e["hours"] * k
                L.append(f"| {Path(f).name}{f'（× {k} 个种子）' if k > 1 else ''} | {e['steps']:.0f} | {e['hours']:.1f} 小时 | ¥{e['cost'] * k:.0f} |")
            L.append(f"\n**全部训练合计约 {tot_h:.1f} 小时、¥{tot_h * a.price:.0f}**（按 ¥{a.price}/小时）")
            if sm["peak_gb"] > sm["total_gb"] * 0.6:
                L.append("\n⚠️ 最高显存超过六成：训练时样本长短不一，显存碎片会让实际占用比这里高（第一次训练就差点不够），建议打开算 loss 分块（--loss-chunk 1024）")
                ok = False
            cc = sm.get("chunk_check")
            if cc:
                L.append(f"- 分块核对（要学的最多那条）：loss {cc['loss'][0]:.5f} vs {cc['loss'][1]:.5f}，梯度相对差 {cc['grad_rel_diff']:.1e}，"
                         f"这一步临时显存 {cc['mem_gb'][0]:.1f} GB → {cc['mem_gb'][1]:.1f} GB {'✅ 一致' if cc['ok'] else '❌ 不一致'}")
                if not cc["ok"] or cc["mem_gb"][1] >= cc["mem_gb"][0]:
                    L.append("⚠️ 分块算出来和不分块不一样，或者显存没有变小：先不要用分块")
                    ok = False
        except Exception as e:                                         # noqa：爆显存等，写进报告
            L += ["", "## 3. 显存和速度", "", f"❌ 试跑失败：{type(e).__name__}: {str(e)[:300]}"]
            ok = False

    print("== 4/4 硬盘 …", flush=True)
    root = "/root/autodl-tmp" if Path("/root/autodl-tmp").exists() else "."
    free = shutil.disk_usage(root).free / 2 ** 30
    L += ["", "## 4. 硬盘", "", f"- {root} 剩余 {free:.0f} GB（LoRA 每个存档几十 MB，全部训练约 1～2 GB）"]
    if free < 5:
        L.append("⚠️ 剩余不到 5 GB")
        ok = False

    L += ["", "## 结论", "", "✅ 全部通过，可以开始正式训练" if ok else "❌ 有问题（见上面 ⚠️ / ❌），先不要开训，把这份报告发给我"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n报告：{a.out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
