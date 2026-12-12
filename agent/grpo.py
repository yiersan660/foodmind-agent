"""P3：GRPO（组相对策略优化，DeepSeek-R1 用的强化学习方法），奖励就是我们的可验证打分器。
每一轮迭代：
  1. 抽 B 道训练题，每道题让当前模型做 G 遍（温度 1.0）。做题是真的多轮工具调用：模型每说一句，工具都真的执行。
  2. 打分器给每一遍打分 r。组内优势 A = (r - 组平均) / (组标准差 + 1e-4)：比同组平均好的加强、差的削弱。
     G 遍全对或全错的组 A 全是 0，学不到东西——所以题目优先从“有对有错”的题里抽（--task-file，来自 sample_rollouts）。
  3. 损失（逐 token，只算模型自己写的部分）：  -A · logπ(token)  +  kl_coef · KL(π ‖ π_ref)
     - 每批样本只更新一步（严格 on-policy），PPO 的重要性比值恒为 1、裁剪项可省略。
     - KL 用 k3 估计：exp(ref-π) - (ref-π) - 1，π_ref = 关掉 LoRA 的底座，防止模型为了刷分跑偏、说话变形。
     - 按 token 数归一（长答案不会因为长就权重更大）。
  4. 把新的 LoRA 存盘，热加载进 vLLM 服务（不用重启），下一轮用新模型采样。
防“钻空子”（reward hacking）：日志里同时看 no_solution 比例、平均推荐几道、安全违规——比如模型学会“永远说没有”，
平均分可能不降，但 no_solution 比例会异常上升。
云端用法（vLLM 服务要带 --enable-lora，并设 VLLM_ALLOW_RUNTIME_LORA_UPDATING=True，见 cloud/run_grpo.sh）：
  python -m agent.grpo --base /root/autodl-tmp/ckpt/dpo-1.5b/base_merged --init /root/autodl-tmp/ckpt/dpo-1.5b \\
      --out /root/autodl-tmp/ckpt/grpo-1.5b --task-file data/train/samples_vllm-sft_k8.jsonl --iters 60"""
import argparse, json, random, re, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from . import kb as K, tools as TL, tasks2
from .make_sft_data import build_tasks
from .sample_rollouts import episode
from .local_llm import VLLMClient
from .train_sft import encode


NO_SOL = re.compile(r'"no_solution"\s*:\s*true')


def vllm_post(url, path, body):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read().decode()
    except Exception as e:
        return str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="底座（vLLM 服务加载的那个，合并过 SFT 的模型目录）")
    ap.add_argument("--init", default="", help="从哪个 LoRA 开始（例如 DPO 的输出）；空 = 新建 LoRA")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task-file", default="", help="sample_rollouts 的原始采样文件：只从“有对有错”的题里抽")
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--B", type=int, default=16, help="每轮几道题")
    ap.add_argument("--G", type=int, default=8, help="每道题做几遍")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--kl", type=float, default=0.02)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=6144)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--kb", default="data/processed/kb_merged.jsonl")
    ap.add_argument("--save-every", type=int, default=10)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, PeftModel, get_peft_model
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.base)
    base = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, device_map="cuda")
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    if a.init:
        model = PeftModel.from_pretrained(base, a.init, is_trainable=True)
    else:
        model = get_peft_model(base, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.0, task_type="CAUSAL_LM",
                                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    causal = model.get_base_model()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)

    kb = K.load(a.kb)
    tools = TL.Tools(kb)
    full_kb = tasks2.load_full_kb(a.kb)
    full_tools = TL.Tools(full_kb)
    tasks, _ = build_tasks(["recommend", "howto", "mt"], {"recommend": 500, "howto": 300, "mt": 200}, kb, tools, full_kb, full_tools)
    pool = [(ty, t) for ty in tasks for t in tasks[ty]]
    if a.task_file and Path(a.task_file).exists():               # 只留“有对有错”的题（组内有差别，GRPO 才有梯度）
        rs = {}
        for l in open(a.task_file, encoding="utf-8"):
            x = json.loads(l)
            rs.setdefault(x["task_id"], []).append(x["reward"])
        mixed = {k for k, v in rs.items() if max(v) - min(v) > 1e-6}
        pool = [(ty, t) for ty, t in pool if t["id"] in mixed] or pool
    print(f"GRPO 题池 {len(pool)} 道；每轮 {a.B} 题 × {a.G} 遍；共 {a.iters} 轮")
    agent_v2, agent_v3 = TL.ToolsV2(kb), TL.ToolsV3(full_kb)
    _ = agent_v3.engine
    logf = open(out / "log.jsonl", "a", encoding="utf-8")
    rnd = random.Random(0)

    for it in range(a.iters):
        t0 = time.time()
        # ---- 1. 把当前 LoRA 热加载进 vLLM
        cur = out / "current"
        model.save_pretrained(cur)
        name = f"p{it}"
        vllm_post(a.url, "/v1/load_lora_adapter", {"lora_name": name, "lora_path": str(cur.resolve())})
        if it:
            vllm_post(a.url, "/v1/unload_lora_adapter", {"lora_name": f"p{it - 1}"})
        client = VLLMClient(f"vllm:{name}", a.base, url=a.url, temperature=1.0)
        # ---- 2. 采样：B 题 × G 遍
        batch = rnd.sample(pool, min(a.B, len(pool)))
        jobs = [(gi, ty, t) for gi, (ty, t) in enumerate(batch) for _ in range(a.G)]
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(lambda j: (j[0], _safe_episode(client, name, j[1], j[2], kb, tools, full_kb, full_tools, agent_v2, agent_v3)), jobs))
        groups = {}
        for gi, x in res:
            if x is not None:
                groups.setdefault(gi, []).append(x)
        # ---- 3. 组内优势
        samples, zero = [], 0
        for gi, xs in groups.items():
            rs = [x["reward"] for x in xs]
            mu, sd = statistics.mean(rs), statistics.pstdev(rs)
            if sd < 1e-6:
                zero += 1
                continue
            for x in xs:
                e = encode(tok, x["tools"], x["messages"], a.max_len)
                if e:
                    samples.append((e, (x["reward"] - mu) / (sd + 1e-4)))
        all_r = [x["reward"] for xs in groups.values() for x in xs]
        stats = {"iter": it, "reward": round(statistics.mean(all_r), 4) if all_r else None, "zero_std_groups": zero,
                 "n_train": len(samples), "no_solution_rate": round(statistics.mean(
                     [float(any(m.get("role") == "assistant" and NO_SOL.search(m.get("content") or "") for m in x["messages"]))
                      for xs in groups.values() for x in xs]), 3) if all_r else None}
        for ty in ("recommend", "howto", "mt"):
            v = [x["reward"] for xs in groups.values() for x in xs if x["type"] == ty]
            if v:
                stats[f"r_{ty}"] = round(statistics.mean(v), 3)
        # ---- 4. 一步策略梯度（逐 token，按 token 数归一）+ KL
        if samples:
            n_tok = sum(sum(1 for l in e["labels"] if l != -100) for e, _ in samples)
            kl_sum, opt_loss = 0.0, 0.0
            model.train()
            for e, A in samples:
                ids = torch.tensor([e["input_ids"]], device="cuda")
                lab = torch.tensor([e["labels"]], device="cuda")
                tgt = lab[:, 1:]
                keep = tgt != -100
                with torch.no_grad(), model.disable_adapter():
                    hr = causal.model(input_ids=ids).last_hidden_state
                    ref = torch.log_softmax(causal.lm_head(hr[:, :-1][keep]).float(), -1).gather(-1, tgt[keep].unsqueeze(-1)).squeeze(-1)
                h = causal.model(input_ids=ids).last_hidden_state
                lp = torch.log_softmax(causal.lm_head(h[:, :-1][keep]).float(), -1).gather(-1, tgt[keep].unsqueeze(-1)).squeeze(-1)
                d = ref - lp
                kl = torch.exp(d) - d - 1
                loss = (-(A * lp) + a.kl * kl).sum() / n_tok
                loss.backward()
                kl_sum += float(kl.sum())
                opt_loss += float(loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
            stats.update(kl=round(kl_sum / n_tok, 5), loss=round(opt_loss, 4))
        stats["sec"] = round(time.time() - t0)
        print(json.dumps(stats, ensure_ascii=False))
        logf.write(json.dumps(stats, ensure_ascii=False) + "\n")
        logf.flush()
        if (it + 1) % a.save_every == 0 or it == a.iters - 1:
            model.save_pretrained(out / f"iter{it + 1}")
    model.save_pretrained(out)
    print(f"完成。最终 LoRA：{out}（每 {a.save_every} 轮一个存档：iter10、iter20…，用验证集挑最好的）")


def _safe_episode(*args):
    try:
        return episode(*args)
    except Exception as e:
        print(f"  ✗ {type(e).__name__}: {e}")
        return None


if __name__ == "__main__":
    main()
