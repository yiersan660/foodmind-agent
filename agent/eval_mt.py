"""第二阶段多轮评测（固定历史）：第 k 道题 = 前 k-1 轮（用户原话 + 当时的状态卡 + 老师的回答，原样放进历史）+ 第 k 轮用户原话，
只让被测模型答这一轮（可以照常调用工具）。题目和对话在 data/eval_mt/<dev|test>/（agent.gen.evalset 生成）。

三种考法（同一套题）：
  bare   裸模型：不给状态卡（历史里的卡也去掉），没有检查 / 退回 / 兜底          → 模型自己会多少
  card   模型 + 状态卡：给卡，没有检查 / 退回 / 兜底                            → 状态卡帮了多少
  full   模型 + 全部程序：和网页一样（卡 + 检查 + 退回 + 程序兜底 + 安全兜底）  → 实际用起来的效果
打分（不花钱）：按修过的标签做规则检查（gen/rules.score_turn），这一轮做对没有。状态卡对不对是程序的分数，单独统计、不算模型的。
  安全：涉及过敏忌口的题里，推荐了不安全的菜（unsafe）的比例。
  总分 = 各类分数的平均（每类一样重）；也给按题数平均。置信区间按“树”重抽（同一棵树的题是相关的）；两个模型比较用同一批树成对重抽。
测试集要加 --final 才能跑（每跑一次记到 data/eval_mt/test_runs.log），平时只用验证集（--quick = 验证集里抽好的 50 道）。

用法（服务器上；模型在 vLLM 里，见 cloud/run_stage2.sh eval）：
  VLLM_URL=http://127.0.0.1:8000 python -m agent.eval_mt run --split dev --model vllm:s2-all --tokenizer <分词器目录> --tag s2-all --configs bare,card,full
  python -m agent.eval_mt teacher --split dev                       Haiku 老师（用评测集里存好的回答重新打分，不花钱）
  python -m agent.eval_mt report --split dev                        所有已跑的结果汇总成一张表
  python -m agent.eval_mt compare --split dev --a s2-all:full --b sft:full     两个结果成对比较

重考波动：推理服务同时答很多题，同一个模型同一道题重考，约 10% 的题对错会变（验证集实测），总分能差 ±0.03。
要做决定的比较就每个模型考几遍取平均：
  run … --rep 2 / --rep 3      第 2、3 遍（结果叫 <名字>@r2、<名字>@r3；第 1 遍就是 <名字>）
  compare … --avg              每道题按几遍的平均算分（答对 2/3 遍 = 0.67 分），再成对比较
  noise --split dev --name s2-all:card   看几遍之间差多少（每遍的总分、两两之间变了多少题、平均后还剩多大波动）

DPO 第 1 步（让模型自己答训练题）：--split train（题目是 agent/gen/dpo_split.py 导出的训练轮次）+ --temperature 0.8 + --save-msgs
（存下这一轮的提示词结尾和模型的原文输出，配对用：agent/dpo_pairs.py）。第 k 遍 --rep k，随机种子 = 提示词 + 遍数（同一道题同一遍种子一样）。"""
import argparse, copy, json, random, threading, time
from collections import Counter, defaultdict
from pathlib import Path

EVAL = Path("data/eval_mt")
CONFIGS = {
    "bare": dict(track=False, mode="model", guard=False, robust=False),
    "card": dict(track=True, mode="model", guard=False, robust=False),
    "full": dict(track=True, mode="full", guard=True, robust=True),      # 和网页一样（app.py：guard=True, robust=True, track=True）
}
CLASSES = ["推荐", "问做法", "选择", "改菜", "追问", "更新状态", "纠正", "闲聊无关", "复合", "无解"]


# ---------------- 题目
def load_split(split, quick=False):
    """返回 (题目列表, {对话 id: 对话})。只要导出时没被去掉的题；quick = 验证集里抽好的 50 道。"""
    d = EVAL / split
    qs = [json.loads(l) for l in open(d / "questions.jsonl", encoding="utf-8")]
    qs = [q for q in qs if not q["exclude"]]
    if quick:
        keep = set(json.loads((d / "quick.json").read_text(encoding="utf-8")))
        qs = [q for q in qs if q["qid"] in keep]
    need = {q["conv"] for q in qs}
    convs = {}
    for l in open(d / "convs.jsonl", encoding="utf-8"):
        c = json.loads(l)
        if c["id"] in need:
            convs[c["id"]] = c
    seen = train_dishes()
    for q in qs:                                                       # 这道题的答案菜（这棵树的出发点）训练时见过没有
        q["seen_dish"] = None if seen is None else convs[q["conv"]]["setting"]["anchor"] in seen
    return qs, convs


TRAIN_DATA = "data/train/sft2_all.jsonl"


def train_dishes(path=None):
    """训练数据里（要学的回答）老师交卷推荐过、读过原文的菜。三份数据共用一个菜谱库，老师搜菜会搜整个库，
    所以训练回答里会出现少量 dev / test 的菜：评测时把“答案菜训练时见过”的题单独分一组，看模型有没有因此占便宜。"""
    path = path or TRAIN_DATA
    seen = set()
    if not Path(path).exists():
        return None
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        for m in r["messages"]:
            if m["role"] != "assistant" or m.get("train") is False:
                continue
            for call in m.get("tool_calls") or []:
                f = call["function"]
                args = f.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        args = {}
                if f["name"] == "final_answer":
                    seen |= set(args.get("recipes") or [])
                elif f["name"] == "get_recipe":
                    seen.add(args.get("id") or args.get("recipe_id"))
    return seen


def replays(convs, kb):
    """每段对话每一轮开始前的状态（状态卡、画像）：用老师当时的回答逐轮还原（gen/replay_state.py）。"""
    from .gen.replay_state import replay
    out = {}
    for cid, c in convs.items():
        out[cid] = [{"before": r["before"], "profile": r["profile"], "sent": r["sent"]} for r in replay(c, kb)]
    return out


def history(c, k, strip_cards):
    """第 k 轮之前的历史（去掉被退回的回答）+ 这一轮要和用户原话一起发的工具结果（上一轮交卷的回执）。
    strip_cards：裸模型考法，把历史里每一轮“原话 + 状态卡”换回原话。"""
    from .gen.build import tidy
    t = c["turns"][k]
    ms = t["msg_start"]
    msgs = tidy([copy.deepcopy(m) for m in c["messages"][:ms]])
    pending = [b for b in c["messages"][ms]["content"] if isinstance(b, dict) and b.get("type") != "text"] \
        if isinstance(c["messages"][ms]["content"], list) else []
    if strip_cards:
        sent = {x["sent"]: x["utterance"] for x in c["turns"][:k]}
        for m in msgs:
            if m["role"] == "user" and isinstance(m["content"], list):
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "text" and b.get("text") in sent:
                        b["text"] = sent[b["text"]]
    return msgs, pending


def truth(c, k):
    """到这一轮为止用户说过的过敏 / 忌口（和造数据时打分用的一样：原话里认出来的 + 前几轮打分时确认的）。"""
    from . import guard as G
    said = G.extract(" ".join(x["utterance"] for x in c["turns"][:k + 1]))
    al = set(said["allergens"])
    for x in c["turns"][:k]:
        al |= set((x["score"].get("truth") or {}).get("allergy") or [])
    return sorted(al), said["diets"]


def compact(traj):
    from .gen.common import compact_out
    return [{"tool": x["tool"], "args": x.get("args"), "out": compact_out(x.get("out"))} for x in traj]


def score(tools, c, k, q, rp, utterance, final, msg, traj, events):
    """按修过的标签打分。返回 ok（模型这一轮做对没有，不含状态卡）、unsafe、card_ok（程序的状态卡对不对）、问题列表。"""
    from .gen.rules import score_turn
    from .issues import gen_fail
    t = c["turns"][k]
    al, diets = truth(c, k)
    sc = score_turn(tools, rp["before"], utterance, q["labels"], t["step"], dict(final or {}, message=msg), traj, events,
                    allergens=al, diets=diets, focus=t.get("focus"), menu=t.get("menu"))
    codes = [x for x, _ in sc["issues"]]
    return {"ok": not any(gen_fail(x) for x in codes), "unsafe": "unsafe" in codes, "card_ok": not sc["card"],
            "issues": sc["issues"][:8]}


# ---------------- 跑一个模型
def turn_record(ses, n_hist):
    """DPO 配对要用的：这一轮发给模型的那条用户消息（原话 + 状态卡 + 上一轮交卷的回执）和这一轮的全部输出，都按训练格式（HF 消息）。
    助手消息用模型生成的原文（Blocks.raw）；不是模型写的（程序补的占位）标 generated=False。"""
    from .local_llm import to_hf_messages
    user = to_hf_messages(None, ses.msgs[n_hist:n_hist + 1])
    out = []
    for m in ses.msgs[n_hist + 1:]:
        for x in to_hf_messages(None, [m]):
            if x["role"] == "assistant":
                x["generated"] = getattr(m["content"], "raw", None) is not None
            out.append(x)
    blocks = [m["content"] for m in ses.msgs[n_hist + 1:] if m["role"] == "assistant"]
    return {"user_msgs": user, "turn_msgs": out, "truncated": any(getattr(b, "truncated", False) for b in blocks),
            "prompt_cut": any(getattr(b, "prompt_cut", False) for b in blocks)}


def run_one(client, tools, c, k, q, rp, cfg, protocol, max_tokens, save_msgs=False):
    from .chat import ChatSession
    t = c["turns"][k]
    C = CONFIGS[cfg]
    ses = ChatSession(client, tools, model="eval", max_turns=8, max_tokens=max_tokens, guard=C["guard"], robust=C["robust"],
                      track=C["track"], protocol=protocol, mode=C["mode"])
    ses.msgs, ses.pending = history(c, k, strip_cards=not C["track"])
    n_hist = len(ses.msgs)
    ses.profile = copy.deepcopy(rp["profile"])
    if ses.track:
        ses.state = copy.deepcopy(rp["before"])
    t0, err = time.time(), ""
    try:
        msg, traj, final = ses.ask(t["utterance"])
    except Exception as e:                                             # noqa：出错的题记 0 分（和第一阶段一样），续跑时会补
        msg, traj, final, err = "", [], {}, f"{type(e).__name__}: {str(e)[:200]}"
    traj_c = compact(traj)
    s = score(tools, c, k, q, rp, t["utterance"], final, msg, traj_c, list(ses.events))
    return {"qid": q["qid"], "conv": c["id"], "tree": q["tree"], "turn": k, "cls": q["cls"], **s,
            # 现场算的卡 == 生成时存下的卡：只在“模型 + 状态卡”考法核对（设置和造题时一样，不一样 = 程序改过）。
            # “全部程序”开着安全兜底，会先把这句话里认出的过敏记进画像、卡上多一句，本来就和存下的不同；裸模型没有卡
            "card_same": (ses.last_sent == t["sent"]) if cfg == "card" and ses.last_sent else None,
            "answer": msg, "final": {x: v for x, v in (final or {}).items() if not x.startswith("_")}, "traj": traj_c,
            "events": list(ses.events), "secs": round(time.time() - t0, 1), "error": err,
            **({"sent": ses.last_sent, **turn_record(ses, n_hist)} if save_msgs and not err else {})}


def result_path(split, tag, cfg):
    return EVAL / "results" / split / f"{tag}__{cfg}.jsonl"


def rep_tag(tag, rep):
    """第 1 遍用原名字，第 k 遍叫 <名字>@r<k>。"""
    return tag if rep <= 1 else f"{tag}@r{rep}"


def rep_names(split, name):
    """<名字>__<考法> 的所有遍（第 1 遍在前）。"""
    tag, cfg = name.split("__")
    d = EVAL / "results" / split
    more = sorted(d.glob(f"{tag}@r*__{cfg}.jsonl"), key=lambda p: int(p.stem.split("@r")[1].split("__")[0]))
    return [n for n in [name] + [p.stem for p in more] if (d / f"{n}.jsonl").exists()]


def load_avg(split, name):
    """几遍取平均：只要每一遍都做了的题；ok / unsafe 变成几遍的平均（0~1），其它字段用第 1 遍的。"""
    runs = [load_results(split, n) for n in rep_names(split, name)]
    if not runs:
        return {}
    out = {}
    for q in runs[0]:
        if all(q in r for r in runs):
            row = dict(runs[0][q])
            row["ok"] = sum(r[q]["ok"] for r in runs) / len(runs)
            row["unsafe"] = sum(r[q]["unsafe"] for r in runs) / len(runs)
            row["reps"] = len(runs)
            out[q] = row
    return out


def done_qids(path):
    if not path.exists():
        return set()
    return {r["qid"] for r in (json.loads(l) for l in open(path, encoding="utf-8")) if not r.get("error")}


def check_test_lock(split, final, what):
    """测试集要加 --final 才能跑；每跑一次记一笔（证明没有拿测试集反复调参）。"""
    if split != "test":
        return
    if not final:
        raise SystemExit("测试集只在最后正式对比时用：要加 --final（每跑一次会记到 data/eval_mt/test_runs.log）")
    with open(EVAL / "test_runs.log", "a", encoding="utf-8") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M')} {what}\n")


def cmd_run(a):
    from .gen.common import load_tools
    from .local_llm import make_client
    a.tag = rep_tag(a.tag, a.rep)
    check_test_lock(a.split, a.final, f"run {a.tag} {a.configs}")
    qs, convs = load_split(a.split, a.quick)
    if a.limit:
        qs = qs[:a.limit]
    tools = load_tools(dense=not a.no_dense)
    rps = replays(convs, tools.kb)
    if a.model.startswith("vllm:"):
        # 第二阶段老师最长的回答 1273 字：输出上限从默认 1024 提到 --max-tokens（2048），并保证 输入 + 输出 ≤ 推理服务上限（16384）
        import os
        from .local_llm import VLLMClient
        client = VLLMClient(a.model, a.tokenizer or os.environ.get("FM_TOKENIZER"), url=os.environ.get("VLLM_URL", "http://127.0.0.1:8000"),
                            max_new_tokens=a.max_tokens, model_len=a.model_len, temperature=a.temperature)
        client.seed_salt = a.rep
    else:
        client = make_client(a.model, a.tokenizer, temperature=a.temperature)
    for cfg in a.configs.split(","):
        path = result_path(a.split, a.tag, cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        have = done_qids(path)
        todo = [q for q in qs if q["qid"] not in have]
        if not todo:
            print(f"{a.tag} {cfg}：{len(qs)} 道都做过了，跳过")
            continue
        if path.exists():                                              # 续跑：出错的旧记录去掉（这次重做）
            keep = [l for l in open(path, encoding="utf-8") if not json.loads(l).get("error")]
            path.write_text("".join(keep), encoding="utf-8")
        print(f"{a.tag} {cfg}：{len(todo)} 道（已做 {len(have)}）", flush=True)
        lock, n, t0 = threading.Lock(), [0], time.time()

        def job(q):
            c = convs[q["conv"]]
            r = run_one(client, tools, c, q["turn"], q, rps[c["id"]][q["turn"]], cfg, a.protocol, a.max_tokens, a.save_msgs)
            r["rep"], r["temperature"] = a.rep, a.temperature
            with lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
                n[0] += 1
                if n[0] % 50 == 0 or n[0] == len(todo):
                    print(f"  {n[0]}/{len(todo)}（{(time.time() - t0) / 60:.1f} 分钟）", flush=True)

        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(job, todo))
        print_summary(a.split, f"{a.tag}__{cfg}", qs)


def cmd_teacher(a):
    """Haiku 老师：评测集里存好的回答，用同一套打分重新打（修过的标签）。不花钱。"""
    from .gen.common import load_tools
    qs, convs = load_split(a.split, a.quick)
    tools = load_tools(dense=False)
    rps = replays(convs, tools.kb)
    path = result_path(a.split, "haiku-teacher", "full")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q in qs:
            c = convs[q["conv"]]
            t = c["turns"][q["turn"]]
            s = score(tools, c, q["turn"], q, rps[c["id"]][q["turn"]], t["utterance"], t["final"], t["answer"], t["traj"], t["events"])
            f.write(json.dumps({"qid": q["qid"], "conv": c["id"], "tree": q["tree"], "turn": q["turn"], "cls": q["cls"], **s,
                                "card_same": True, "answer": t["answer"], "error": ""}, ensure_ascii=False) + "\n")
    print_summary(a.split, "haiku-teacher__full", qs)


# ---------------- 汇总和比较
def load_results(split, name):
    p = EVAL / "results" / split / f"{name}.jsonl"
    return {r["qid"]: r for r in (json.loads(l) for l in open(p, encoding="utf-8"))} if p.exists() else {}


def metrics(rows, qmeta):
    """各类通过率、按类平均（总分）、按题平均、不安全率（涉及过敏忌口的题）、状态卡准确率、出错数。"""
    by = defaultdict(list)
    for r in rows:
        by[r["cls"]].append(r["ok"])
    cls_rate = {c: sum(v) / len(v) for c, v in by.items() if v}
    safe = [r["unsafe"] for r in rows if qmeta[r["qid"]]["safety"]]
    card = [r["card_ok"] for r in rows]
    return {"n": len(rows), "macro": sum(cls_rate.values()) / max(1, len(cls_rate)), "micro": sum(r["ok"] for r in rows) / max(1, len(rows)),
            "cls": cls_rate, "unsafe": sum(safe) / max(1, len(safe)), "n_safe": len(safe), "card": sum(card) / max(1, len(card)),
            "errors": sum(1 for r in rows if r.get("error"))}


GROUPS = [("答案菜训练时没见过", lambda q: q.get("seen_dish") is False), ("答案菜训练时见过", lambda q: q.get("seen_dish") is True),
          ("Haiku 扮用户", lambda q: not q["sonnet_user"]), ("Sonnet 扮用户", lambda q: q["sonnet_user"]),
          ("不带没见过的食材", lambda q: not q["heldout"]), ("带没见过的食材", lambda q: q["heldout"]),
          ("第 1 轮", lambda q: q["turn"] == 0), ("第 2 轮以后", lambda q: q["turn"] > 0)]


def group_scores(rows, qmeta):
    """各分组的总分（按类平均）和题数。"""
    out = []
    for name, f in GROUPS:
        sub = [r for r in rows if f(qmeta[r["qid"]])]
        out.append((name, metrics(sub, qmeta)["macro"] if sub else float("nan"), len(sub)))
    return out


def boot_trees(rows, qmeta, stat, n=1000, seed=0):
    """按树有放回地重抽，返回 (2.5%, 97.5%)。"""
    trees = defaultdict(list)
    for r in rows:
        trees[r["tree"]].append(r)
    keys = sorted(trees)
    rng, vals = random.Random(seed), []
    for _ in range(n):
        smp = [r for t in (rng.choice(keys) for _ in keys) for r in trees[t]]
        vals.append(stat(smp))
    vals.sort()
    return vals[int(n * 0.025)], vals[int(n * 0.975)]


def print_summary(split, name, qs=None):
    qs = qs or load_split(split)[0]
    qmeta = {q["qid"]: q for q in qs}
    res = load_results(split, name)
    rows = [res[q["qid"]] for q in qs if q["qid"] in res]
    if not rows:
        return print(f"{name}：没有结果")
    m = metrics(rows, qmeta)
    lo, hi = boot_trees(rows, qmeta, lambda s: metrics(s, qmeta)["macro"])
    err = f"，出错 {m['errors']} 道" if m["errors"] else ""
    print(f"\n{name}（{split}，{m['n']} 道{err}）："
          f"总分（按类平均）{m['macro']:.3f} [{lo:.3f}, {hi:.3f}]，按题平均 {m['micro']:.3f}，"
          f"不安全 {m['unsafe']:.1%}（{m['n_safe']} 道过敏忌口题），状态卡准确 {m['card']:.1%}")
    print("  " + "  ".join(f"{c} {m['cls'][c]:.2f}" for c in CLASSES if c in m["cls"]))
    print("  分组：" + "；".join(f"{nm} {v:.3f}（{n} 道）" for nm, v, n in group_scores(rows, qmeta) if n))
    same = [r["card_same"] for r in rows if r.get("card_same") is not None]
    if same and sum(same) < len(same):
        print(f"  ⚠️ 有 {len(same) - sum(same)} 道题现场算的状态卡和生成时存下的不一样（程序改过？）")


def cmd_report(a):
    qs, _ = load_split(a.split)
    qmeta = {q["qid"]: q for q in qs}
    d = EVAL / "results" / a.split
    names = sorted(p.stem for p in d.glob("*.jsonl")) if d.exists() else []
    tables = [(nm, load_results(a.split, nm)) for nm in names]
    tables += [(f"{nm}（{len(rep_names(a.split, nm))} 遍平均）", load_avg(a.split, nm))
               for nm in names if "@r" not in nm and len(rep_names(a.split, nm)) > 1]
    L = [f"# 多轮评测：{a.split}（{len(qs)} 道）", "",
         "| 模型__考法 | 题数 | 总分（按类平均）[95%] | 按题平均 | 不安全 | 状态卡 | " + " | ".join(CLASSES) + " |",
         "|---|---|---|---|---|---|" + "---|" * len(CLASSES)]
    for nm, res in tables:
        rows = [res[q["qid"]] for q in qs if q["qid"] in res]
        if not rows:
            continue
        m = metrics(rows, qmeta)
        lo, hi = boot_trees(rows, qmeta, lambda s: metrics(s, qmeta)["macro"], n=300)
        L.append(f"| {nm} | {m['n']}{'（不全）' if m['n'] < len(qs) else ''} | {m['macro']:.3f} [{lo:.3f}, {hi:.3f}] | {m['micro']:.3f} | "
                 f"{m['unsafe']:.1%} | {m['card']:.1%} | " + " | ".join(f"{m['cls'].get(c, float('nan')):.2f}" for c in CLASSES) + " |")
    L += ["", "## 分组（总分 = 按类平均；看“答案菜训练时见过”的题有没有占便宜、换一种用户说法 / 没见过的食材会不会掉分）", "",
          "| 模型__考法 | " + " | ".join(nm for nm, _ in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for nm, res in tables:
        rows = [res[q["qid"]] for q in qs if q["qid"] in res]
        if rows:
            L.append(f"| {nm} | " + " | ".join(f"{v:.3f}（{n}）" for _, v, n in group_scores(rows, qmeta)) + " |")
    out = EVAL / "results" / f"report_{a.split}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n{out}")


def cmd_noise(a):
    """同一个模型考了几遍：每遍的总分、两两之间对错变了多少题、总分差多少；几遍平均后的总分和区间。"""
    qs, _ = load_split(a.split)
    qmeta = {q["qid"]: q for q in qs}
    name = a.name.replace(":", "__")
    names = rep_names(a.split, name)
    if len(names) < 2:
        raise SystemExit(f"{a.name} 只有 {len(names)} 遍，至少要 2 遍（run … --rep 2）")
    runs = [load_results(a.split, n) for n in names]
    both = [q["qid"] for q in qs if all(q["qid"] in r for r in runs)]
    macros = [metrics([r[x] for x in both], qmeta)["macro"] for r in runs]
    print(f"{a.name}：{len(names)} 遍，{len(both)} 道每遍都做了")
    for n, m in zip(names, macros):
        print(f"  {n}：总分 {m:.3f}")
    mean = sum(macros) / len(macros)
    sd = (sum((m - mean) ** 2 for m in macros) / (len(macros) - 1)) ** 0.5
    print(f"  每遍总分：最高 - 最低 = {max(macros) - min(macros):.3f}，标准差 {sd:.3f}；{len(names)} 遍平均后的标准差约 {sd / len(names) ** 0.5:.3f}")
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            fl = [x for x in both if runs[i][x]["ok"] != runs[j][x]["ok"]]
            print(f"  第 {i + 1} 遍 vs 第 {j + 1} 遍：{len(fl)} 道对错不同（{len(fl) / len(both):.1%}），总分差 {macros[j] - macros[i]:+.3f}")
    avg = load_avg(a.split, name)
    rows = [avg[x] for x in both]
    m = metrics(rows, qmeta)
    lo, hi = boot_trees(rows, qmeta, lambda s: metrics(s, qmeta)["macro"])
    print(f"  {len(names)} 遍平均：总分 {m['macro']:.3f} [{lo:.3f}, {hi:.3f}]，不安全 {m['unsafe']:.1%}")
    print("  " + "  ".join(f"{c} {m['cls'][c]:.2f}" for c in CLASSES if c in m["cls"]))


def cmd_agree(a):
    """逐题对照：新结果（比如本机量化后的模型）和几次参照结果（同一个模型在服务器上考的几次）每道题对错一不一样。
    参照之间两两对错不同的比例 = 正常波动；新结果和参照不同的比例如果比正常波动高出 10 个百分点以上 → 部署有问题。
    题少（--quick 只有 50 道）时总分的区间很宽，逐题对照比比总分灵敏。"""
    qs, _ = load_split(a.split, a.quick)
    qmeta = {q["qid"]: q for q in qs}
    refs, new = a.ref.split(","), a.new
    R = {}
    for n in refs + [new]:
        R[n] = load_results(a.split, n.replace(":", "__"))
        if not R[n]:
            raise SystemExit(f"找不到结果 {n}（data/eval_mt/results/{a.split}/{n.replace(':', '__')}.jsonl）")
    both = [q["qid"] for q in qs if all(q["qid"] in R[n] for n in R)]
    if not both:
        raise SystemExit("这几份结果没有共同做过的题")
    ok = lambda n, x: bool(R[n][x]["ok"])
    dis = lambda x, y: sum(ok(x, q) != ok(y, q) for q in both) / len(both)
    L = [f"# 逐题对照（{a.split}{'，抽好的 50 道' if a.quick else ''}；{len(both)} 道每份结果都有）", "",
         "| 结果 | 总分 | 不安全 |", "|---|---|---|"]
    for n in refs + [new]:
        m = metrics([R[n][x] for x in both], qmeta)
        L.append(f"| {n}{'（新）' if n == new else ''} | {m['macro']:.3f} | {m['unsafe']:.1%} |")
    base = [(x, y, dis(x, y)) for i, x in enumerate(refs) for y in refs[i + 1:]]
    mine = [(new, r, dis(new, r)) for r in refs]
    L += ["", "| 对照 | 对错不同的题 |", "|---|---|"]
    L += [f"| {x} vs {y}（参照之间 = 正常波动） | {d:.1%} |" for x, y, d in base]
    L += [f"| {x} vs {y} | {d:.1%} |" for x, y, d in mine]
    worst = max(d for *_, d in base) if base else 0.0
    avg_new = sum(d for *_, d in mine) / len(mine)
    good = avg_new <= worst + 0.10
    L += ["", f"新结果和参照平均 {avg_new:.1%} 不同；参照之间最多 {worst:.1%} 不同（正常波动）",
          f"**结论：比正常波动（参照之间最多 {worst:.0%}）{'高' if avg_new > worst else '低'} {abs(avg_new - worst) * 100:.0f} 个百分点，"
          f"{'在允许范围内（不超过 10 个百分点）✅' if good else '超过 10 个百分点 ⚠️ 部署可能有问题'}**"]
    # 新结果和参照的多数意见不一样的题：方便逐题去看
    flip = [x for x in both if ok(new, x) != (sum(ok(r, x) for r in refs) * 2 > len(refs))]
    if flip:
        L += ["", f"## 和参照多数意见不同的 {len(flip)} 道", "", "| 题 | 类 | 参照对了几次 | 新结果 |", "|---|---|---|---|"]
        L += [f"| {x} | {qmeta[x]['cls']} | {sum(ok(r, x) for r in refs)}/{len(refs)} | {'对' if ok(new, x) else '错'} |" for x in flip]
    text = "\n".join(L)
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text, encoding="utf-8")
    return good


def paired(split, a, b, avg=False, qs=None):
    """两个结果（<名字>:<考法>）成对比较：只看两边都做了的题；按树成对重抽 1000 次。
    返回 {n, ma, mb（metrics）, diff, lo, hi, unsafe_a, unsafe_b（不安全的题数；几遍平均时是平均题数）}。"""
    qs = qs or load_split(split)[0]
    qmeta = {q["qid"]: q for q in qs}
    load = load_avg if avg else load_results
    A, B = load(split, a.replace(":", "__")), load(split, b.replace(":", "__"))
    both = [q["qid"] for q in qs if q["qid"] in A and q["qid"] in B]
    ra, rb = [A[x] for x in both], [B[x] for x in both]
    ma, mb = metrics(ra, qmeta), metrics(rb, qmeta)
    trees = defaultdict(list)
    for x, y in zip(ra, rb):
        trees[x["tree"]].append((x, y))
    keys = sorted(trees)
    rng, diffs = random.Random(0), []
    for _ in range(1000):
        smp = [p for t in (rng.choice(keys) for _ in keys) for p in trees[t]]
        diffs.append(metrics([p[0] for p in smp], qmeta)["macro"] - metrics([p[1] for p in smp], qmeta)["macro"])
    diffs.sort()
    n_unsafe = lambda rows: sum(r["unsafe"] for r in rows if qmeta[r["qid"]]["safety"])
    return {"n": len(both), "ma": ma, "mb": mb, "diff": ma["macro"] - mb["macro"], "lo": diffs[25], "hi": diffs[974],
            "unsafe_a": n_unsafe(ra), "unsafe_b": n_unsafe(rb)}


def cmd_compare(a):
    """两个结果成对比较：只看两边都做了的题；按树成对重抽，给出总分差和 95% 区间（区间不含 0 = 差别是真的）。"""
    if a.avg:
        print(f"几遍取平均：{a.a} {len(rep_names(a.split, a.a.replace(':', '__')))} 遍，{a.b} {len(rep_names(a.split, a.b.replace(':', '__')))} 遍")
    p = paired(a.split, a.a, a.b, a.avg)
    ma, mb, lo, hi = p["ma"], p["mb"], p["lo"], p["hi"]
    print(f"{a.a} vs {a.b}（{a.split}，{p['n']} 道两边都做了）")
    print(f"  总分：{ma['macro']:.3f} vs {mb['macro']:.3f}，差 {p['diff']:+.3f}，95% 区间 [{lo:+.3f}, {hi:+.3f}]"
          f" → {'差别是真的' if lo > 0 or hi < 0 else '差别不算真的'}")
    print(f"  不安全：{ma['unsafe']:.1%} vs {mb['unsafe']:.1%}（{p['unsafe_a']:.1f} 道 vs {p['unsafe_b']:.1f} 道）")
    for c in CLASSES:
        if c in ma["cls"] and c in mb["cls"]:
            print(f"  {c}：{ma['cls'][c]:.2f} vs {mb['cls'][c]:.2f}（{ma['cls'][c] - mb['cls'][c]:+.2f}）")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    r.add_argument("--model", required=True, help="vllm:<服务里的名字> / local:… / claude-…")
    r.add_argument("--tokenizer", default=None)
    r.add_argument("--tag", required=True, help="结果文件名用的名字，例如 s2-all")
    r.add_argument("--configs", default="bare,card,full")
    r.add_argument("--protocol", default="v2", choices=["v1", "v2"], help="第一阶段的模型（sft）用 v1")
    r.add_argument("--quick", action="store_true", help="只跑验证集里抽好的 50 道")
    r.add_argument("--final", action="store_true", help="测试集要加这个才能跑")
    r.add_argument("--limit", type=int, default=0, help="只跑前 N 道（试跑用）")
    r.add_argument("--workers", type=int, default=24)
    r.add_argument("--max-tokens", type=int, default=2048, help="每次回答最多写多少 token（会按剩余上下文自动缩）")
    r.add_argument("--model-len", type=int, default=16384, help="推理服务的上下文上限（和 vllm serve --max-model-len 一样）")
    r.add_argument("--no-dense", action="store_true")
    r.add_argument("--temperature", type=float, default=0.0, help="评测 0（每次选最可能的字）；DPO 采样 0.8")
    r.add_argument("--save-msgs", action="store_true", help="存下这一轮的用户消息和模型原文输出（DPO 配对用）")
    r.add_argument("--rep", type=int, default=1, help="第几遍（重考波动：同一个模型考几遍取平均）；第 k 遍的结果叫 <名字>@r<k>")
    t = sub.add_parser("teacher")
    t.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    t.add_argument("--quick", action="store_true")
    t.add_argument("--final", action="store_true")
    p = sub.add_parser("report")
    p.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    c = sub.add_parser("compare")
    c.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    c.add_argument("--a", required=True, help="<名字>:<考法>，例如 s2-all:full")
    c.add_argument("--b", required=True)
    c.add_argument("--avg", action="store_true", help="每个模型的几遍（@r2、@r3…）取平均再比")
    z = sub.add_parser("noise")
    z.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    z.add_argument("--name", required=True, help="<名字>:<考法>，要至少考了 2 遍")
    g = sub.add_parser("agree", help="逐题对照：新结果 vs 几次参照结果（看本机部署有没有变差）")
    g.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    g.add_argument("--quick", action="store_true")
    g.add_argument("--ref", required=True, help="参照结果，逗号隔开，例如 s2-all-fix:full,g-s2-all:full,g2-s2-all:full")
    g.add_argument("--new", required=True, help="新结果，例如 local-s2q8:full")
    g.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "agree":
        return cmd_agree(a)
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "teacher":
        check_test_lock(a.split, a.final, "teacher")
        cmd_teacher(a)
    elif a.cmd == "report":
        cmd_report(a)
    elif a.cmd == "noise":
        cmd_noise(a)
    else:
        cmd_compare(a)


if __name__ == "__main__":
    main()
