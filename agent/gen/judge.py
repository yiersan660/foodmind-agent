"""第二阶段造数据 ④：评审（走批量接口，五折）。
评审不直接打“忠实 / 回应”分，而是【逐条列出错误】（类型、严重程度、回答里的原句），再由程序判合格：
  - 引用的原句在回答（漏回应类：或用户原话）里找不到 → 这条作废（挡掉评审凭空编出来的毛病）
  - 没有“严重 / 明显”的错误，且清楚、自然两项 ≥ 3 → 合格
  - 擅自换菜、编造菜名、把没查到说成查到、过敏没处理（严重 / 明显）→ 严重错误：这段对话从这一轮截断（见 select.py）
分几步（--stages，按顺序；后面的步骤等前面收齐再提交）：
  haiku       Haiku 评所有要评的轮次
  sonnet_all  Sonnet 也评全部（校准用）
  audit       Sonnet 抽查约 80 段：每类随机约 5 段 + Haiku 拿不准的 + Sonnet 扮演用户的对话
  review      Sonnet 复核 Haiku 判合格、但拿不准的轮次（自己标了没把握，或只有一条“明显”错误）
  haiku_rest  Haiku 补评：第一次因为预算没评完的轮次
用法：
  python -m agent.gen.judge --name main --wait 60                 # 默认 haiku,audit
  python -m agent.gen.judge --name main --stages haiku,audit,review --wait 60
  python -m agent.gen.judge --name main --items calib.json --stages haiku,sonnet_all --out calib.jsonl   # 只评指定的轮次
结果：data/gen/<名字>/judge.jsonl（每行一轮：哪一步、哪个模型、错误清单、是否合格、是否严重）。"""
import argparse, json, random, re, shutil, time
from .common import GEN, HAIKU, SONNET, Ledger, cost, anthropic_client, append_jsonl, read_jsonl, forced_tool, tool_choice_for, must_call, tool_input, clip, load_kb, unique_ids
from .select import to_judge

TYPES = ["和原文矛盾", "编造菜名", "编造原文数字", "把没查到说成查到", "擅自换菜", "漏回应", "过敏没处理", "推荐不符", "大段重复", "其它"]
SEVERE_TYPES = {"编造菜名", "把没查到说成查到", "擅自换菜", "过敏没处理"}      # 后面的轮次可能顺着这个错说下去：截断
QUOTE_USER_OK = {"漏回应", "过敏没处理"}                                          # 这两类可以引用用户原话
LEVELS = ["严重", "明显", "轻微"]
GRADE = {"name": "grade", "description": "提交对这一轮助手回答的评审。", "input_schema": {"type": "object", "properties": {
    "violations": {"type": "array", "description": "找到的错误，一条一个；没有就空列表", "items": {"type": "object", "properties": {
        "type": {"type": "string", "enum": TYPES}, "severity": {"type": "string", "enum": LEVELS},
        "quote": {"type": "string", "description": "回答里出问题的原句（照抄 10~40 字）；漏回应 / 过敏没处理可以照抄用户的原话"},
        "why": {"type": "string", "description": "一句话说明错在哪"}}, "required": ["type", "severity", "quote", "why"]}},
    "clear": {"type": "integer", "description": "清楚简洁 1-5"}, "natural": {"type": "integer", "description": "自然 1-5"},
    "confident": {"type": "boolean", "description": "你对这次评审有把握吗"}},
    "required": ["violations", "clear", "natural", "confident"]}}
SYSTEM = """你是做菜助手对话的评审。只评“这一轮助手的回答”：先逐条找出它的错误，再给“清楚”“自然”两项打分，然后调用 grade 提交。
错误类型（type）只能从下面选：
- 和原文矛盾：做法、时间、温度、用量、食材和资料里的菜谱原文对不上（说“原文写的是…”却对不上也算）
- 编造菜名：点名推荐 / 讲解的菜不在资料里（这一轮的检索结果、读过的原文、前几轮给过的菜都算资料）
- 编造原文数字：把资料里没有的具体数字说成是原文写的
- 把没查到说成查到：资料显示没有 / 没查，回答却说查到了；或者资料里有，回答却说没有
- 擅自换菜：用户在改 / 问正在聊的菜，回答却换成了别的菜（先说明这道改不了、再推荐别的，不算）
- 漏回应：用户这句话里问的事、补充的食材或要求、前面提过的要求（如“说短点”）没有回应
- 过敏没处理：推荐或讲解的菜含用户说过的过敏 / 忌口，或者没有回应用户刚说的过敏
- 推荐不符：推荐的菜没用上用户的食材、用了用户不要 / 没有的东西、或要用用户没有的厨具，回答也没说明
- 大段重复：大段照抄上一轮，用户这句话的新内容没体现
- 其它：上面都不是、但会让用户用不了这个回答的问题
严重程度（severity）：严重 = 回答不能用或有安全问题；明显 = 用户会察觉、影响使用；轻微 = 小瑕疵，不影响使用。
quote：回答里出问题的原句，照抄 10~40 个字；“漏回应”“过敏没处理”可以照抄用户的原话。找不到原句的错误不要写。
下面这些是事先规定好的回答格式，【不算错误，不要写】：
- 菜谱卡开头的“⏱ 时间｜🔥 难度｜🍽 人份”：原文没写时按经验估算；
- 带“约 / 参考 / 按经验 / 大概”的数字和做法（原文写“适量 / 少许”或没写量时给出“约 Xg”，就是规定的写法）；原文有具体数字时必须一致；
- 💡 小贴士、⚠️ 易错点、常识性技巧，只要不和原文冲突、不冒充原文；
- 用户有过敏 / 忌口、而菜谱有没能识别的原料时，提醒“有未解析的原料，需要你自己确认”（必须的安全提示）；
- 没回应“嗨 / 你好”这类开场客套。
clear 清楚简洁 1-5：结构清楚、没有废话，没有“库里 / 数据库 / 已检查为安全 / 同上”、工具名、英文字段名这类系统用语。
natural 自然 1-5：像一个懂做菜的朋友在微信里说话。
没有错误时 violations 填空列表。拿不准时 confident 填 false。"""


def _norm(x):
    return re.sub(r"[\s*`#>“”\"'‘’「」【】（）()，,。.！!？?：:；;、~～…\-—]+", "", x or "")


def grade_of(raw, answer, utterance):
    """评审交上来的 → 整理好的结果：核对引用的原句、算合格 / 严重 / 拿不准。"""
    raw = dict(raw or {})
    vs = raw.get("violations")
    if isinstance(vs, str):
        try:
            vs = json.loads(vs)
        except Exception:
            vs = []
    kept, dropped = [], 0
    ans, utt = _norm(answer), _norm(utterance)
    for v in vs if isinstance(vs, list) else []:
        if not isinstance(v, dict):
            dropped += 1
            continue
        q = _norm(v.get("quote"))
        ok_src = q and (q in ans or (v.get("type") in QUOTE_USER_OK and q in utt))
        if len(q) < 2 or not ok_src or v.get("type") not in TYPES or v.get("severity") not in LEVELS:
            dropped += 1
            continue
        kept.append({k: v.get(k) for k in ("type", "severity", "quote", "why")})
    clear, natural = int(raw.get("clear") or 0), int(raw.get("natural") or 0)
    major = [v for v in kept if v["severity"] in ("严重", "明显")]
    s = {"violations": kept, "dropped": dropped, "clear": clear, "natural": natural, "confident": bool(raw.get("confident", True))}
    return {"scores": s, "pass": not major and clear >= 3 and natural >= 3,
            "severe": any(v["type"] in SEVERE_TYPES for v in major),
            "borderline": (not s["confident"]) or (len(major) == 1 and major[0]["severity"] == "明显")}


_KB = None                                                        # 测试时可以换成假的知识库


def kb():
    """评审时从知识库取完整菜谱（存下来的轨迹为了省地方截短过）。"""
    return _KB if _KB is not None else load_kb()


def recipe_text(rid, n=3500):
    r = kb().recs.get(rid)
    if not r:
        return None
    steps = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(r.get("steps") or []))
    return clip(f"「{r.get('name')}」\n用料：{'；'.join(str(x) for x in r.get('raw_ingredients') or [])}\n步骤：\n{steps}", n)


def ing_names(rid, n=12):
    r = kb().recs.get(rid) or {}
    return "、".join(list(dict.fromkeys(i["name"] for i in r.get("ingredients", []) if i.get("name")))[:n])


def _read_ids(turn):
    ids = []
    for s in turn["traj"]:
        o, a = s.get("out") or {}, s.get("args") or {}
        if s["tool"] in ("get_recipe", "_program_read"):
            rid = (o.get("id") if isinstance(o, dict) else None) or a.get("recipe_id")
            if rid:
                ids.append(rid)
    return ids


def constraints(conv, k):
    st = conv.get("setting") or {}
    st = st if isinstance(st, dict) else {}
    al = list(st.get("allergens") or []) + list(st.get("diets") or [])
    for t in conv["turns"][:k + 1]:
        al += (t.get("score") or {}).get("truth", {}).get("allergy") or []
    return "、".join(dict.fromkeys(str(x) for x in al)) or "没有"


def evidence(conv, k):
    """给评审对照的资料：这一轮的工具结果（检索结果带每道菜的食材表）+ 这一轮和前几轮读过的菜谱原文（完整）+ 前面推荐过的菜。"""
    turn = conv["turns"][k]
    out = []
    for s in turn["traj"]:
        t, o = s["tool"], s.get("out") or {}
        if t in ("get_recipe", "_program_read") and isinstance(o, dict):
            out.append(f"读取菜谱「{o.get('name')}」原文（全文见下面“菜谱原文”）")
        elif t in ("search_recipes", "search_by_name", "_program_search"):
            res = (o.get("recipes") or o.get("results") or []) if isinstance(o, dict) else []
            lv = f"（判断：{o.get('level')}）" if isinstance(o, dict) and o.get("level") else ""
            rows = [f"  - {r.get('name')}（食材：{ing_names(r.get('id')) or '—'}）" + (f"［{r['verdict']}］" if r.get("verdict") else "")
                    for r in res[:8] if isinstance(r, dict)]
            out.append(f"{t}({clip(s.get('args'), 100)}){lv} → " + ("\n" + "\n".join(rows) if rows else "没有结果"))
        elif t == "scale_recipe":
            out.append(f"{t}({clip(s.get('args'), 80)}) → {clip(o, 1200)}")
        elif t in ("substitute", "check_allergen", "update_profile"):
            out.append(f"{t}({clip(s.get('args'), 80)}) → {clip(o, 300)}")
    now = _read_ids(turn)
    earlier = [rid for t in conv["turns"][:k] for rid in _read_ids(t)]
    focus = [turn["focus"][0]] if turn.get("focus") else []
    ids = list(dict.fromkeys(now + focus + earlier[::-1]))[:3]
    texts = [f"（{'这一轮读的' if rid in now else '前几轮读过的'}）" + recipe_text(rid) for rid in ids if recipe_text(rid)]
    shown = [rid for t in conv["turns"][:k] for rid in (t.get("final") or {}).get("recipes") or []]
    shown = [rid for rid in dict.fromkeys(shown) if rid in kb().recs][:8]
    return ("\n".join(out) or "（这一轮没有调用工具）") + \
        ("\n\n【菜谱原文】\n" + "\n\n".join(texts) if texts else "") + \
        ("\n\n【前几轮给过的菜】\n" + "\n".join(f"  - {kb().recs[r]['name']}（食材：{ing_names(r)}）" for r in shown) if shown else "")


def prompt(conv, k):
    t = conv["turns"][k]
    prev = conv["turns"][k - 1] if k else None
    said = [x["utterance"] for x in conv["turns"][:k]]
    p = (f"【前面几轮用户说过的话】\n" + "\n".join(f"- {u}" for u in said) + "\n\n" if len(said) > 1 else "") + \
        (f"【上一轮】\n用户：{prev['utterance']}\n助手：{clip(prev['answer'], 1200)}\n\n" if prev else "") + \
        f"【用户说过的过敏 / 忌口】{constraints(conv, k)}\n" + \
        f"【用户这一轮说】{t['utterance']}\n【这句话实际在做什么（标注）】{clip(t['labels'], 300)}\n" + \
        f"【资料】\n{evidence(conv, k)}\n\n【助手这一轮的回答】\n{clip(t['answer'], 2500)}"
    return p


todo_turns = to_judge                                            # 要评审的轮次：见 select.py
STAGE_MODEL = {"haiku": "haiku", "haiku_rest": "haiku", "sonnet_all": "sonnet", "audit": "sonnet", "review": "sonnet"}


def cid(stage, conv, k):
    return f"{stage}__{conv['id']}__{k}"


def parse_cid(x):
    stage, conv, k = x.split("__")
    return stage, conv, int(k)


def est_cost(model, text):
    """按实际账单校准过的估算（2026-11-30：Claude 的分词器上中文约 1.3 个 token / 字；新评审要写错误清单，输出约 600 token）。
    之前按 0.8 个 token / 字、输出 300 估，Sonnet 实际花费是估算的约 1.7 倍。"""
    tok = (len(SYSTEM) + len(text)) * 1.3
    return cost(model, {"input_tokens": tok, "output_tokens": 600}, batch=True)


def _model(stage):
    return (HAIKU, "haiku_judge") if STAGE_MODEL[stage] == "haiku" else (SONNET, "sonnet_judge")


def record(conv, k, stage, raw_scores):
    t = conv["turns"][k]
    g = grade_of(raw_scores, t["answer"], t["utterance"])
    return {"conv": conv["id"], "turn": k, "stage": stage, "judge": STAGE_MODEL[stage], **g}


def submit(raw, ledger, stage, items, state):
    model, bucket = _model(stage)
    reqs, est = [], 0.0
    for c, k in items:
        p = prompt(c, k)
        e = est_cost(model, p)
        if est + e > ledger.left(bucket):
            print(f"  [预算] {stage} 只够评 {len(reqs)} 轮（剩 ${ledger.left(bucket):.2f}），其余不评")
            break
        est += e
        reqs.append({"custom_id": cid(stage, c, k), "params": {
            "model": model, "max_tokens": 900, "system": must_call(model, SYSTEM, "grade"), "tools": [GRADE],
            "tool_choice": tool_choice_for(model, "grade"), "messages": [{"role": "user", "content": p}]}})
    if not reqs:                                                  # 没有要评的（或预算不够）：记一笔空批次，免得一直等它
        state["batches"].append({"id": None, "stage": stage, "n": 0, "est": 0, "collected": True})
        print(f"  {stage}：没有要评的轮次")
        return
    for i in range(0, len(reqs), 5000):                            # 批量接口一批最多 1 万条：分几批交
        b = raw.messages.batches.create(requests=reqs[i:i + 5000])
        state["batches"].append({"id": b.id, "stage": stage, "n": len(reqs[i:i + 5000]), "collected": False})
    print(f"  已提交 {stage} {len(reqs)} 轮（预计 ${est:.3f}）")


def collect(raw, ledger, out, state, by_id):
    for b in state["batches"]:
        if b["collected"]:
            continue
        info = raw.messages.batches.retrieve(b["id"])
        if info.processing_status != "ended":
            continue
        model, bucket = _model(b["stage"])
        n, failed = 0, 0
        for r in raw.messages.batches.results(b["id"]):
            if r.result.type != "succeeded":
                failed += 1
                continue
            m = r.result.message
            ledger.add(bucket, cost(model, getattr(m, "usage", None), batch=True))
            sc = tool_input(m.content, "grade")
            stage, conv, k = parse_cid(r.custom_id)
            if not sc or conv not in by_id:                              # 没交结果：跳过（可以再用 --sync 补评）
                failed += 1
                continue
            append_jsonl(out, record(by_id[conv], k, stage, sc))
            n += 1
        b["collected"] = True
        b["failed"] = failed
        print(f"  收回 {b['stage']} {n} 轮" + (f"（{failed} 轮没评成，这几轮不学）" if failed else ""))


def audit_pick(convs, graded, n_random=5, n_border=30, n_sonnet_user=20, seed=0):
    """Sonnet 抽查哪些轮：每类随机 n_random 段 + Haiku 拿不准的 + Sonnet 用户的对话。按“段”抽，抽中的段里要评的轮次全评。"""
    rng = random.Random(seed)
    by_id = {c["id"]: c for c in convs}
    h = {(g["conv"], g["turn"]): g for g in graded if g["judge"] == "haiku"}
    pick, by_cls = set(), {}
    for c in convs:
        for t in c["turns"][:1]:
            by_cls.setdefault(t["cls"], []).append(c["id"])
    for cls, ids in sorted(by_cls.items()):
        pick |= set(rng.sample(sorted(ids), min(n_random, len(ids))))
    border = sorted({cv for (cv, k), g in h.items() if g.get("borderline")})
    rng.shuffle(border)
    pick |= set(border[:n_border])
    su = sorted(c["id"] for c in convs if c.get("sonnet_user"))
    rng.shuffle(su)
    pick |= set(su[:max(0, n_sonnet_user - sum(1 for x in pick if by_id[x].get("sonnet_user")))])
    return [(by_id[i], k) for i in sorted(pick) for (c, k) in todo_turns([by_id[i]])]


def review_pick(convs, graded):
    """Sonnet 复核：Haiku 判合格、但自己拿不准、而且 Sonnet 还没评过的轮次。
    只复核“判合格”的：评审要防的是把差回答当好的去学（会教坏模型）；Haiku 错杀的好回答只是少一条数据，
    多补跑一点更便宜（2026-11-30 实测：复核救回一轮约 $0.021，补跑多留一轮约 $0.004）。"""
    by_id = {c["id"]: c for c in convs}
    done = {(g["conv"], g["turn"]) for g in graded if g["judge"] == "sonnet"}
    return [(by_id[g["conv"]], g["turn"]) for g in graded
            if g["judge"] == "haiku" and g["pass"] and g.get("borderline") and (g["conv"], g["turn"]) not in done and g["conv"] in by_id]


def items_for(stage, convs, graded, base):
    if stage in ("haiku", "sonnet_all"):
        return base
    if stage == "audit":
        return audit_pick(convs, graded)
    if stage == "review":
        return review_pick(convs, graded)
    if stage == "haiku_rest":                                       # Haiku 第一次因为预算没评完的：补评
        done = {(g["conv"], g["turn"]) for g in graded if g["judge"] == "haiku"}
        return [(c, k) for c, k in base if (c["id"], k) not in done]
    raise ValueError(stage)


def done(state, stages):
    got = {b["stage"] for b in state["batches"]}
    return set(stages) <= got and all(b["collected"] for b in state["batches"])


def main(argv=None, raw=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    ap.add_argument("--stages", default="haiku,audit", help="按顺序做哪几步：haiku / sonnet_all / audit / review")
    ap.add_argument("--items", default="", help="只评这些轮次：JSON 文件，[[对话 id, 第几轮], ...]（校准用）")
    ap.add_argument("--out", default="judge.jsonl", help="结果文件名（在 data/gen/<名字>/ 下）")
    ap.add_argument("--wait", type=int, default=0, help="提交后最多等几分钟收结果（0 = 不等）")
    ap.add_argument("--sync", action="store_true", help="不用批量接口，直接一条条评（贵一倍，马上出结果）")
    ap.add_argument("--fresh", action="store_true", help="重新评：把旧的结果挪到一边（不删），全部重评")
    a = ap.parse_args(argv)
    stages = [x for x in a.stages.split(",") if x]
    d = GEN / a.name
    out = d / a.out
    sp = out.with_name(out.stem + "_state.json")
    if a.fresh:
        n = 1
        while out.with_name(f"{out.stem}_old{n}.jsonl").exists():
            n += 1
        for f in (out, sp):
            if f.exists():
                shutil.move(str(f), str(f.with_name(f.stem + f"_old{n}" + f.suffix)))
        print(f"旧的评审结果挪到了 {out.stem}_old{n}.jsonl，重新评")
    from .run import PILOT_LIMITS
    ledger = Ledger(d / "ledger.json", override=PILOT_LIMITS if a.name == "pilot" else None)
    raw = raw or anthropic_client()
    unique_ids(d / "convs.jsonl")
    convs = read_jsonl(d / "convs.jsonl")
    by_id = {c["id"]: c for c in convs}
    if a.items:
        want = {(c, k) for c, k in json.loads((d / a.items).read_text(encoding="utf-8"))}
        base = [(by_id[c], k) for c, k in sorted(want) if c in by_id]
    else:
        base = list(todo_turns(convs))
    state = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"batches": []}
    save = lambda: sp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    if a.sync:
        for stage in stages:
            graded = read_jsonl(out)
            have = {(g["stage"], g["conv"], g["turn"]) for g in graded}
            model, bucket = _model(stage)
            for c, k in items_for(stage, convs, graded, base):
                if (stage, c["id"], k) not in have:
                    append_jsonl(out, record(c, k, stage, forced_tool(raw, model, SYSTEM, prompt(c, k), GRADE, ledger, bucket, max_tokens=900)))
            state["batches"].append({"id": None, "stage": stage, "n": 0, "collected": True})
        save()
        print("评审完成（直接评）。")
        return
    t_end = time.time() + a.wait * 60
    while True:
        collect(raw, ledger, out, state, by_id)
        save()
        for stage in stages:                                       # 按顺序：前面的都收齐了，才提交下一步
            if stage in {b["stage"] for b in state["batches"]}:
                if not all(b["collected"] for b in state["batches"] if b["stage"] == stage):
                    break
                continue
            submit(raw, ledger, stage, items_for(stage, convs, read_jsonl(out), base), state)
            save()
            collect(raw, ledger, out, state, by_id)                 # 刚提交的批次如果已经处理完，马上收
            save()
            if not all(b["collected"] for b in state["batches"] if b["stage"] == stage):
                break
        if done(state, stages):
            print("评审全部收回。")
            return
        if time.time() >= t_end:
            print("批次还没处理完（一般几分钟到一两个小时）。过一会儿再运行同一条命令收结果。")
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
