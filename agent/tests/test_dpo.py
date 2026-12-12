"""DPO 数据流程测试（假的老师 / 用户 / 模型，不花钱、不联网、不用显卡）：python -m agent.tests.test_dpo
  ① 题目：训练对话里“学”的轮次 → 评测格式（截到最后一轮要学的为止、id 带来源）
  ② 答题：--split train --temperature --save-msgs --rep：存下这一轮的用户消息、模型原文输出、遍数、温度
  ③ 配对：有对有错 → 最多 2 对（“差”不一样）；全错 → 老师当“好” 1 对；全对 → 跳过；截断的 / 提示词被删的不用；
     提示词 = 系统提示 + 历史 + 这一轮的用户消息（和评测“+ 状态卡”一样）；历史不学、这一轮学；限额；抽查文件。"""
import json, random, shutil, tempfile
from types import SimpleNamespace as NS
from pathlib import Path


class FakeModel:
    """假模型：回答里带上第几遍（每遍的回答文字不一样），交卷；可以指定哪些题“写到上限被截断”。"""
    def __init__(self, rep, truncate=()):
        self.rep, self.truncate = rep, set(truncate)
        self.messages = NS(create=self.create)

    def create(self, messages=(), **kw):
        from ..local_llm import parse_output
        user = next(b["text"] for b in messages[-1]["content"] if isinstance(b, dict) and b.get("type") == "text") \
            if isinstance(messages[-1]["content"], list) else str(messages[-1]["content"])
        raw = f"第 {self.rep} 遍：没有合适的\n<tool_call>\n" + json.dumps(
            {"name": "final_answer", "arguments": {"recipes": [], "no_solution": True}}, ensure_ascii=False) + "\n</tool_call>"
        b = parse_output(raw)
        b.truncated = any(t in user for t in self.truncate)
        return NS(content=b, usage=None)


def main():
    from .test_evalset import FakeEval
    from .test_dialog import make_kb
    from .. import tools as TL, splits as SP, eval_mt as M, dpo_pairs as D, local_llm as LL
    from ..gen import evalset as E, plan as PL, dpo_split as S, common as GC
    from ..gen.select import statuses
    from ..tasks2 import split_of
    tmp = Path(tempfile.mkdtemp())
    E.EVAL, E.GEN = tmp / "eval_mt", tmp / "gen"
    M.EVAL, S.OUT, D.OUT = E.EVAL, tmp / "eval_mt" / "train", tmp / "train"
    M.TRAIN_DATA = str(tmp / "none.jsonl")
    kb = make_kb()
    T = TL.ToolsV3(kb, use_dense=False)
    E.MIN_QUALITY = 0
    names = {kb.recs[r]["name"] for r in kb.recs}
    sp = max(("train", "dev", "test"), key=lambda s: sum(split_of(n) == s for n in names))
    E.DISH_SPLIT = {k: sp for k in E.DISH_SPLIT}
    SP.heldout_ingredients = lambda kb, tools: {PL.main_ings(kb, next(iter(kb.recs)))[1]}
    E.MAX_CONVS["dev"] = 8
    E.EvalRunner(NS(split="dev", workers=1, no_dense=True, steps="gen", wait=1, fresh=False, tokenizer=None, plan=False, trees=0),
                 raw=FakeEval(kb), tools=T).run()

    # ① 当成一批训练对话：所有规则合格的轮次都评审合格 → 学；最后一段对话的最后一轮评审不合格（不严重）→ 不学
    src = [json.loads(l) for l in open(E.EVAL / "dev" / "convs.jsonl", encoding="utf-8")]
    gdir = tmp / "gen" / "fake"
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "convs.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in src), encoding="utf-8")
    judge = [{"conv": c["id"], "turn": k, "pass": True, "stage": "haiku"} for c in src for k in range(len(c["turns"]))]
    judge[-1]["pass"] = False
    (gdir / "judge.jsonl").write_text("".join(json.dumps(j) + "\n" for j in judge), encoding="utf-8")
    S.GEN = tmp / "gen"
    S.main(["--name", "fake"])
    from ..gen.select import verdicts
    ver = verdicts(judge)
    want = {(f"fake:{c['id']}", k) for c in src for k, s in enumerate(statuses(c, ver)) if s == "keep"}
    qs = [json.loads(l) for l in open(S.OUT / "questions.jsonl", encoding="utf-8")]
    convs = {c["id"]: c for c in map(json.loads, open(S.OUT / "convs.jsonl", encoding="utf-8"))}
    assert want and {(q["conv"], q["turn"]) for q in qs} == want, "导出的题和“学”的轮次不一样"
    for cid, c in convs.items():
        last = max(q["turn"] for q in qs if q["conv"] == cid)
        assert len(c["turns"]) == last + 1 and c["tree"].startswith("fake:"), "没有截到最后一轮要学的"
    assert all(not q["exclude"] for q in qs)

    # ② 答题：4 遍，温度 0.8，存下这一轮的消息；第 1 道题的第 3 遍截断
    import agent.gen.common as GCm
    GCm.load_tools = lambda dense=False: T
    q_trunc = qs[0]
    utt_trunc = convs[q_trunc["conv"]]["turns"][q_trunc["turn"]]["utterance"]
    for rep in range(1, 5):
        LL.make_client = lambda model, tokenizer=None, temperature=0.0, rep=rep: FakeModel(rep, [utt_trunc] if rep == 3 else [])
        M.main(["run", "--split", "train", "--model", "fake:x", "--tag", "s", "--configs", "card", "--workers", "2",
                "--temperature", "0.8", "--save-msgs", "--rep", str(rep)])
    runs = [M.load_results("train", n) for n in M.rep_names("train", "s__card")]
    assert len(runs) == 4 and all(len(r) == len(qs) for r in runs)
    r0 = runs[0][qs[1]["qid"]]
    assert r0["rep"] == 1 and r0["temperature"] == 0.8 and r0["turn_msgs"] and r0["user_msgs"]
    assert r0["turn_msgs"][0]["role"] == "assistant" and r0["turn_msgs"][0]["generated"] and "第 1 遍" in r0["turn_msgs"][0]["content"]
    assert r0["user_msgs"][-1]["role"] == "user" and convs[r0["conv"]]["turns"][r0["turn"]]["utterance"] in r0["user_msgs"][-1]["content"]
    assert runs[2][q_trunc["qid"]]["truncated"] and not runs[1][q_trunc["qid"]]["truncated"]

    # ③ 配对：按题指定对错（第 k 遍）
    plan = {}
    qids = [q["qid"] for q in qs]
    assert len(qids) >= 5, "假数据的题太少"
    plan[qids[0]] = [True, False, False, True]        # 第 3 遍截断 → 能用的“差”只有第 2 遍 → 1 对
    plan[qids[1]] = [True, False, False, True]        # 有对有错 → 2 对，“差”是第 2、3 遍
    plan[qids[2]] = [False] * 4                       # 全错 → 老师当“好” 1 对
    plan[qids[3]] = [True] * 4                        # 全对 → 跳过
    plan[qids[4]] = [True, False, True, True]         # 1 对
    for q in qids[5:]:
        plan[q] = [True] * 4
    for k, n in enumerate(M.rep_names("train", "s__card")):
        p = M.result_path("train", n.split("__")[0], "card")
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        for r in rows:
            r["ok"], r["unsafe"] = plan[r["qid"]][k], False
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    D.main(["--tag", "s", "--chosen", "model", "--cls-cap", "1", "--teacher-cap", "1", "--audit", "3", "--out", "t1"])
    recs = [json.loads(l) for l in open(D.OUT / "t1.jsonl", encoding="utf-8")]
    by = {}
    for r in recs:
        by.setdefault(r["qid"], []).append(r)
    assert len(by[qids[0]]) == 1 and len(by[qids[1]]) == 2 and len(by[qids[2]]) == 1 and qids[3] not in by and len(by[qids[4]]) == 1, \
        {q: len(by.get(q, [])) for q in qids[:5]}
    assert by[qids[2]][0]["src"] == "teacher" and all(r["src"] == "model" for q in (qids[0], qids[1], qids[4]) for r in by[q])
    text = lambda ms: D.text_of(ms)
    assert "第 3 遍" not in text(by[qids[0]][0]["rejected"]), "截断的回答被拿来当“差”了"
    assert {("第 2 遍" in text(r["rejected"]), "第 3 遍" in text(r["rejected"])) for r in by[qids[1]]} == {(True, False), (False, True)}
    system, _ = D.prompt_parts()
    for r in recs:
        assert r["prompt"][0] == {"role": "system", "content": system}
        assert r["prompt"][-1]["role"] == "user" and convs[r["qid"].rsplit("#", 1)[0]]["turns"][r["turn"]]["utterance"] in r["prompt"][-1]["content"]
        assert all(m["train"] is False for m in r["prompt"] if m["role"] == "assistant"), "历史里的回答不该学"
        assert all(m["train"] is True for m in r["chosen"] + r["rejected"] if m["role"] == "assistant")
        assert all("generated" not in m for m in r["prompt"] + r["chosen"] + r["rejected"])
        assert text(r["chosen"]) != text(r["rejected"]) and r["split"] in ("train", "val")
    t = by[qids[2]][0]
    assert t["chosen"] == D.strip(D.teacher_turn(convs[t["qid"].rsplit("#", 1)[0]], t["turn"]), True), "老师的回答取错了"
    trees = {}
    for r in recs:
        assert trees.setdefault(r["tree"], r["split"]) == r["split"], "同一棵树被分到了训练和验证两边"
    assert sum(1 for _ in open(D.OUT / "t1_audit.jsonl", encoding="utf-8")) == 3
    summ = (D.OUT / "t1_summary.md").read_text(encoding="utf-8")
    assert "全错：1" in summ and "全对" in summ

    # 现在的做法：“好”一律用老师（老师按现在的规则也要对）；“差”= 答错的几遍（每题最多 2 条）；给 Haiku 的文件 = 全部配对
    try:
        D.main(["--tag", "s", "--out", "t2"])
        raise AssertionError("没给老师打分也让配了")
    except SystemExit as e:
        assert "teacher --split train" in str(e)
    M.main(["teacher", "--split", "train"])
    tp = M.result_path("train", "haiku-teacher", "full")
    trows = [json.loads(l) for l in open(tp, encoding="utf-8")]
    for r in trows:
        r["ok"], r["unsafe"] = r["qid"] != qids[4], False                 # 第 5 道题老师按现在的规则不对 → 跳过
    tp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in trows), encoding="utf-8")
    D.main(["--tag", "s", "--cls-cap", "1", "--audit", "0", "--out", "t2", "--min-len-ratio", "0"])   # 假数据长短不能比
    recs2 = [json.loads(l) for l in open(D.OUT / "t2.jsonl", encoding="utf-8")]
    by2 = {}
    for r in recs2:
        by2.setdefault(r["qid"], []).append(r)
    assert all(r["src"] == "teacher" for r in recs2) and len({r["pid"] for r in recs2}) == len(recs2)
    assert len(by2[qids[0]]) == 1 and len(by2[qids[1]]) == 2 and len(by2[qids[2]]) == 2 and qids[3] not in by2 and qids[4] not in by2, \
        {q: len(by2.get(q, [])) for q in qids[:5]}
    for r in recs2:
        assert r["chosen"] == D.strip(D.teacher_turn(convs[r["qid"].rsplit("#", 1)[0]], r["turn"]), True)
    aud = [json.loads(l) for l in open(D.OUT / "t2_audit.jsonl", encoding="utf-8")]
    assert {x["id"] for x in aud} == {r["pid"] for r in recs2} and all(x["a_name"] == "chosen" and x["b_name"] == "rejected" for x in aud)

    # Haiku 评审（假的 Haiku：一律选 A）→ 过滤：只留 Haiku 也选“好”的
    from .. import dpo_judge as J
    import agent.gen.common as GC2
    calls = []

    def fake_create(**kw):
        calls.append(kw.get("tool_choice"))
        return NS(content=[NS(type="tool_use", name="verdict", input={"better": "A", "a_wrong": False, "b_wrong": True})], usage=None)
    GC2.anthropic_client = lambda: NS(messages=NS(create=fake_create))
    jo = D.OUT / "t2_judged.jsonl"
    J.main(["run", "--in", str(D.OUT / "t2_audit.jsonl"), "--out", str(jo), "--workers", "2"])
    import lzma
    with lzma.open(D.OUT / "t2_audit.jsonl.xz", "wt", encoding="utf-8") as fx:
        fx.write((D.OUT / "t2_audit.jsonl").read_text(encoding="utf-8"))
    J.main(["run", "--in", str(D.OUT / "t2_audit.jsonl.xz"), "--out", str(jo), "--workers", "2"])    # 重跑（读压缩文件）：评过的跳过
    js = [json.loads(l) for l in open(jo, encoding="utf-8")]
    assert len(js) == len(aud) and len(calls) == len(aud), "重跑又评了一遍"
    want_keep = {x["id"] for x in aud if random.Random(x["id"]).random() >= 0.5}   # 没换顺序时 A = 好
    assert {j["id"] for j in js if j["pick"] == "chosen"} == want_keep
    J.main(["filter", "--pairs", str(D.OUT / "t2.jsonl"), "--judged", str(jo), "--out", str(D.OUT / "t2f.jsonl")])
    kept = [json.loads(l)["pid"] for l in open(D.OUT / "t2f.jsonl", encoding="utf-8")]
    assert set(kept) == want_keep

    # 限额：老师当“好” ≤ 一半、每类 ≤ 25%
    fake = [{"src": "teacher" if i < 6 else "model", "q": {"cls": "推荐" if i % 2 else "追问"}} for i in range(10)]
    out = D.cap(fake, lambda p: "teacher" if p["src"] == "teacher" else None, 0.5, random.Random(0))
    assert sum(p["src"] == "teacher" for p in out) <= 0.5 * len(out) and len(out) == 8
    many = [{"src": "model", "q": {"cls": c}} for c in "AAAAAAABCDE"]
    out = D.cap(many, lambda p: p["q"]["cls"], 0.25, random.Random(0))
    assert max(sum(p["q"]["cls"] == c for p in out) for c in "ABCDE") <= 0.25 * len(out)
    # 存档点：每半轮一个，最后一个 = 训练结束
    from ..train_dpo2 import save_points
    assert save_points(10, 2) == {5: 0.5, 10: 1.0, 15: 1.5, 20: 2.0} and save_points(3, 1) == {2: 0.5, 3: 1.0}
    assert save_points(1, 2) == {1: 1.0, 2: 2.0}                     # 一轮只有 1 步时：半轮的档和整轮重合

    # 初选 / 关卡（验证集）：用假模型的结果，改对错造出差别
    from .. import dpo_select as SEL
    import os
    E.export("dev")
    cwd = os.getcwd()
    os.chdir(tmp)
    try:
        LL.make_client = lambda model, tokenizer=None, temperature=0.0: FakeModel(1)
        for t in ("c_e0.5", "c_e1.0"):
            M.main(["run", "--split", "dev", "--model", "fake:x", "--tag", t, "--configs", "card", "--workers", "2"])
        for t in ("g-s2-all", "g-dpo", "g-ctrl"):
            for rep in (1, 2, 3):
                M.main(["run", "--split", "dev", "--model", "fake:x", "--tag", t, "--configs", "card", "--workers", "2", "--rep", str(rep)])
            M.main(["run", "--split", "dev", "--model", "fake:x", "--tag", t, "--configs", "full", "--workers", "2"])

        def set_ok(name, f):
            p = M.result_path("dev", name.split("__")[0], name.split("__")[1])
            rows = [json.loads(l) for l in open(p, encoding="utf-8")]
            for i, r in enumerate(rows):
                r["ok"], r["unsafe"] = f(i, r), False
            p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        set_ok("c_e0.5__card", lambda i, r: False)
        set_ok("c_e1.0__card", lambda i, r: True)
        SEL.main(["pick", "--kv", "c_e0.5=/a c_e1.0=/b", "--label", "t"])
        assert json.loads((tmp / "logs" / "dpo_pick_t.json").read_text())["best"] == "c_e1.0"
        # DPO 全对、s2-all 全错 → 过关；反过来 → 不过关
        for rep in ("", "@r2", "@r3"):
            set_ok(f"g-dpo{rep}__card", lambda i, r: True)
            set_ok(f"g-s2-all{rep}__card", lambda i, r: False)
            set_ok(f"g-ctrl{rep}__card", lambda i, r: i % 2 == 0)
        set_ok("g-dpo__full", lambda i, r: True)
        set_ok("g-s2-all__full", lambda i, r: False)
        set_ok("g-ctrl__full", lambda i, r: False)
        SEL.main(["gate"])
        assert "DPO 过关" in (tmp / "logs" / "dpo_gate.md").read_text(encoding="utf-8")
        set_ok("g-dpo@r2__card", lambda i, r: False)
        set_ok("g-dpo@r3__card", lambda i, r: False)
        set_ok("g-dpo__card", lambda i, r: False)
        SEL.main(["gate"])
        rep_md = (tmp / "logs" / "dpo_gate.md").read_text(encoding="utf-8")
        assert "DPO 没过关" in rep_md and "对照组" in rep_md
        # 改进实验的关卡：另存一个文件，附上训练中“好回答的概率”的变化
        vj = tmp / "val.jsonl"
        vj.write_text("".join(json.dumps({"epoch": e, "acc": 0.9, "d_chosen": dc, "d_rejected": -30.0}) + "\n" for e, dc in ((0.5, 0.4), (1.0, 1.2))))
        SEL.main(["gate", "--out", "logs/dpo_gate_v2.md", "--val", str(vj)])
        g2 = (tmp / "logs" / "dpo_gate_v2.md").read_text(encoding="utf-8")
        assert "好回答的概率没有下降" in g2 and "| 1.0 | 90% | +1.2 | -30.0 |" in g2, g2[-400:]
        # 关卡的 Haiku 评审：导出 → 评（假的：一律选 A）→ 报告
        J.main(["gate-export", "--sample", "10"])
        gi = [json.loads(l) for l in open(tmp / "data/eval_mt/judge_gate_in.jsonl", encoding="utf-8")]
        assert 5 <= len(gi) <= 15 and {(x["a_name"], x["b_name"]) for x in gi} == {("g-dpo", "g-s2-all")}, len(gi)
        J.main(["gate-export", "--sample", "0", "--ctrl", "g-ctrl"])
        gi = [json.loads(l) for l in open(tmp / "data/eval_mt/judge_gate_in.jsonl", encoding="utf-8")]
        assert {(x["a_name"], x["b_name"]) for x in gi} == {("g-dpo", "g-s2-all"), ("g-ctrl", "g-s2-all")}
        calls.clear()
        J.main(["run", "--in", "data/eval_mt/judge_gate_in.jsonl", "--out", "data/eval_mt/judge_gate_out.jsonl", "--model", "sonnet"])
        assert all(c == {"type": "auto"} for c in calls), "Sonnet 不支持强制调用工具，要用 auto"
        # 第一次调用了工具但没填“哪条更好”：提醒时要先回 tool_result（不然接口报 400），第二次填全了就记下
        seq, seen = [{}, {"better": "A", "a_wrong": False, "b_wrong": False, "reason": "x"}], []

        def half_create(**kw):
            seen.append(kw["messages"])
            return NS(content=[NS(type="tool_use", id=f"t{len(seen)}", name="verdict", input=seq[len(seen) - 1])], usage=None)
        GC2.anthropic_client = lambda: NS(messages=NS(create=half_create))
        one = tmp / "one.jsonl"
        one.write_text(json.dumps({**gi[0], "a_text": "甲", "b_text": "乙"}, ensure_ascii=False) + "\n", encoding="utf-8")
        J.main(["run", "--in", str(one), "--out", str(tmp / "one_out.jsonl"), "--model", "sonnet"])
        assert len(seen) == 2 and seen[1][-1]["content"][0] == {"type": "tool_result", "tool_use_id": "t1",
                                                                  "content": "参数不完整，请重新调用 verdict，四项都要填。"}
        assert json.loads((tmp / "one_out.jsonl").read_text(encoding="utf-8").splitlines()[0])["pick"] in ("g-dpo", "g-s2-all")
        J.main(["gate-report"])
        gr = (tmp / "data/eval_mt/judge_gate_report.md").read_text(encoding="utf-8")
        assert "g-dpo vs g-s2-all" in gr and "✅ 没有明显比" in gr, gr                  # 全是“差不多”：不算更差
    finally:
        os.chdir(cwd)
    shutil.rmtree(tmp, ignore_errors=True)
    print("  DPO 数据流程测试全部通过（题目导出、答题存消息、配对规则、提示词格式、老师回答、按树分验证、限额、抽查文件、老师当“好”、Haiku 过滤、存档点、初选、关卡、关卡的 Haiku 评审）")


if __name__ == "__main__":
    main()
