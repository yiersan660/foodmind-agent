"""多轮评测脚本测试（假的客户端，不花钱、不联网、不用显卡）：python -m agent.tests.test_eval_mt
先用 test_evalset 的假老师 / 假用户造一份小评测集，再测：
  三种考法都能跑、结果写进文件；裸模型考法的历史里没有状态卡、带卡的有；还原的画像（过敏）和状态卡一致；
  续跑不重做；出错的题续跑时重做；老师重新打分；汇总 / 比较；测试集没有 --final 不让跑、加了会记日志。"""
import json, tempfile
from types import SimpleNamespace as NS
from pathlib import Path


def main():
    from .test_evalset import FakeEval
    from .test_dialog import make_kb
    from .. import tools as TL, splits as SP
    from ..gen import evalset as E, plan as PL, common as C
    from .. import eval_mt as M
    from ..tasks2 import split_of
    tmp = Path(tempfile.mkdtemp())
    E.EVAL, E.GEN = tmp / "eval_mt", tmp / "gen"
    M.EVAL = E.EVAL
    kb = make_kb()
    T = TL.ToolsV3(kb, use_dense=False)
    raw = FakeEval(kb)
    E.MIN_QUALITY = 0
    names = {kb.recs[r]["name"] for r in kb.recs}
    sp = max(("train", "dev", "test"), key=lambda s: sum(split_of(n) == s for n in names))
    E.DISH_SPLIT = {k: sp for k in E.DISH_SPLIT}
    SP.heldout_ingredients = lambda kb, tools: {PL.main_ings(kb, next(iter(kb.recs)))[1]}
    E.MAX_CONVS["dev"] = 8
    E.EvalRunner(NS(split="dev", workers=1, no_dense=True, steps="gen", wait=1, fresh=False, tokenizer=None, plan=False, trees=0),
                 raw=raw, tools=T).run()
    qs_all = E.export("dev")
    (E.EVAL / "dev" / "quick.json").write_text(json.dumps([q["qid"] for q in qs_all if not q["exclude"]][:5]), encoding="utf-8")
    # “答案菜训练时见过没有”：训练数据里要学的回答推荐过的菜（train=False 的不算）
    c0 = next(iter({q["conv"] for q in qs_all if not q["exclude"]}))
    anc = next(json.loads(l) for l in open(E.EVAL / "dev" / "convs.jsonl", encoding="utf-8") if json.loads(l)["id"] == c0)["setting"]["anchor"]
    tr = tmp / "sft2_all.jsonl"
    tr.write_text(json.dumps({"messages": [
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "final_answer", "arguments": {"recipes": [anc]}}}]},
        {"role": "assistant", "train": False, "content": "", "tool_calls": [{"type": "function", "function": {"name": "get_recipe", "arguments": {"id": "不算"}}}]}]},
        ensure_ascii=False) + "\n", encoding="utf-8")
    M.TRAIN_DATA = str(tr)
    assert M.train_dishes(str(tr)) == {anc}
    qs, convs = M.load_split("dev")
    assert qs and all(not q["exclude"] for q in qs)
    assert all(q["seen_dish"] == (convs[q["conv"]]["setting"]["anchor"] == anc) for q in qs) and any(q["seen_dish"] for q in qs)

    # 历史：裸模型考法没有状态卡；带卡考法和生成时一样
    later = [q for q in qs if q["turn"] > 0]
    assert later
    for q in later:
        c = convs[q["conv"]]
        bare, pend = M.history(c, q["turn"], True)
        card, _ = M.history(c, q["turn"], False)
        texts_b = [b["text"] for m in bare if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"] if b.get("type") == "text"]
        sents = [x["sent"] for x in c["turns"][:q["turn"]]]
        utts = [x["utterance"] for x in c["turns"][:q["turn"]]]
        assert not (set(texts_b) & (set(sents) - set(utts))), "裸模型历史里还有状态卡"
        texts_c = [b["text"] for m in card if m["role"] == "user" and isinstance(m["content"], list) for b in m["content"] if b.get("type") == "text"]
        assert set(sents) <= set(texts_c), "带卡考法的历史里少了状态卡"
        assert all(b.get("type") == "tool_result" for b in pend)

    # 还原的状态：replay 出来的这一轮开头的卡 == 生成时存下的卡
    rps = M.replays(convs, kb)
    for q in qs:
        assert rps[q["conv"]][q["turn"]]["sent"] == convs[q["conv"]]["turns"][q["turn"]]["sent"]

    # 跑：三种考法；假模型（fake:）只会说“没有合适的”
    import agent.gen.common as GC
    GC.load_tools = lambda dense=False: T
    M.main(["run", "--split", "dev", "--model", "fake:x", "--tag", "fk", "--configs", "bare,card,full", "--workers", "2"])
    for cfg in ("bare", "card", "full"):
        rows = [json.loads(l) for l in open(M.result_path("dev", "fk", cfg), encoding="utf-8")]
        assert len(rows) == len(qs) and {r["qid"] for r in rows} == {q["qid"] for q in qs}
        assert all(set(r) >= {"ok", "unsafe", "card_ok", "issues", "tree", "cls"} for r in rows)
        if cfg == "card":                                                # 和造题时同样的设置：卡必须一样
            same = [r["card_same"] for r in rows if r["card_same"] is not None]
            assert same and all(same), "现场算的状态卡和生成时存下的不一样"
        else:                                                            # 裸模型没有卡；全部程序开着安全兜底，卡本来就可能多一句
            assert all(r["card_same"] is None for r in rows)
    # 续跑：做过的跳过；出错的重做
    p = M.result_path("dev", "fk", "card")
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    rows[0]["error"] = "假装出错"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    M.main(["run", "--split", "dev", "--model", "fake:x", "--tag", "fk", "--configs", "card", "--workers", "2"])
    rows2 = [json.loads(l) for l in open(p, encoding="utf-8")]
    assert len(rows2) == len(qs) and not any(r.get("error") for r in rows2)

    # 老师重新打分、汇总、比较
    M.main(["teacher", "--split", "dev"])
    t_rows = M.load_results("dev", "haiku-teacher__full")
    assert len(t_rows) == len(qs)
    qmeta = {q["qid"]: q for q in qs}
    m = M.metrics(list(t_rows.values()), qmeta)
    assert 0 <= m["macro"] <= 1 and set(m["cls"]) <= set(M.CLASSES)
    lo, hi = M.boot_trees(list(t_rows.values()), qmeta, lambda s: M.metrics(s, qmeta)["macro"], n=50)
    assert lo <= m["macro"] <= hi + 1e-9
    M.main(["report", "--split", "dev"])
    rep = (E.EVAL / "results" / "report_dev.md").read_text(encoding="utf-8")
    assert "答案菜训练时没见过" in rep and "Sonnet 扮用户" in rep
    M.main(["compare", "--split", "dev", "--a", "haiku-teacher:full", "--b", "fk:full"])
    M.main(["run", "--split", "dev", "--model", "fake:x", "--tag", "fkq", "--configs", "card", "--quick"])
    assert len(M.load_results("dev", "fkq__card")) == 5

    # 考几遍取平均：第 2 遍存成 fk@r2；把第 2 遍一道题的对错翻过来 → 平均后这道题 0.5 分
    M.main(["run", "--split", "dev", "--model", "fake:x", "--tag", "fk", "--configs", "card", "--workers", "2", "--rep", "2"])
    p2 = M.result_path("dev", "fk@r2", "card")
    rows2 = [json.loads(l) for l in open(p2, encoding="utf-8")]
    assert len(rows2) == len(qs)
    r1 = M.load_results("dev", "fk__card")
    q0 = rows2[0]["qid"]
    rows2[0]["ok"] = not r1[q0]["ok"]
    p2.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows2), encoding="utf-8")
    assert M.rep_names("dev", "fk__card") == ["fk__card", "fk@r2__card"] and M.rep_names("dev", "fk__full") == ["fk__full"]
    avg = M.load_avg("dev", "fk__card")
    assert avg[q0]["ok"] == 0.5 and avg[q0]["reps"] == 2
    assert all(avg[q]["ok"] == float(r1[q]["ok"]) for q in avg if q != q0)
    M.main(["noise", "--split", "dev", "--name", "fk:card"])
    M.main(["compare", "--split", "dev", "--a", "fk:card", "--b", "haiku-teacher:full", "--avg"])
    M.main(["report", "--split", "dev"])
    assert "fk__card（2 遍平均）" in (E.EVAL / "results" / "report_dev.md").read_text(encoding="utf-8")
    # 逐题对照（本机部署检查）：同一个假模型 → 没问题；对错全翻过来 → 报警；只看抽好的题
    assert M.main(["agree", "--split", "dev", "--quick", "--ref", "fk:card,fk@r2:card", "--new", "fkq:card"]) is True
    bad = [dict(r, ok=not r["ok"]) for r in r1.values()]
    M.result_path("dev", "fkbad", "card").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in bad), encoding="utf-8")
    out = tmp / "agree.md"
    assert M.main(["agree", "--split", "dev", "--ref", "fk:card,fk@r2:card", "--new", "fkbad:card", "--out", str(out)]) is False
    txt = out.read_text(encoding="utf-8")
    assert "部署可能有问题" in txt and "和参照多数意见不同" in txt and "个百分点" in txt
    try:
        M.main(["agree", "--split", "dev", "--ref", "fk:card", "--new", "nothing:card"]); raise AssertionError("没有结果也让比了")
    except SystemExit as e:
        assert "找不到结果" in str(e)
    try:
        M.main(["noise", "--split", "dev", "--name", "fk:full"])
        raise AssertionError("只考了 1 遍也让算波动了")
    except SystemExit as e:
        assert "至少要 2 遍" in str(e)

    # 测试集锁
    try:
        M.main(["run", "--split", "test", "--model", "fake:x", "--tag", "fk", "--configs", "card"])
        raise AssertionError("测试集没加 --final 也让跑了")
    except SystemExit as e:
        assert "--final" in str(e)
    print("  多轮评测测试全部通过")


if __name__ == "__main__":
    main()
