"""多轮评测集生成测试（假的 Anthropic 客户端，不花钱、不联网）：python -m agent.tests.test_evalset
测：只用指定那份菜 / 没见过的食材一定说出来 / 轮数 3～5（加纠正最多 6）/ 老师答错就停（用户看得出来的错接纠正）/
历史太长就停 / 存原话 + 当时的卡 + 程序版本 / 接着跑不重跑 / 标签复查两步 / 导出题目和去掉的原因 / 快速小份 / 训练用的 Planner 不受影响。"""
import json, random, tempfile
from types import SimpleNamespace as NS
from pathlib import Path
from .test_gen import FakeAnthropic, resp, tu


class FakeEval(FakeAnthropic):
    """加一个假的标签复查：Haiku 对“2”（选择题）有疑问，Sonnet 也判它不合格。"""
    def create(self, **kw):
        if [t["name"] for t in kw.get("tools") or []] == ["verdict"]:
            u = kw["messages"][0]["content"].split("【用户这句话】")[-1].split("\n")[0]
            sonnet = "sonnet" in kw["model"]
            ok = (not u.strip().isdigit()) if sonnet else not (u.strip().isdigit() or u.strip().startswith("第"))
            return resp(tu("verdict", {"ok": ok, "problems": [] if ok else ["假的问题"]}), inp=900, out=40)
        return super().create(**kw)

    def simuser(self, user):                                             # 指定了选第几道就照做（评测集同一个菜单分两条时用）
        out = super().simuser(user)
        import re
        m = re.search(r"选第 (\d+) 道", user.split("【这一轮的任务】")[-1])
        if m:
            n = int(m.group(1))
            out["utterance"] = f"第{n}个吧" if "第几道" in user else str(n)
            for l in out["labels"]:
                if l.get("intent") == "选择":
                    l["pick"] = n
        return out


def main():
    from .test_dialog import make_kb
    from .. import tools as TL, splits as SP
    from ..gen import common as C, evalset as E, plan as PL
    from ..tasks2 import split_of
    tmp = Path(tempfile.mkdtemp())
    E.EVAL, E.GEN = tmp / "eval_mt", tmp / "gen"
    kb = make_kb()
    T = TL.ToolsV3(kb, use_dense=False)
    raw = FakeEval(kb)
    E.MIN_QUALITY = 0
    names = {kb.recs[r]["name"] for r in kb.recs}
    split = max(("train", "dev", "test"), key=lambda s: sum(split_of(n) == s for n in names))   # 假知识库菜少：用菜最多的那份
    E.DISH_SPLIT = {k: split for k in E.DISH_SPLIT}
    core0 = PL.main_ings(kb, next(iter(kb.recs)))
    H = {core0[1]}
    SP.heldout_ingredients = lambda kb, tools: H
    E.MAX_CONVS = {"pilot": 12, "dev": 6, "test": 8}

    # 训练用的 Planner 默认参数：行为不变（同一个种子抽出来一样）
    p1, p2 = PL.Planner(T, split=split, seed=1, min_quality=0), PL.Planner(T, split=split, seed=1, min_quality=0, out_dishes=PL.OUT_DISHES)
    assert [p1.setting(f"x{i}").to_dict() | {"id": ""} for i in range(5)] == [p2.setting(f"x{i}").to_dict() | {"id": ""} for i in range(5)]

    a = NS(split="pilot", workers=2, no_dense=True, steps="", wait=1, fresh=False)
    r = E.EvalRunner(a, raw=raw, tools=T)
    r.run()
    convs = C.read_jsonl(tmp / "eval_mt" / "pilot" / "convs.jsonl")
    trees = {c["tree"] for c in convs}
    assert len(trees) == 12, len(trees)                                  # 段数上限按“树”算（主干 + 分支）
    base = {c["tree"]: c for c in convs if c["branch"] == 0}
    branches = [c for c in convs if c["branch"] > 0]
    assert set(base) == trees and branches, len(branches)
    per_tree, at_menu = {}, {}
    for b in branches:                                                   # 单轮分支：开头和主干一模一样，分叉那一轮固定问一个缺题的类，只聊这 1 轮
        m, f = base[b["tree"]], b["fork_at"]
        assert f >= 1 and [t["utterance"] for t in b["turns"][:f]] == [t["utterance"] for t in m["turns"][:f]]
        t = b["turns"][f]
        cls = t["cls"]
        assert len(b["turns"]) == f + 1 and cls not in ("纠正",), (b["id"], [x["cls"] for x in b["turns"]])
        assert not m["turns"][f - 1].get("fixed_next")                  # 主干这一轮出错要纠正：不在这里分
        if cls == "选择":                                                # 选择：真有菜单；指定选第几道，标签照做；同一个菜单的选择题选不同的菜、用不同的说法
            part = t["step"]["parts"][0]
            assert len(t.get("menu") or []) >= 2 and part["pick_n"] and any(l.get("pick") == part["pick_n"] for l in t["labels"]), t
            at_menu.setdefault((b["tree"], f), []).append((part["pick_n"], part["form"]))
        else:
            if len(m["turns"]) > f:                                      # 主干在这个局面的下一轮问过的类，不再分
                assert m["turns"][f]["cls"] != cls, (m["id"], cls)
        if cls == "闲聊无关":
            assert t["step"]["parts"][0]["sub"] in ("无关", "闲聊")          # 聊天中途不会再打招呼
        per_tree.setdefault(b["tree"], []).append(cls)
    for (tree, f), xs in at_menu.items():
        m = base[tree]
        mine = [l.get("pick") for l in m["turns"][f]["labels"] if l.get("intent") == "选择"] if len(m["turns"]) > f and m["turns"][f]["cls"] == "选择" else []
        picks = [p for p, _ in xs] + mine
        assert len(picks) <= E.SELECT_PER_MENU and len(set(picks)) == len(picks), (tree, f, picks)
        assert len({fm for _, fm in xs}) == len(xs)
    assert at_menu, "应该有菜单处的选择分支"
    for tree, v in per_tree.items():
        rest = [c for c in v if c != "选择"]
        assert len(v) <= E.BRANCH_MAX and len(set(rest)) == len(rest), (tree, v)   # 每棵树最多 3 条；除选择外每类 1 条
    assert len({c for v in per_tree.values() for c in v}) >= 4, per_tree
    firsts = [base[t]["turns"][0] for t in base]
    al = [base[t] for t in base if base[t].get("ask_list")]                # 约 40% 的树第 1 轮推荐时要了“多推荐几道”
    assert al and len(al) < len(base)
    for c in al:
        for p_ in c["turns"][0]["step"]["parts"]:
            assert (p_["cls"] == "推荐") == bool(p_.get("want_list"))
    assert not any(p_.get("want_list") for c in convs for t in c["turns"][1:] for p_ in t["step"]["parts"])   # 只在第 1 轮
    assert not any(x["cls"] == "闲聊无关" for x in firsts)                # 第 1 轮不抽纯闲聊
    st0 = PL.Setting(id="x", split="dev", anchor="a", anchor_name="红烧肉", core=["猪肉"], pantry=["猪肉"], add_items=["葱"],
                     lack_items=["料酒"], omit_items=["葱"], nosol={"dish": "宫保鸡丁", "allergen": "花生"})
    rr = random.Random(0)
    opens = [PL.next_step(rr, "none", 0, {}, st0, exclude=E.START_EXCLUDE) for _ in range(500)]
    assert not any(o["cls"] == "闲聊无关" for o in opens)                 # 第 1 轮：纯闲聊排除了
    assert sum(o["cls"] == "复合" and o["parts"][0].get("sub") == "开场" for o in opens) > 20   # “打招呼 + 问”照常有（约 10%）
    assert any(b["turns"][b["fork_at"]]["cls"] == "闲聊无关" for b in branches)   # 闲聊在中途的分支里
    for c in convs:
        assert split_of(kb.recs[c["setting"]["anchor"]]["name"]) == split
        assert 1 <= len(c["turns"]) <= E.MAX_TURNS
        assert c["program"]["files"]["agent/state.py"] and "messages" in c and c["system"]
        last = c["turns"][-1]
        if len(c["turns"]) < c["n_plan"]:                               # 提前停：一定写了原因
            assert last.get("stop"), (c["id"], len(c["turns"]), c["n_plan"])
        for k, t in enumerate(c["turns"]):
            assert t["utterance"] and t["sent"].startswith(t["utterance"][:4]) and t["answer"] is not None   # 原话 + 当时的卡 + 老师的回答都在
            assert t["q_tokens"] > 0 and t["hist_tokens"] >= t["q_tokens"] - 50
            if k < len(c["turns"]) - 1:                                  # 不是最后一轮：要么老师合格，要么下一轮在纠正
                assert t["score"]["ok"] or (t.get("fixed_next") and c["turns"][k + 1]["cls"] == "纠正"), (c["id"], k)
        if c["heldout"]:
            assert H & set(c["setting"]["pantry"]), c["setting"]
    assert any(c["heldout"] for c in convs) and not all(c["heldout"] for c in convs)
    assert {c["n_plan"] for c in convs if c["branch"] == 0} <= set(E.TURNS)
    print(f"  试跑生成 {len(convs)} 段，{sum(len(c['turns']) for c in convs)} 轮；"
          f"Sonnet 用户 {sum(c['sonnet_user'] for c in convs)} 段；没见过的食材 {sum(c['heldout'] for c in convs)} 段")
    sonnet_turns = [t for c in convs if c["sonnet_user"] for t in c["turns"]]
    assert all(t["user_model"] == C.SONNET for t in sonnet_turns)      # Sonnet 对话每一轮都是 Sonnet 扮用户

    # 同一段对话：设定只由种子和编号决定（和多线程先后无关）
    s1 = r.planner.setting("z", rng=random.Random("k")).to_dict()
    s2 = r.planner.setting("z", rng=random.Random("k")).to_dict()
    assert s1 == s2

    # 接着跑：不重跑
    r2 = E.EvalRunner(a, raw=raw, tools=T)
    r2.run()
    assert len(C.read_jsonl(tmp / "eval_mt" / "pilot" / "convs.jsonl")) == len(convs)

    # 历史太长就停
    E.HIST_LIMIT = 10
    a_dev = NS(**{**vars(a), "split": "dev"})
    E.EvalRunner(a_dev, raw=raw, tools=T).run()
    dv = C.read_jsonl(tmp / "eval_mt" / "dev" / "convs.jsonl")
    assert dv and all(len(c["turns"]) == 1 and c["turns"][0].get("stop") in ("长度", "状态卡说错", "严重", "标签", "老师答错") for c in dv), \
        [(len(c["turns"]), c["turns"][0].get("stop")) for c in dv]
    assert any(c["turns"][0].get("stop") == "长度" for c in dv)
    assert not any(c["sonnet_user"] for c in dv) and not any(c["heldout"] for c in dv)
    E.HIST_LIMIT = 12000

    # 标签复查：Haiku 全看 → 有疑问的 Sonnet 再看
    assert E.audit("pilot", raw=raw, wait=1)
    rows = C.read_jsonl(tmp / "eval_mt" / "pilot" / "audit.jsonl")
    n_label_ok = sum(E.label_ok(t) for c in convs for k, t in enumerate(c["turns"]) if k >= E.fork_at(c))   # 分支重复的开头不复查
    assert sum(r_["stage"] == "haiku" for r_ in rows) == n_label_ok
    n_s = sum(r_["stage"] == "sonnet" for r_ in rows)
    assert 0 < n_s < n_label_ok, n_s
    assert E.audit("pilot", raw=raw, wait=1) and len(C.read_jsonl(tmp / "eval_mt" / "pilot" / "audit.jsonl")) == len(rows)   # 再跑不重复
    # 复查可以分几次补做：后来又生成的题也会被复查（只查没查过的）
    r3 = E.EvalRunner(NS(**{**vars(a), "trees": 2}), raw=raw, tools=T)
    E.MAX_CONVS["pilot"] = 14
    r3.run()
    convs2 = C.read_jsonl(tmp / "eval_mt" / "pilot" / "convs.jsonl")
    assert len({c["tree"] for c in convs2}) == 14
    assert E.audit("pilot", raw=raw, wait=1)
    rows2 = C.read_jsonl(tmp / "eval_mt" / "pilot" / "audit.jsonl")
    n2 = sum(E.label_ok(t) for c in convs2 for k, t in enumerate(c["turns"]) if k >= E.fork_at(c))
    assert sum(r_["stage"] == "haiku" for r_ in rows2) == n2 > n_label_ok, (n2, n_label_ok)
    assert len({(r_["stage"], r_["conv"], r_["turn"]) for r_ in rows2}) == len(rows2)          # 没有重复复查
    convs = convs2
    bad = E.audit_bad("pilot")
    sn_ok = {(r_["conv"], r_["turn"]) for r_ in rows if r_["stage"] == "sonnet" and r_["ok"]}
    assert not (set(bad) & sn_ok)                                        # Haiku 有疑问但 Sonnet 说对：保留

    # 导出：去掉原因、查重（训练数据里有一样的话 → 去掉）
    (tmp / "gen" / "main").mkdir(parents=True)
    c0 = next(c for c in convs if c["branch"] == 0)
    dup = c0["turns"][0]["utterance"]
    with open(tmp / "gen" / "main" / "convs.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"turns": [{"utterance": dup + "！！"}]}, ensure_ascii=False) + "\n")
    qs = E.export("pilot")
    assert len(qs) == sum(len(c["turns"]) for c in convs)
    q0 = next(q for q in qs if q["qid"] == f"{c0['id']}#0")
    assert q0["exclude"] == "第一句和训练数据里的一样", q0
    assert bad and all(next(q for q in qs if (q["conv"], q["turn"]) == key)["exclude"] for key in bad)   # 复查没过的都去掉了
    assert any(not q["exclude"] for q in qs)
    pre = [q for q in qs if q["branch"] and q["turn"] < next(c["fork_at"] for c in convs if c["id"] == q["conv"])]
    assert pre and all(q["exclude"] == "分叉重复的开头" for q in pre)       # 分支里和主干一样的开头不算题
    assert any(q["branch"] and not q["exclude"] for q in qs) and all("tree" in q for q in qs)
    utt = {(c["id"], k): t["utterance"] for c in convs for k, t in enumerate(c["turns"])}
    first, conv_said = set(), {}
    for q in qs:                                                         # 第一句：和前面的第一句一样就去掉；同一段对话里重复说的去掉
        nu = E.norm_utt(utt[(q["conv"], q["turn"])])
        said = conv_said.setdefault(q["conv"], set())
        if q["exclude"] == "分叉重复的开头":
            said.add(nu)
            continue
        if q["turn"] == 0 and (nu in first or nu == E.norm_utt(dup)):
            assert q["exclude"], q
        if nu in said:
            assert q["exclude"], q
        if q["turn"] == 0:
            first.add(nu)
        said.add(nu)
    later_same = [q for q in qs if q["turn"] > 0 and not q["exclude"] and
                  sum(E.norm_utt(utt[(x["conv"], x["turn"])]) == E.norm_utt(utt[(q["conv"], q["turn"])]) for x in qs if x["conv"] != q["conv"]) > 0]
    assert later_same                                                    # 第 2 轮以后：别的对话里说过同样的话，照样留下
    # 训练数据里第 2 轮以后说过的通用话：不去掉，只标出来
    q_later = next(q for q in qs if q["turn"] > 0 and not q["exclude"])
    E.GEN.joinpath("main", "convs.jsonl").write_text(json.dumps({"turns": [{"utterance": "开场"}, {"utterance": utt[(q_later["conv"], q_later["turn"])]}]},
                                                                ensure_ascii=False) + "\n", encoding="utf-8")
    q2 = next(q for q in E.questions("pilot", bad=bad) if q["qid"] == q_later["qid"])
    assert q2["seen_in_train"] and not q2["exclude"], q2
    assert E.norm_utt("红烧肉咋做啊！") == E.norm_utt("红烧肉怎么做")                # 口语说法统一后再比
    assert (tmp / "eval_mt" / "pilot" / "summary.md").exists()
    assert E.norm_utt("没有鸡蛋咋办啊！！ ") == E.norm_utt("没有鸡蛋咋办")
    # 快速小份：每类最多 5 道，都是没去掉的题
    quick = E.quick_subset(qs)
    keep = {q["qid"] for q in qs if not q["exclude"]}
    assert quick and set(quick) <= keep and len(quick) <= 5 * len(PL.CLASSES)
    # 修标签：只删“这句话里没有、上一条回答里有”的食材；换了说法的、过敏原、过敏标签都不动
    fx, rm = E.fix_labels([{"intent": "追问", "items": ["粘米粉", "葡萄干"]}], "你确定发酵一个小时够吗", "红糖米糕：粘米粉 200 克、葡萄干一把")
    assert rm == ["粘米粉", "葡萄干"] and fx[0]["items"] == []
    fx, rm = E.fix_labels([{"intent": "问做法", "items": ["金酒", "柠檬"]}, {"intent": "更新状态", "sub": "过敏", "items": ["大豆"]}],
                          "金菲士怎么做？我有gin和lemon，我soy过敏", "大豆酱油、金酒、柠檬")
    assert rm == [] and fx[1]["items"] == ["大豆"] and fx[0]["items"] == ["金酒", "柠檬"]
    fx, rm = E.fix_labels([{"intent": "改菜", "items": ["花生", "香菜"]}], "不放香菜行吗", "花生、香菜")
    assert rm == [] and fx[0]["items"] == ["花生", "香菜"], (fx, rm)       # 花生是过敏原：不删（香菜这句话里有）
    print("  评测集测试全部通过")


if __name__ == "__main__":
    main()
