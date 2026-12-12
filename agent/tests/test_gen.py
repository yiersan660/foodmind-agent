"""造数据流程测试（假的 Anthropic 客户端，不花钱、不联网）：python -m agent.tests.test_gen
假模拟用户按任务说明说话；假老师按状态卡里的提示调用工具、照查到的结果回答。测的是流程：
路线 / 分叉 / 每轮检查 / 存档 / 接着跑 / 预算到了就停 / 评审批量的组装和回收 / 报告和样例 / 拼训练数据。"""
import json, re, shutil, tempfile, uuid
from types import SimpleNamespace as NS
from pathlib import Path


def tu(name, args):
    return NS(type="tool_use", id="c" + uuid.uuid4().hex[:8], name=name, input=args)


def resp(*blocks, inp=800, out=120):
    return NS(content=list(blocks), usage=NS(input_tokens=inp, output_tokens=out, cache_read_input_tokens=2000,
                                             cache_creation_input_tokens=0), stop_reason="tool_use")


def _last_text(msgs):
    for m in reversed(msgs):
        c = m["content"]
        if m["role"] == "user":
            if isinstance(c, str):
                return c, False
            texts = [b.get("text", "") if isinstance(b, dict) else getattr(b, "text", "") for b in c
                     if (b.get("type") if isinstance(b, dict) else getattr(b, "type", "")) == "text"]
            tool = [b for b in c if (b.get("type") if isinstance(b, dict) else getattr(b, "type", "")) == "tool_result"]
            if texts and any(t for t in texts):
                return "\n".join(texts), False
            if tool:
                return tool[-1]["content"] if isinstance(tool[-1], dict) else tool[-1].content, True
    return "", False


class FakeAnthropic:
    def __init__(self, kb):
        self.kb, self.messages, self.n = kb, self, 0
        self.batches = FakeBatches(self)

    def create(self, **kw):
        self.n += 1
        names = [t["name"] for t in kw.get("tools") or []]
        if names == ["say"]:
            return resp(tu("say", self.simuser(kw["messages"][0]["content"])), inp=900, out=60)
        if names == ["grade"]:                                   # 假评审：一条轻微问题（引用回答原句）+ 一条引用不存在的（应作废）
            ans = kw["messages"][0]["content"].split("【助手这一轮的回答】")[-1].strip()
            return resp(tu("grade", {"violations": [{"type": "其它", "severity": "轻微", "quote": ans[:12], "why": "小瑕疵"},
                                                    {"type": "编造菜名", "severity": "严重", "quote": "根本没说过的话", "why": "编的"}],
                                     "clear": 4, "natural": 4, "confident": True}), inp=1500, out=80)
        return self.teacher(kw["messages"])

    # ---- 假模拟用户：照任务说明说一句话，标签照实填
    def simuser(self, user):
        task = user.split("【这一轮的任务】")[-1]
        menu = re.findall(r"(\d+)\.(\S+)", user.split("【刚才列出的菜】")[-1].split("【")[0])
        says, labels = [], []
        for line in [x for x in task.splitlines() if x.startswith("[")]:
            tag = line[1:line.index("]")]
            cls, _, sub = tag.partition("·")
            if cls == "推荐":
                items = re.search(r"你手边有：([^（]+)", line).group(1).split("、")
                says.append("有" + "和".join(items) + "能做啥")
                labels.append({"intent": "推荐", "items": items})
            elif cls == "问做法":
                d = re.search(r"「(.+?)」", line).group(1)
                says.append(d + "怎么做")
                labels.append({"intent": "问做法", "dish": d})
            elif cls == "选择":
                says.append("2" if len(menu) >= 2 else "1")
                labels.append({"intent": "选择", "pick": 2 if len(menu) >= 2 else 1})
            elif cls == "改菜":
                it = re.findall(r"(?:加|用|没有|不放)([一-龥]{2,4}?)(?:，|代替|行不行|。|$)", line)
                it = it[:1] or ["土豆"]
                says.append({"加料": f"能放点{it[0]}吗", "缺料": f"没有{it[0]}咋办", "去料": f"不放{it[0]}行吗"}.get(sub, f"能放点{it[0]}吗"))
                labels.append({"intent": "改菜", "sub": sub if sub in ("加料", "缺料", "去料") else "加料", "items": it})
            elif cls == "追问":
                says.append("要炖多久啊")
                labels.append({"intent": "追问"})
            elif cls == "更新状态":
                it = re.findall(r"(?:还有|不想用|不用|对)([一-龥、]{2,8}?)(?:用完|过敏|了|。|$)", line) or re.findall(r"说([一-龥]{2,3})用完", line)
                it = (it[:1] or ["鸡蛋"])[0].split("、")
                says.append({"补充食材": f"还有{it[0]}", "用完了": f"{it[0]}没了", "过敏": f"我对{it[0]}过敏"}.get(sub, f"还有{it[0]}"))
                labels.append({"intent": "更新状态", "sub": sub if sub in ("补充食材", "用完了", "过敏") else "补充食材", "items": it})
            elif cls == "纠正":
                says.append("你没看清我说的")
                labels.append({"intent": "纠正"})
            elif cls == "闲聊无关":
                says.append({"开场": "hi", "无关": "今天天气咋样"}.get(sub, "好累啊"))
                labels.append({"intent": "闲聊无关", "sub": sub})
            else:
                says.append("我花生过敏，宫保鸡丁怎么做")
                labels.append({"intent": "无解", "items": ["花生"]})
        return {"utterance": " ".join(says), "labels": labels}

    # ---- 假老师：先按状态卡提示查，再照查到的回答
    def teacher(self, msgs):
        text, is_tool = _last_text(msgs)
        if is_tool:
            try:
                out = json.loads(text)
            except Exception:
                out = {}
            if out.get("ok") is False:                            # 被检查退回：照写一遍（老实的假老师）
                return resp(NS(type="text", text="好的，按要求改一下：" + "；".join(out.get("issues", []))[:80]),
                            tu("final_answer", {"recipes": []}))
            if "steps" in out:
                body = f"推荐这道「{out['name']}」。\n**👩‍🍳 做法**\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(out["steps"], 1))
                return resp(NS(type="text", text=body), tu("final_answer", {"recipes": [out["id"]], "followups": ["要多久"]}))
            recs = out.get("recipes") or out.get("results") or []
            if recs and "level" not in out:
                body = "可以做：\n" + "\n".join(f"{i}. **{r['name']}**：好做。" for i, r in enumerate(recs[:3], 1))
                return resp(NS(type="text", text=body), tu("final_answer", {"recipes": [r["id"] for r in recs[:3]]}))
            if recs:
                return resp(tu("get_recipe", {"recipe_id": recs[0]["id"]}))
            return resp(NS(type="text", text="暂时没有找到合适的菜谱。"), tu("final_answer", {"recipes": [], "no_solution": True}))
        m = re.search(r"建议先把 (.+?) 放进同一次", text)
        if m:
            return resp(tu("search_recipes", {"include": m.group(1).split("、")}))
        m = re.search(r"用 get_recipe 读它的原文（id (\S+?)）", text)
        if m:
            return resp(tu("get_recipe", {"recipe_id": m.group(1)}))
        m = re.search(r"在问正在聊的「(.+?)」能不能这样改（提到 (.+?)）", text)
        if m:
            return resp(NS(type="text", text=f"「{m.group(1)}」可以这样改：{m.group(2)}按自己口味加减就行。"), tu("final_answer", {"recipes": []}))
        if "追问" in text or "多久" in text:
            return resp(NS(type="text", text="按原文的时间来，大约十来分钟。"), tu("final_answer", {"recipes": []}))
        q = text.split("\n")[0]
        if "怎么做" in q:
            return resp(tu("search_by_name", {"query": q.replace("怎么做", "")}))
        if "天气" in q or q.strip() in ("hi", "好累啊"):
            return resp(NS(type="text", text="我只会帮你做菜哦，想吃点什么？"), tu("final_answer", {"recipes": []}))
        return resp(tu("search_recipes", {"include": []}))


class FakeBatches:
    """假的批量接口：create 记下请求；retrieve 直接算完成；results 逐条用假客户端回答。"""
    def __init__(self, cli):
        self.cli, self.store = cli, {}

    def create(self, requests):
        bid = "b" + uuid.uuid4().hex[:6]
        self.store[bid] = requests
        return NS(id=bid, processing_status="in_progress")

    def retrieve(self, bid):
        return NS(id=bid, processing_status="ended", request_counts=NS(succeeded=len(self.store[bid]), errored=0))

    def results(self, bid):
        for r in self.store[bid]:
            m = self.cli.create(**r["params"])
            yield NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=m))


def main():
    from .test_dialog import make_kb
    from .. import tools as TL
    from ..gen import common as C, run as RUN, plan as PL
    tmp = Path(tempfile.mkdtemp())
    C.GEN = tmp
    RUN.GEN = tmp
    kb = make_kb()
    T = TL.ToolsV3(kb, use_dense=False)
    raw = FakeAnthropic(kb)
    PL.TURN_QUOTA = 5
    a = NS(pilot=True, name="pilot", target=8, budget=2.0, workers=2, seed=3, no_dense=True, no_heldout=True, min_quality=0)
    r = RUN.Runner(a, raw=raw, tools=T)
    r.run()
    convs = C.read_jsonl(tmp / "pilot" / "convs.jsonl")
    assert r.n_ok >= 8 and convs, (r.n_ok, len(convs))
    n_turns = sum(len(c["turns"]) for c in convs)
    branches = sum(1 for c in convs if c["branch"] > 0)
    classes = {t["cls"] for c in convs for t in c["turns"]}
    ok_turns = sum(1 for c in convs for t in c["turns"] if t["score"]["ok"])
    print(f"  生成 {len(convs)} 段（分叉出来的 {branches} 段），{n_turns} 轮，规则合格 {ok_turns} 轮，类别 {sorted(classes)}")
    assert all(c["messages"] and c["system"] and "同上" not in c["system"] for c in convs)
    assert all("message" not in [t for t in c["tools"] if t["name"] == "final_answer"][0]["input_schema"]["properties"] for c in convs)
    led = json.loads((tmp / "pilot" / "ledger.json").read_text(encoding="utf-8"))
    assert led["spent"]["haiku_gen"] > 0
    # 接着跑：不重跑已有的
    n_before = len(convs)
    a2 = NS(**{**vars(a), "target": 8})
    r2 = RUN.Runner(a2, raw=raw, tools=T)
    assert r2.n_ok >= 8 and len(C.read_jsonl(tmp / "pilot" / "convs.jsonl")) == n_before
    # 预算到了就停
    a3 = NS(**{**vars(a), "name": "broke", "target": 50})
    r3 = RUN.Runner(a3, raw=raw, tools=T)
    r3.ledger.limit["haiku_gen"] = 0.0005
    r3.run()
    assert r3.stop.is_set() and r3.n_ok < 50
    # 评审 → 报告 → 拼数据
    from ..gen import judge as J, build as B
    J.main(["--name", "pilot", "--wait", "1"], raw=raw)
    J.main(["--name", "pilot", "--wait", "1"], raw=raw)
    graded = C.read_jsonl(tmp / "pilot" / "judge.jsonl")
    assert graded and {g["judge"] for g in graded} == {"haiku", "sonnet"}, {g["judge"] for g in graded}
    assert all(g["pass"] and g["scores"]["dropped"] == 1 for g in graded)        # 引用找不到的那条作废；剩下轻微的不影响合格
    from ..gen import report as RP
    RP.main(["--name", "pilot"])
    rep = (tmp / "pilot" / "report.md").read_text(encoding="utf-8")
    assert "各类合格" in rep and "Haiku 和 Sonnet" in rep
    assert (tmp / "pilot" / "samples.md").exists()
    # 拼训练数据：旧数据转成 v2（没有 message / 同上），新对话按保留规则截断
    from ..chat import CHAT_SYSTEM
    from ..loop import SYSTEM, FINAL_TOOL
    from ..local_llm import to_hf_tools
    B.TRAIN = tmp / "train"
    B.TRAIN.mkdir()
    ft = to_hf_tools([dict(FINAL_TOOL, description="结束这一轮：message 是给用户看的完整回答。" + FINAL_TOOL["description"])])
    old = [{"type": "howto", "tools": ft, "messages": [
               {"role": "system", "content": CHAT_SYSTEM.format(profile="（新对话，尚未记录）")}, {"role": "user", "content": "红烧肉怎么做"},
               {"role": "assistant", "content": "红烧肉做法……", "tool_calls": [{"type": "function", "function": {
                   "name": "final_answer", "arguments": {"message": "同上", "recipes": ["a"]}}}]}]},
           {"type": "recommend", "tools": to_hf_tools([FINAL_TOOL]), "messages": [
               {"role": "system", "content": SYSTEM.format(profile="{}")}, {"role": "user", "content": "有鸡蛋能做啥"},
               {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
                   "name": "final_answer", "arguments": {"message": "可以做番茄炒蛋。", "recipes": ["e"]}}}]}]}]
    with open(B.TRAIN / "sft.jsonl", "w", encoding="utf-8") as f:
        for r in old:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    B.main(["--name", "pilot", "--old", "2"])
    rows = C.read_jsonl(B.TRAIN / "sft2_all.jsonl")
    olds = [r for r in rows if r.get("source") == "stage1"]
    txt = json.dumps(olds, ensure_ascii=False)
    assert len(olds) == 2 and "同上" not in txt and '"message"' not in txt, txt[:500]
    assert any(m.get("content") == "可以做番茄炒蛋。" for r in olds for m in r["messages"])      # 旧“推荐”题的回答挪到文字里
    news = [r for r in rows if r.get("source") == "stage2"]
    assert news and all(r["messages"][-1]["role"] == "assistant" for r in news)
    assert all("同上" not in json.dumps(r["messages"][0], ensure_ascii=False) for r in news)
    # 每轮的去向（select.py）：截断 / 不学 / 分叉重复 / 纠正前的那一轮
    from ..gen.select import statuses
    from ..gen.build import conv_row, tidy
    ok = {"ok": True, "issues": [], "card": []}
    mild = {"ok": False, "issues": [("number", "x")], "card": []}
    bad = {"ok": False, "issues": [("switched", "x")], "card": []}
    T_ = lambda cls, sc, **kw: dict(cls=cls, score=sc, **kw)
    ver = {("t9-0", 0): {"pass": True, "severe": False}, ("t9-0", 1): {"pass": False, "severe": False},
           ("t9-0", 3): {"pass": True, "severe": False}, ("t9-1", 2): {"pass": True, "severe": False}}
    c0 = {"id": "t9-0", "tree": 9, "branch": 0, "turns": [T_("推荐", ok), T_("选择", ok), T_("改菜", mild), T_("追问", ok), T_("改菜", bad), T_("追问", ok)]}
    assert statuses(c0, ver) == ["keep", "mask", "mask", "keep", "cut", "cut"], statuses(c0, ver)
    c1 = {"id": "t9-1", "tree": 9, "branch": 1, "fork_at": 2, "turns": [T_("推荐", ok), T_("选择", ok), T_("改菜", ok)]}
    assert statuses(c1, ver) == ["dup", "dup", "keep"], statuses(c1, ver)
    c2 = {"id": "t9-2", "tree": 9, "branch": 0, "turns": [T_("改菜", bad, fixed_next=True), T_("纠正", ok)]}
    assert statuses(c2, {("t9-2", 1): {"pass": True, "severe": False}}) == ["mask", "keep"]
    # 拼数据：被退回的那次回答删掉；不学的轮次 train=False
    seg = [{"role": "user", "content": [{"type": "text", "text": "q"}]}, {"role": "assistant", "content": [{"type": "text", "text": "错的"}]},
           {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "x", "content": '{"ok": false, "issues": ["…"]}'}]},
           {"role": "assistant", "content": [{"type": "text", "text": "对的"}]}]
    assert [m["content"][0].get("text") for m in tidy(seg)] == ["q", "对的"]
    real = next(c for c in convs if len(c["turns"]) >= 2)
    row = conv_row(real, ["mask", "keep"] + ["cut"] * (len(real["turns"]) - 2))
    flags = [m.get("train") for m in row["messages"] if m["role"] == "assistant"]
    assert False in flags and flags[-1] is True and row["classes"] == [real["turns"][1]["cls"]], flags
    # 救数据：重放状态卡（不调模型）
    from ..gen import rescue as RS
    new, st = RS.rescue_conv(T, real)
    assert st["turns"] == len(real["turns"]) and st["replace_fail"] == 0 and len(new["messages"]) == len(real["messages"])
    # 补跑：凑够各类目标就停
    q = tmp / "quota.json"
    q.write_text(json.dumps({"targets": {"推荐": 3, "问做法": 1}, "have": {"推荐": 2}, "keep_rate": {"推荐": 1.0, "问做法": 1.0}}), encoding="utf-8")
    r4 = RUN.Runner(NS(**{**vars(a), "name": "boost", "target": 100000, "quota": str(q)}), raw=raw, tools=T)
    r4.run()
    assert r4.targets_met() and r4.stop.is_set()
    print("造数据流程测试通过（路线、分叉、检查、存档、续跑、预算、批量评审、报告、样例、轮次去向、拼训练数据、救数据、补跑配额、旧数据转 v2）")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
