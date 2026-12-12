"""第二阶段造数据：跑对话（模拟用户 ↔ 老师），每轮做规则检查，存进 data/gen/<名字>/convs.jsonl。
用法（项目根目录，PowerShell；需要 $env:ANTHROPIC_API_KEY）：
  python -m agent.gen.run --pilot                 # 试跑：60 段对话，总花费约 $1（另有评审约 $2，见 agent.gen.judge）
  python -m agent.gen.run --target 1000           # 放大：凑够 1000 段（每段至少 1 轮合格），预算上限 $20 按分项控制
  随时 Ctrl+C；再运行同一条命令会接着跑（已经跑完的对话不重跑、不重复花钱）。
流程：抽隐藏设定 → 每轮：按路线抽这一轮的情况 → 模拟用户说一句（Haiku；约 10% 的对话里，难的轮次换 Sonnet）
      → 老师回答（Haiku，和网页同一套：v2 交卷 + 状态卡 + 工具；检查不过可以改一次，不用程序兜底）→ 规则检查
      某一轮没过就停在这里（后面的轮次用不上了）；第 2 轮后有 60% 的概率分叉成 2～3 支，各自往下聊。"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")               # 只用 CPU：这台电脑的 NVIDIA 显卡跑久了会死机
import argparse, copy, json, random, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .select import rule_ok, is_valid
from ..issues import visible, severe
from .common import GEN, HAIKU, SONNET, Ledger, MeteredClient, BudgetExceeded, anthropic_client, load_tools, append_jsonl, read_jsonl, compact_out, unique_ids
from .plan import Planner, next_step, ctx_kind, CLASSES, HARD
from . import plan as PL
from .simuser import say
from ..make_sft_data import plain
from .rules import score_turn
from ..state import full_recipe

SONNET_USER_FRAC = 0.10
PILOT_LIMITS = {"haiku_gen": 1.0, "sonnet_user": 0.4, "haiku_judge": 0.3, "sonnet_judge": 3.0, "eval_users": 0.0}   # 试跑：约 $2～3（重评一次 Sonnet 约 $1）


class Runner:
    def __init__(self, a, raw=None, tools=None):
        self.a = a
        self.out = GEN / a.name
        if getattr(a, "fresh", False) and self.out.exists():            # 重新来：旧的挪到一边（不删）
            old = self.out.with_name(f"{a.name}_old_{time.strftime('%m%d_%H%M%S')}")
            self.out.rename(old)
            print(f"旧的 {a.name} 挪到了 {old}")
        self.out.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(self.out / "ledger.json", scale=a.budget / 20.0, override=PILOT_LIMITS if a.pilot else None)
        self.raw = raw or anthropic_client()
        self.tools = tools or load_tools(dense=not a.no_dense)
        heldout = set()
        if not a.no_heldout:
            from ..splits import heldout_ingredients
            from .. import tools as TL
            heldout = heldout_ingredients(self.tools.kb, TL.Tools(self.tools.kb))
        self.planner = Planner(self.tools, split="train", heldout=heldout, seed=a.seed, min_quality=getattr(a, "min_quality", 55))
        self.lock = threading.Lock()
        unique_ids(self.out / "convs.jsonl")
        self.convs = read_jsonl(self.out / "convs.jsonl")
        self.done_trees = {c["tree"] for c in self.convs}
        self.got = {c: 0 for c in CLASSES}                         # 各类（预计）合格的轮数（补配额用）
        self.targets, self.rate = None, {}
        if getattr(a, "quota", ""):                                # 补跑：已有多少（救回来的）+ 各类评审合格率 → 只补差额
            q = json.loads(Path(a.quota).read_text(encoding="utf-8"))
            self.targets, self.rate = q["targets"], q["keep_rate"]
            self.got.update({k: float(v) for k, v in q["have"].items()})
        self.n_ok = 0
        for c in self.convs:
            self._count(c)
        self.stop = threading.Event()
        self.errors_in_a_row = 0                                    # 连续出错的对话数（断网 / 接口故障时停下，退出码 2）

    def _count(self, conv):
        """各类规则合格的轮数（补配额用；补跑时乘上这一类的评审合格率，算“预计能保留几轮”）+ 有效对话数。
        分叉出来的对话，开头和第一条分支一样的那两轮不重复算。"""
        start = conv.get("fork_at", 2) if conv.get("branch", 0) > 0 else 0
        for k, t in enumerate(conv["turns"]):
            if k >= start and rule_ok(t):
                self.got[t["cls"]] = self.got.get(t["cls"], 0) + self.rate.get(t["cls"], 1.0)
        self.n_ok += is_valid(conv)

    def targets_met(self):
        return bool(self.targets) and all(self.got.get(c, 0) >= n for c, n in self.targets.items())

    def session(self):
        from ..chat import ChatSession
        client = MeteredClient(self.raw, self.ledger, "haiku_gen")
        return ChatSession(client, self.tools, model=HAIKU, robust=True, track=True, protocol="v2", mode="teacher", guard=False,
                           max_turns=8, max_tokens=4096)

    def fork(self, ses):
        new = copy.copy(ses)
        for k in ("msgs", "pending", "profile", "state", "usage", "events"):
            setattr(new, k, copy.deepcopy(getattr(ses, k)))
        new.stop_flag = threading.Event()
        return new

    def menu_of(self, ses):
        items = ses.state.items() if ses.state.last_ids and len(ses.state.last_ids) >= 2 else []
        return [n for _, n in items]

    def one_turn(self, ses, conv, rng):
        """跑一轮；返回 True = 合格，可以接着聊。"""
        s, turns = conv["_setting"], conv["turns"]
        last = turns[-1] if turns else None
        detailed = bool(last and full_recipe(last["answer"]))
        kind = ctx_kind(last["cls"] if last else "", len(ses.state.last_ids or []), ses.state.focus() is not None, detailed)
        got, targets = self.route_quota()
        step = conv.pop("_next", None) or next_step(rng, kind, len(turns), got, s, min_turns=conv.get("_min_turns", 3),
                                                    max_turns=conv.get("_max_turns", 7), targets=targets, history=turns,
                                                    exclude=conv.get("_start_exclude", ()) if not turns else ())
        if step is None:
            return False
        step = self.adjust_step(step, conv)
        menu = self.menu_of(ses)
        hard = any(p["cls"] in HARD for p in step["parts"]) or step["cls"] == "复合"
        bucket, model = self.pick_user(conv, hard)
        u = self.after_say(say(self.raw, self.ledger, bucket, model, s, step, turns, menu), conv)
        st_before = copy.deepcopy(ses.state)
        _, ref = copy.deepcopy(ses.state).update(u["utterance"], self.tools.kb)
        focus = ses.state.focus_of(ref)                             # 这一轮在聊的菜（说了第几道就是那道，否则是上一轮讲的那道）
        n0 = len(ses.msgs)
        t0 = time.time()
        msg, traj, final = ses.ask(u["utterance"])
        from .. import guard as G
        said = G.extract(" ".join([t["utterance"] for t in turns] + [u["utterance"]]))   # 用户说过的过敏 / 忌口（没说过的不算）
        truth_al = sorted(set(conv["_allergens"]) | set(said["allergens"]))
        sc = score_turn(self.tools, st_before, u["utterance"], u["labels"], step, final, traj, list(ses.events),
                        allergens=truth_al, diets=said["diets"], focus=focus, menu=menu)
        if not u["label_ok"]:
            sc["ok"] = False
            sc["issues"].append(("label", "模拟用户的标签不合要求"))
        conv["_allergens"] = sorted(set(truth_al) | set(sc["truth"]["allergy"]))
        turns.append({"i": len(turns), "cls": step["cls"], "step": step, "utterance": u["utterance"], "labels": u["labels"],
                      "user_model": u["model"], "menu": menu, "focus": focus, "msg_start": n0, "sent": ses.last_sent,
                      "answer": msg, "final": {k: v for k, v in final.items() if not k.startswith("_")},
                      "traj": [{"tool": x["tool"], "args": x.get("args"), "out": compact_out(x.get("out"))} for x in traj],
                      "events": list(ses.events), "score": sc, "secs": round(time.time() - t0, 1)})
        return self.go_on(conv, sc)

    def route_quota(self):
        """路线按什么缺口加权：造训练数据时按各类已有多少（缺得多的多抽）。"""
        return self.got, self.targets

    def adjust_step(self, step, conv):
        """抽好这一轮要做的事之后、模拟用户说话之前：造训练数据时原样用（评测集在这里加“多推荐几个”）。"""
        return step

    def after_say(self, u, conv):
        """模拟用户说完之后、打分之前：造训练数据时原样用（评测集在这里修标签）。"""
        return u

    def pick_user(self, conv, hard):
        """这一轮谁扮用户：Sonnet 对话里难的轮次用 Sonnet；Sonnet 用户的钱花完就改用 Haiku，不停整个生成。"""
        use_sonnet = conv["sonnet_user"] and hard and self.ledger.left("sonnet_user") > 0.05
        return ("sonnet_user", SONNET) if use_sonnet else ("haiku_gen", HAIKU)

    def go_on(self, conv, sc):
        """这一轮之后接着聊吗。合格 → 接着聊。
        不合格、但用户看得出来（没用上说过的食材、换了菜、用了不吃的东西…）→ 下一轮让模拟用户指出来（纠正），老师改正的那一轮进训练数据；
        不合格、用户看不出来、也不严重 → 这一轮不学（select.py 标成“不学”），接着聊；
        状态卡说错、或者严重 → 停（后面的回答可能顺着错的说下去）。"""
        if sc["ok"]:
            return True
        codes = [c for c, _ in sc["issues"]]
        shown = [(c, m) for c, m in sc["issues"] if visible(c)]
        if shown and not sc["card"] and "label" not in codes and len(conv["turns"]) < 6 and conv["turns"][-1]["cls"] != "纠正":   # 纠正了还错：不再追着纠正
            conv["_next"] = {"cls": "纠正", "parts": [{"cls": "纠正", "sub": "指出问题", "issue": shown[0][1], "codes": [c for c, _ in shown]}]}
            conv["turns"][-1]["fixed_next"] = True
            return True
        return not sc["card"] and not any(severe(c) for c in codes)

    def run_tree(self, tid):
        if self.stop.is_set() or tid in self.done_trees:
            return
        rng = random.Random(f"{self.a.seed}-{tid}")
        setting = self.planner.setting(f"t{tid}")
        base = {"tree": tid, "_setting": setting, "turns": [], "sonnet_user": rng.random() < SONNET_USER_FRAC, "_allergens": []}
        ses = self.session()
        try:
            alive = True
            while alive and len(base["turns"]) < 2:
                alive = self.one_turn(ses, base, rng)
            branches = [(ses, base)]
            if alive and "_next" not in base and rng.random() < 0.6:   # 分叉：同一个开头，接 2～3 种不同的下一步（下一轮已经定了要纠正的不分叉）
                last = base["turns"][-1]
                detailed = full_recipe(last["answer"])
                kind = ctx_kind(last["cls"], len(ses.state.last_ids or []), ses.state.focus() is not None, detailed)
                used, branches = set(), []
                for _ in range(rng.choice([2, 3])):
                    step = next_step(rng, kind, 2, self.got, setting, exclude=used, targets=self.targets, history=base["turns"])
                    if step is None:
                        break
                    used.add(step["cls"])
                    b = copy.deepcopy({k: v for k, v in base.items() if k != "_setting"})
                    b["_setting"], b["_next"] = copy.deepcopy(setting), step
                    branches.append((self.fork(ses), b))
                branches = branches or [(ses, base)]
            for k, (bs, conv) in enumerate(branches):
                ok = alive
                while ok and len(conv["turns"]) < 7 and not self.stop.is_set():
                    ok = self.one_turn(bs, conv, rng)
                self.save(conv, bs, k)
        except BudgetExceeded as e:
            print(f"\n[预算] {e}：停止生成新对话（已生成的都保存了）")
            self.stop.set()

    def save(self, conv, ses, k):
        if not conv["turns"]:
            return
        rec = {"id": f"t{conv['tree']}-{k}", "tree": conv["tree"], "branch": k, "fork_at": 2, "setting": conv["_setting"].to_dict(),
               "sonnet_user": conv["sonnet_user"], "turns": conv["turns"], "system": ses.system, "tools": ses.schemas,
               "messages": plain(ses.msgs)}
        with self.lock:
            append_jsonl(self.out / "convs.jsonl", rec)
            self._count(rec)
            n = self.n_ok
        ok = sum(1 for t in conv["turns"] if t["score"]["ok"])
        print(f"  对话 {rec['id']}：{len(conv['turns'])} 轮，合格 {ok} 轮（{'、'.join(t['cls'] for t in conv['turns'])}）"
              f" | 有效对话 {n}/{self.a.target} | 已花 ${sum(self.ledger.spent.values()):.3f}", flush=True)
        if n >= self.a.target or self.targets_met():
            self.stop.set()

    def run(self):
        start = max(self.done_trees, default=-1) + 1
        print(f"开始：已有 {len(self.convs)} 段（有效 {self.n_ok}），目标 {self.a.target} 段；同时跑 {self.a.workers} 段；预算上限 ${self.a.budget}")
        if self.targets:
            print("各类目标 / 现有（预计）：" + "，".join(f"{c} {self.got.get(c, 0):.0f}/{n}" for c, n in self.targets.items()))
        tid = start
        if self.targets_met():
            print("各类目标都已经够了，不用再生成")
            self.stop.set()
        with ThreadPoolExecutor(self.a.workers) as ex:
            futs = []
            while not self.stop.is_set() and tid < start + self.a.target * 3:
                futs = [f for f in futs if not f.done()]
                if len(futs) >= self.a.workers * 2:
                    time.sleep(0.5)
                    continue
                futs.append(ex.submit(self._safe_tree, tid))
                tid += 1
        print("\n" + self.ledger.summary())
        if self.targets:
            print("各类目标 / 现有（预计）：" + "，".join(f"{c} {self.got.get(c, 0):.0f}/{n}" for c, n in self.targets.items()))
        print(f"\n完成：有效对话 {self.n_ok} 段。下一步：python -m agent.gen.judge --name {self.a.name}")

    def _safe_tree(self, tid):
        try:
            self.run_tree(tid)
            self.errors_in_a_row = 0
        except Exception as e:                                      # 一段出错不影响其它段
            import traceback
            self.errors_in_a_row += 1
            if self.errors_in_a_row >= 30:
                print("  [出错] 连续 30 段出错（多半是断网或接口故障）：先停下")
                self.stop.set()
            print(f"  [出错] 对话 t{tid}：{type(e).__name__}: {e}")
            append_jsonl(self.out / "errors.jsonl", {"tree": tid, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-2000:]})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="试跑：60 段，预算 $2（按分项等比例缩小），存到 data/gen/pilot")
    ap.add_argument("--target", type=int, default=1000, help="有效对话（至少 1 轮合格）凑够多少段就停")
    ap.add_argument("--budget", type=float, default=20.0, help="总预算（美元），按分项比例分配")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--name", default="main")
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--no-dense", action="store_true", help="检索不用向量模型（只用 BM25）")
    ap.add_argument("--no-heldout", action="store_true", help="不排除留出的食材（只在测试时用）")
    ap.add_argument("--fresh", action="store_true", help="重新来：把同名的旧结果挪到一边（不删），从头生成")
    ap.add_argument("--quota", default="", help="补跑：配额文件（各类目标、已有多少、评审合格率），由 agent.gen.rescue 生成；凑够就停")
    a = ap.parse_args(argv)
    if a.pilot:
        a.name, a.target, a.budget = "pilot", 60, 2.0
        PL.TURN_QUOTA = 15                                       # 试跑：每类约 15 轮就算够，让各类都轮得到
    r = Runner(a)
    r.run()
    if r.errors_in_a_row >= 30:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
