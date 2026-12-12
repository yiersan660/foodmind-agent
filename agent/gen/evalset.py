"""第二阶段多轮评测集：和造训练数据同一套流程（模拟用户 ↔ 老师），但题目、菜、食材都和训练数据分开。
  python -m agent.gen.evalset --split test --plan 只算账（不花钱）：还要多少棵树、多少钱、哪一类卡脖子、上限够不够
  python -m agent.gen.evalset --split pilot      试跑 30 段（测试集的设置），看样例和花费
  python -m agent.gen.evalset --split dev        验证集：约 500 道题（全部 Haiku 扮用户）
  python -m agent.gen.evalset --split test       测试集：约 1000 道题（25% 的对话 Sonnet 扮用户；1/4 带没见过的食材；标签复查）
  默认一条命令做完：生成 → 标签复查（试跑、测试集）→ 导出题目；--steps 可以只做其中几步。随时 Ctrl+C，再运行同一条命令接着做。
评测方式是“固定历史”：第 k 道题 = 前 k-1 轮（用户原话 + 当时的状态卡 + 老师的回答）+ 第 k 轮用户原话，只让被测模型答这一轮。
  - 老师每一轮都回答（最后一轮也答）：既当后面题目的历史，也给“API 上的 Haiku”算一行分数
  - 老师答错了：这一轮照样是题目；但后面的历史不干净了，这段对话就停 ——
    例外：错误用户看得出来，下一轮就让模拟用户指出来（纠正题，考模型能不能接住改对），和训练数据的规则一样
  - 对话 3～5 轮；长度按小模型实际看到的算：历史超过约 11000 token 就停；历史 + 这一轮超过 16000 的题不要（本地上下文 16384）
  - 模拟用户从上一条回答里抄进标签的食材，程序先删掉（评测打分用修过的标签，在 questions.jsonl 里）
  - 原话、当时的状态卡、当时的程序版本都存下（评测默认用存下的卡，题目永远不变）
  - 缺题的类在主干上分单轮分支：选择（老师列了菜单）、更新状态 / 闲聊无关 / 无解（第 1 轮之后）；每棵树最多 3 条、每类 1 条；
    分支里和主干一样的开头不算题；统计按树分组
  - 查重看整段输入：第 1 轮句子和训练数据 / 评测集前面的第一句一样才去掉；第 2 轮以后历史里的菜不同，不去掉；同一段对话里重复说的去掉
结果在 data/eval_mt/<split>/：convs.jsonl（对话）、questions.jsonl（题目清单 + 去掉的原因）、audit.jsonl（标签复查）、summary.md。"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import argparse, copy, hashlib, json, random, re, subprocess, threading, time
from collections import Counter, defaultdict
from pathlib import Path
from ..issues import visible, severe
from .common import (GEN, HAIKU, SONNET, Ledger, BudgetExceeded, anthropic_client, load_tools, append_jsonl, read_jsonl,
                     unique_ids, cost, tool_input, must_call, tool_choice_for)
from .plan import Planner, Setting, CLASSES, next_step, ctx_kind, make_part, AFTER, COMBOS
from ..state import full_recipe
from .run import Runner
from .simuser import describe
from .build import tidy
from ..make_sft_data import plain

EVAL = Path("data/eval_mt")
# 各类题目数（导出时去掉不合格的题以后大约还剩九成）。纠正题只有老师真答错、或用户“记错了”时才有，定得少一些，凑不够不硬凑。
TARGETS = {
    "test": {"推荐": 110, "问做法": 110, "选择": 110, "改菜": 135, "追问": 120, "更新状态": 110, "纠正": 45, "闲聊无关": 70, "复合": 120, "无解": 70},
    "dev": {"推荐": 55, "问做法": 55, "选择": 55, "改菜": 65, "追问": 60, "更新状态": 55, "纠正": 20, "闲聊无关": 35, "复合": 60, "无解": 35},
}
TARGETS["pilot"] = {k: 0 for k in CLASSES}                         # 试跑：只看段数
BEST_EFFORT = {"纠正"}
MAX_CONVS = {"test": 300, "dev": 260, "pilot": 30}                # 段数上限（纠正题凑不够时，到这里也停）
SONNET_FRAC = {"test": 0.25, "dev": 0.0, "pilot": 0.25}
HELDOUT_EVERY = {"test": 4, "dev": 0, "pilot": 4}                 # 每 4 段里 1 段带没见过的食材
DISH_SPLIT = {"test": "test", "dev": "dev", "pilot": "test"}
SEED = {"test": 101, "dev": 202, "pilot": 303}
# 分项上限（美元）。按第一次试跑的实际单价（老师 + Haiku 用户每轮约 $0.0018，Sonnet 用户每句约 $0.0044）：
# 加上补题分支：测试集约 $3.4～3.8（老师 + Haiku 用户约 $2.5、Sonnet 扮用户约 $1.2、标签复查约 $0.4），验证集约 $1.85
CAPS = {"test": {"haiku_gen": 3.0, "sonnet_user": 2.0, "haiku_judge": 0.3, "sonnet_judge": 0.8, "eval_users": 0},
        "dev": {"haiku_gen": 1.95, "sonnet_user": 0, "haiku_judge": 0, "sonnet_judge": 0, "eval_users": 0},
        "pilot": {"haiku_gen": 0.4, "sonnet_user": 0.3, "haiku_judge": 0.05, "sonnet_judge": 0.15, "eval_users": 0}}
MIN_QUALITY = 55                                                  # 答案菜的菜谱完整度下限（和训练数据一样）
# 长度按“小模型实际看到的内容”算（不含老师的内部思考）：有 Qwen 分词器就算真实 token，没有就粗估。
# 被测模型答题时自己也要查工具、写回答（老师这一轮中位数约 1600、九成在 4500 以内），所以：
HIST_LIMIT = 11000                                                # 历史（系统提示 + 工具说明 + 前面的轮次）超过就停，不再往后出题
TURN_FIT = 16000                                                  # 历史 + 老师这一轮 超过就不要这道题（本地上下文 16384）
TOKENIZER = "D:/models/Qwen2.5-1.5B-Instruct"
TURNS = (3, 4, 5)
MAX_TURNS = 6                                                     # 加上“纠正”最多 6 轮
AUDITED = {"test", "pilot"}                                       # 做标签复查的
AUDIT_MARGIN = 0.08                                               # 复查会去掉的比例（试跑约 8%）：这几份按目标多生成这么多
START_EXCLUDE = {"闲聊无关·无关"}   # 第 1 轮不抽纯闲聊：“今天天气咋样”这类话几乎都和训练数据的第一句一样（验证集 20 次里 17 次），导出时被去掉、白花钱；
                                  # 闲聊改在聊天中途用分支补。只排除这一项：“打招呼 + 问能做啥”（复合）照常抽，它是复合题的主要来源
SELECT_PER_MENU = 3               # 每个菜单最多出几道选择题（连同主干自己在这里选的）：选不同的菜、用不同的说法
ASK_LIST = {"test": 0.4, "dev": 0.0, "pilot": 0.4}   # 这么多比例的树：第 1 轮推荐时用户顺口说“多推荐几道”（让菜单多出现；数据里标 ask_list，可以分开看分数）
REGIME = "plan-3"                 # 生成规则的版本（--plan 优先用同一版规则生成的树来估产出）
BRANCH_MAX = 3                                                    # 每棵树最多分几条单轮分支（缺题的类，每类最多 1 条）
# “问一道库里没有的菜”：和训练用的 plan.OUT_DISHES 不重复；生成时还会再确认知识库里搜不到
EVAL_OUT_DISHES = ["红烧河豚", "烤全羊", "九转大肠", "法式鹅肝", "德国猪肘", "意式烩饭", "英式炸鱼薯条", "土耳其烤肉", "日式鳗鱼饭",
                   "俄式红菜汤", "希腊沙拉", "秘鲁酸橘汁腌鱼", "烤乳猪", "清蒸鲥鱼", "扒驼峰", "新加坡辣椒蟹", "印尼巴东牛肉", "马来西亚叻沙", "瑞典肉丸"]
FINGERPRINT_FILES = ["agent/lexicon.py", "agent/state.py", "agent/context.py", "agent/policy.py", "agent/consistency.py",
                     "agent/issues.py", "agent/prompts.py", "agent/chat.py", "agent/tools.py"]


def est_tokens(x):
    """粗估 token 数（和 build.py 没给分词器时一样：JSON 字数 × 0.7）。"""
    return int(len(json.dumps(x, ensure_ascii=False, default=str)) * 0.7)


class Lengths:
    """一段对话（Anthropic 格式）在小模型那边有多长：转成训练时的格式（去掉被退回的回答、去掉老师的内部思考），
    有 Qwen 分词器就按训练时的聊天模板算真实 token，没有就粗估。"""

    def __init__(self, path=TOKENIZER):
        self.tok, self.method = None, "粗估（JSON 字数 × 0.7）"
        if path and Path(path).exists():
            try:
                from transformers import AutoTokenizer
                self.tok = AutoTokenizer.from_pretrained(path)
                self.method = f"Qwen 分词器（{Path(path).name}）"
            except Exception as e:                                     # noqa：没装 transformers 也能跑
                print(f"  （分词器没加载成：{type(e).__name__}，改用粗估）")

    def of(self, system, tools, msgs):
        from ..local_llm import to_hf_messages, to_hf_tools
        hf, ht = to_hf_messages(system, tidy(plain(msgs))), to_hf_tools(tools)
        if self.tok is None:
            return est_tokens(hf) + est_tokens(ht)
        from ..train_sft import render
        return len(self.tok(render(self.tok, hf, ht), add_special_tokens=False).input_ids)

    def text(self, s):
        return len(self.tok(s, add_special_tokens=False).input_ids) if self.tok is not None else est_tokens(s)


COPY_PRONE = {"追问", "改菜", "选择", "纠正", "闲聊无关"}           # 在聊某道菜时的话：模拟用户容易把那道菜的原料抄进标签
# （推荐 / 问做法 / 更新状态的食材是用户自己说的，可能换了说法：说 gin、标“金酒”，不动，留给复查）


def fix_labels(labels, utterance, prev_answer):
    """模拟用户常把上一条回答里的原料抄进标签（“火候怎么掌握”却标了三样原料）：这句话里找不到、上一条回答里有的食材，删掉。
    换了说法的（说 gin、标“金酒”）不在上一条回答里，不删，留给复查。返回 (修过的标签, 删掉的食材)。"""
    from ..normalize import canon
    from .plan import ALLERGENS
    out, removed = [], []
    for l in labels or []:
        l = dict(l)
        if l.get("items") and l.get("intent") in COPY_PRONE and l.get("sub") != "过敏":   # 只修容易抄的几类；过敏标签一样都不动
            keep = []
            for x in l["items"]:
                if x and x not in ALLERGENS and x not in utterance and canon(x) not in utterance and \
                        (x in (prev_answer or "") or canon(x) in (prev_answer or "")):
                    removed.append(x)
                else:
                    keep.append(x)
            l["items"] = keep
        out.append(l)
    return out, removed


def fingerprint():
    """当时的程序版本：git 提交号（有没有没提交的改动）+ 认话 / 检查相关文件的指纹。"""
    fp = {"files": {}}
    for f in FINGERPRINT_FILES:
        p = Path(f)
        fp["files"][f] = hashlib.md5(p.read_bytes()).hexdigest()[:10] if p.exists() else ""
    try:
        fp["git"] = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
        fp["dirty"] = bool(subprocess.run(["git", "status", "--porcelain", "agent"], capture_output=True, text=True, timeout=10).stdout.strip())
    except Exception:                                                  # noqa：没装 git 也能跑
        fp["git"], fp["dirty"] = "", None
    return fp


def fork_at(conv):
    """分支（branch > 0）：前 fork_at 轮和主干一模一样，不算题（主干里已经算过）。"""
    return conv.get("fork_at", 0) if conv.get("branch", 0) > 0 else 0


def norm_utt(s):
    """查重用：口语说法统一（咋→怎么、点解→为什么…，和状态卡用的同一张表），再去掉空白、标点、表情、语气词，英文小写。"""
    from ..lexicon import spoken
    s = re.sub(r"[\s\W_]+", "", spoken((s or "").lower()))
    return re.sub(r"[啊呀吧呢吗嘛啦哈呗噢喔哇嗯哦么耶咯]", "", s)


class EvalRunner(Runner):
    """沿用 run.Runner 的一轮流程（one_turn：模拟用户说 → 老师答 → 规则检查），只改：抽题、谁扮用户、什么时候停、存什么。"""

    def __init__(self, a, raw=None, tools=None):
        self.a, self.split = a, a.split
        self.out = EVAL / a.split
        self.out.mkdir(parents=True, exist_ok=True)
        self.ledger = Ledger(self.out / "ledger.json", override=CAPS[a.split])
        self.raw = raw or anthropic_client()
        self.tools = tools or load_tools(dense=not a.no_dense)
        from ..splits import heldout_ingredients
        from .. import tools as TL
        H = heldout_ingredients(self.tools.kb, TL.Tools(self.tools.kb))
        kw = dict(split=DISH_SPLIT[a.split], seed=SEED[a.split], out_dishes=EVAL_OUT_DISHES, allergy_p=0.3, diet_p=0.1, min_quality=MIN_QUALITY)
        self.planner = Planner(self.tools, heldout=H, **kw)
        self.planner_h = Planner(self.tools, require=H, **kw) if HELDOUT_EVERY[a.split] else None
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.errors_in_a_row = 0
        self.fp = fingerprint()
        self.L = Lengths(getattr(a, "tokenizer", TOKENIZER))
        print(f"长度算法：{self.L.method}")
        meta = self.out / "meta.json"
        if meta.exists():
            old = json.loads(meta.read_text(encoding="utf-8"))
            if (old.get("program") or {}).get("files") != self.fp["files"]:   # 只比认话 / 检查的文件（提交一下 git 不算变）
                print("⚠️ 程序和这一批开始时不一样（认话 / 检查相关的文件变了）：接着生成的对话用的是新程序的状态卡。"
                      "每段对话都记了自己的程序版本；如果不是有意改的，建议用 --fresh 重新来。")
            if old.get("length") and old["length"] != self.L.method:
                print(f"⚠️ 长度算法和这一批开始时不一样（之前：{old['length']}；现在：{self.L.method}）")
        else:
            meta.write_text(json.dumps({"split": a.split, "program": self.fp, "length": self.L.method, "targets": TARGETS[a.split], "max_convs": MAX_CONVS[a.split],
                                        "started": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False, indent=1), encoding="utf-8")
        unique_ids(self.out / "convs.jsonl")
        self.convs = read_jsonl(self.out / "convs.jsonl")
        self.done_trees = {c["tree"] for c in self.convs}
        self.targets = TARGETS[a.split] if any(TARGETS[a.split].values()) else None
        if self.targets and a.split in AUDITED:                        # 标签复查还会去掉约 5～8%：多生成一点
            self.targets = {c: int(n * (1 + AUDIT_MARGIN) + 0.5) for c, n in self.targets.items()}
        self.train_first, _ = train_utterances()                       # 计数时就按导出的查重规则扣掉（不然以为够了、其实导出后不够）
        self.eval_first = set()
        if a.split == "test" and (EVAL / "dev" / "convs.jsonl").exists():
            self.eval_first = {norm_utt(c["turns"][0]["utterance"]) for c in read_jsonl(EVAL / "dev" / "convs.jsonl")
                               if c["turns"] and not fork_at(c)}
        self.got, self.rate = {c: 0 for c in CLASSES}, {}
        self.inflight = Counter()                                      # 别的树已经安排、还没存下来的分支（几棵树同时跑时不重复补）
        self.n_ok = 0
        for c in self.convs:
            self._count(c)

    # ---------- 计数：每一轮（标签合格的）都是一道题
    def _count(self, conv):
        """各类题目数，按导出时的规则数（分支里和主干一样的开头、标签不合要求、第一句和训练数据 / 前面的题一样、同一段对话里重复说的都不算）；
        段数按“树”算（一棵树 = 主干 + 分出来的分支）。"""
        said = set()
        for k, t in enumerate(conv["turns"]):
            nu = norm_utt(t["utterance"])
            dup = nu in said or (k == 0 and (nu in self.train_first or nu in self.eval_first))
            said.add(nu)
            if k == 0 and not fork_at(conv):
                self.eval_first.add(nu)
            if k >= fork_at(conv) and label_ok(t) and not dup:
                self.got[t["cls"]] = self.got.get(t["cls"], 0) + 1
        self.n_ok += conv.get("branch", 0) == 0

    def targets_met(self):
        """纠正题靠老师真答错，凑不够不硬凑：其它类都够了就停（不然别的类会多出很多、白花钱）。"""
        return bool(self.targets) and all(self.got.get(c, 0) >= n for c, n in self.targets.items() if c not in BEST_EFFORT)

    def pick_user(self, conv, hard):
        """Sonnet 对话：每一轮都由 Sonnet 扮用户（测换一种说话习惯还认不认得）。"""
        if conv["sonnet_user"] and self.ledger.left("sonnet_user") > 0.05:
            return "sonnet_user", SONNET
        return "haiku_gen", HAIKU

    def route_quota(self):
        """评测集：主干按固定比例自然地聊（不看缺口），各类补平全靠分支。这样主干的产出稳定，--plan 才算得准。"""
        return {}, None

    def adjust_step(self, step, conv):
        """标了 ask_list 的树：第 1 轮如果是推荐（含“打招呼 + 推荐”），让用户顺口说想多看几个选择。"""
        if conv.get("ask_list") and not conv["turns"]:
            step = copy.deepcopy(step)
            for p in step["parts"]:
                if p["cls"] == "推荐":
                    p["want_list"] = True
        return step

    def hist_tokens(self, ses):
        return self.L.of(ses.system, ses.schemas, ses.msgs)

    def after_say(self, u, conv):
        prev = conv["turns"][-1]["answer"] if conv["turns"] else ""
        u = dict(u)
        u["labels_raw"] = u["labels"]
        u["labels"], conv["_removed"] = fix_labels(u["labels"], u["utterance"], prev)
        return u

    def one_turn(self, ses, conv, rng):
        n0, before = len(conv["turns"]), self.hist_tokens(ses)
        go = super().one_turn(ses, conv, rng)
        removed = conv.pop("_removed", [])
        if len(conv["turns"]) == n0:                                   # 路线说结束了：没有新的一轮
            return False
        t = conv["turns"][-1]
        t["labels_removed"] = removed                                  # 程序从标签里删掉的“抄来的食材”
        t["q_tokens"] = before + self.L.text(t["sent"])               # 这道题的输入（历史 + 这一句）有多长
        t["hist_tokens"] = self.hist_tokens(ses)                       # 加上老师这一轮（工具结果 + 回答）以后
        if go and t["hist_tokens"] > HIST_LIMIT:
            conv.pop("_next", None)
            t.pop("fixed_next", None)
            t["stop"] = "长度"
            return False
        return go

    def go_on(self, conv, sc):
        """评测集：后面的题要用干净的历史。合格 → 接着聊；
        错误用户看得出来（状态卡没说错、标签合格、上一轮不是纠正）→ 下一轮让模拟用户指出来（纠正题）；其余 → 停。"""
        t = conv["turns"][-1]
        if sc["ok"]:
            return True
        codes = [c for c, _ in sc["issues"]]
        shown = [(c, m) for c, m in sc["issues"] if visible(c)]
        if shown and not sc["card"] and "label" not in codes and t["cls"] != "纠正" and len(conv["turns"]) < MAX_TURNS:
            conv["_next"] = {"cls": "纠正", "parts": [{"cls": "纠正", "sub": "指出问题", "issue": shown[0][1], "codes": [c for c, _ in shown]}]}
            t["fixed_next"] = True
            return True
        t["stop"] = "状态卡说错" if sc["card"] else "严重" if any(severe(c) for c in codes) else "标签" if "label" in codes else "老师答错"
        return False

    def short(self, cls, extra=0):
        """这一类还缺不缺（已有的 + 别的树已经安排、还没存的 + 这棵树刚安排的）。"""
        return not self.targets or self.got.get(cls, 0) + self.inflight[cls] + extra < self.targets.get(cls, 0)

    def snapshot(self, ses, conv):
        """主干每聊完一轮存一份当时的局面（只占内存）：聊完以后再决定在哪里分支。这一轮出错、下一轮要纠正时不存（历史不干净）。"""
        if "_next" in conv or not conv["turns"]:
            return None
        t = conv["turns"][-1]
        kind = ctx_kind(t["cls"], len(ses.state.last_ids or []), ses.state.focus() is not None, full_recipe(t["answer"]))
        menu = self.menu_of(ses) if len(self.menu_of(ses)) >= 2 and not full_recipe(t["answer"]) else []
        t["snap_menu"] = len(menu)                                     # 记下来：--plan 按生成时同一个判断估选择题的名额
        c = copy.deepcopy({x: v for x, v in conv.items() if x != "_setting"})
        c["_setting"] = copy.deepcopy(conv["_setting"])
        return {"k": len(conv["turns"]), "ses": self.fork(ses), "conv": c, "kind": kind, "menu": menu}

    def allowed(self, snap):
        """这个局面下，用户接下来可以问的类（不含选择、纠正）：路线表里这个局面能接的 + 有组合就能问复合 + 随时能问的三类。"""
        out = {k.split("·")[0] for k in AFTER.get(snap["kind"], {}) if k != "END"} - {"选择", "纠正"}
        if snap["kind"] in COMBOS:
            out.add("复合")
        out |= {"更新状态", "闲聊无关"} | ({"无解"} if snap["conv"]["_setting"].nosol else set())
        return out

    def plan_branches(self, snaps, base, rng):
        """主干聊完以后统一分配分支名额（每棵树最多 BRANCH_MAX 条）：
          ① 先给难得的局面：每个菜单分 SELECT_PER_MENU 道选择题（连同主干自己在这里选的），选不同的菜、用不同的说法；
          ② 剩下的名额：按缺得最多的类，挑一个能接这一类的局面（除选择外每类最多 1 条；主干在这个局面的下一轮问过的类不再分）。
        返回 [(局面, 这一轮要做的事)]。"""
        nxt = lambda k: base["turns"][k]["cls"] if len(base["turns"]) > k else None
        out, used, extra = [], set(), Counter()
        for sp in snaps:
            if not sp["menu"] or len(out) >= BRANCH_MAX:
                continue
            taken = {int(l.get("pick") or 0) for l in base["turns"][sp["k"]]["labels"] if l.get("intent") == "选择"} \
                if nxt(sp["k"]) == "选择" else set()                   # 主干在这里已经选过的那道，分支不再选
            picks = [i for i in range(1, len(sp["menu"]) + 1) if i not in taken]
            rng.shuffle(picks)
            forms = ["编号", "第几道", "菜名片段"]
            rng.shuffle(forms)
            for j in range(SELECT_PER_MENU - (nxt(sp["k"]) == "选择")):
                if len(out) >= BRANCH_MAX or not self.short("选择", extra["选择"]) or j >= len(picks):
                    break
                part = {"cls": "选择", "sub": "", "form": forms[j % len(forms)], "pick_n": picks[j]}
                out.append((sp, {"cls": "选择", "parts": [part]}))
                extra["选择"] += 1
        while len(out) < BRANCH_MAX:
            cands = {}
            for sp in snaps:
                for c in self.allowed(sp):
                    if c not in used and c != nxt(sp["k"]) and self.short(c, extra[c]):
                        cands.setdefault(c, []).append(sp)
            if not cands:
                break
            need = lambda c: 1 - (self.got.get(c, 0) + self.inflight[c] + extra[c]) / max(1, self.targets.get(c, 1)) if self.targets else rng.random()
            c = max(sorted(cands), key=need)
            sp = rng.choice(cands[c])
            s = sp["conv"]["_setting"]
            if c == "复合":
                a, b = rng.choice(COMBOS[sp["kind"]])
                step = {"cls": "复合", "parts": [make_part(rng, a, copy.deepcopy(s)), make_part(rng, b, copy.deepcopy(s))]}
            else:
                sub = rng.choice(["无关", "闲聊"]) if c == "闲聊无关" else ""      # 聊天中途不会再“打招呼”
                step = {"cls": c, "parts": [make_part(rng, c, copy.deepcopy(s), sub)]}
            out.append((sp, step))
            used.add(c)
            extra[c] += 1
        return out

    def talk(self, ses, conv, rng, snaps=None):
        """一条对话聊到底。主干：每轮之后存一份局面（snaps）；分支：只聊分叉那一轮（出错也不再接纠正）。"""
        ok = True
        while ok and not self.stop.is_set() and len(conv["turns"]) < MAX_TURNS:
            if conv.get("branch", 0) and len(conv["turns"]) > conv["fork_at"]:
                conv.pop("_next", None)
                conv["turns"][-1].pop("fixed_next", None)
                break
            if len(conv["turns"]) >= conv["n_plan"] and "_next" not in conv:
                break
            ok = self.one_turn(ses, conv, rng)
            if ok and snaps is not None and len(conv["turns"]) < MAX_TURNS:
                sp = self.snapshot(ses, conv)
                if sp:
                    snaps.append(sp)

    def run_tree(self, tid):
        if self.stop.is_set() or tid in self.done_trees:
            return
        rng = random.Random(f"eval-{self.split}-{SEED[self.split]}-{tid}")
        held = bool(HELDOUT_EVERY[self.split]) and tid % HELDOUT_EVERY[self.split] == HELDOUT_EVERY[self.split] - 1
        planner = self.planner_h if held else self.planner
        setting = planner.setting(f"{self.split}{tid}", rng=rng)
        n = rng.choice(TURNS)
        conv = {"tree": tid, "_setting": setting, "turns": [], "sonnet_user": rng.random() < SONNET_FRAC[self.split],
                "_allergens": [], "_min_turns": n, "_max_turns": n, "heldout": held, "n_plan": n, "branch": 0, "fork_at": 0,
                "_start_exclude": START_EXCLUDE, "ask_list": rng.random() < ASK_LIST[self.split]}
        ses, done, plan = self.session(), [], []
        try:
            snaps = []
            self.talk(ses, conv, rng, snaps)
            if not self.stop.is_set():
                with self.lock:
                    plan = self.plan_branches(snaps, conv, rng)
                    for _, step in plan:
                        self.inflight[step["cls"]] += 1
            for j, (sp, step) in enumerate(plan, 1):
                b = copy.deepcopy({x: v for x, v in sp["conv"].items() if x != "_setting"})
                b["_setting"] = copy.deepcopy(sp["conv"]["_setting"])
                b.update(_next=step, branch=j, fork_at=sp["k"], n_plan=sp["k"] + 1, _max_turns=sp["k"] + 1)
                bs = self.fork(sp["ses"])
                self.talk(bs, b, rng)
                done.append((b, bs))
        except BudgetExceeded as e:
            print(f"\n[预算] {e}：停止生成新对话（这棵树已经聊完的部分照样保存）")
            self.stop.set()
        finally:
            for b, bs in done:                                         # 先存分支、最后存主干（主干存了才算这棵树做完）
                self.save(b, bs)
            with self.lock:
                for _, step in plan:
                    self.inflight[step["cls"]] -= 1
            self.save(conv, ses)

    def save(self, conv, ses, k=0):
        if not conv["turns"]:
            return
        j = conv.get("branch", 0)
        rec = {"id": f"{self.split}{conv['tree']}" + (f"-b{j}" if j else ""), "tree": conv["tree"], "branch": j,
               "fork_at": conv.get("fork_at", 0), "split": self.split, "heldout": conv["heldout"],
               "n_plan": conv["n_plan"], "setting": conv["_setting"].to_dict(), "sonnet_user": conv["sonnet_user"],
               "turns": conv["turns"], "system": ses.system, "tools": ses.schemas, "messages": plain(ses.msgs), "program": self.fp,
               "regime": REGIME, "ask_list": conv.get("ask_list", False)}
        with self.lock:
            append_jsonl(self.out / "convs.jsonl", rec)
            self._count(rec)
            n = self.n_ok
        ok = sum(1 for t in conv["turns"] if t["score"]["ok"])
        prog = "，".join(f"{c} {self.got.get(c, 0)}/{m}" for c, m in self.targets.items()) if self.targets else ""
        where = f"（第 {rec['fork_at'] + 1} 轮起是分支）" if j else ""
        print(f"  {rec['id']}：{len(conv['turns'])} 轮{where}，老师合格 {ok} 轮（{'、'.join(t['cls'] for t in conv['turns'])}）"
              f"{'，Sonnet 用户' if conv['sonnet_user'] else ''}{'，没见过的食材' if conv['heldout'] else ''}"
              f" | {n}/{MAX_CONVS[self.split]} 段 | 已花 ${sum(self.ledger.spent.values()):.3f}" + (f"\n    题目：{prog}" if prog else ""), flush=True)
        if n >= MAX_CONVS[self.split] or self.targets_met():
            self.stop.set()

    def run(self):
        start = max(self.done_trees, default=-1) + 1
        print(f"评测集 {self.split}：已有 {len(self.convs)} 段；段数上限 {MAX_CONVS[self.split]}；同时跑 {self.a.workers} 段")
        if self.n_ok >= MAX_CONVS[self.split] or self.targets_met():
            print("已经够了，不用再生成")
            return
        from concurrent.futures import ThreadPoolExecutor
        tid = start
        with ThreadPoolExecutor(self.a.workers) as ex:
            futs = []
            limit = start + (self.a.trees if getattr(self.a, "trees", 0) else MAX_CONVS[self.split] * 2)
            while not self.stop.is_set() and tid < limit:
                futs = [f for f in futs if not f.done()]
                if len(futs) >= self.a.workers * 2:
                    time.sleep(0.5)
                    continue
                futs.append(ex.submit(self._safe_tree, tid))
                tid += 1
        print("\n" + self.ledger.summary())


# ---------------- 标签复查：标签就是答案，标签错了会冤枉模型。程序先查一遍、Haiku 批量看一遍，有疑问的交给 Sonnet，Sonnet 也说错 → 这道题不要
INTENT_DEF = """推荐：说手边有什么、问能做什么菜
问做法：问某道指定的菜怎么做
选择：从助手刚列出的菜里选一道
改菜：针对正在聊的那道菜要求改动（加料 / 替换 / 缺料 / 去料 / 人数 / 口味 / 厨具 / 时间）
追问：针对正在聊的那道菜问细节（时间、火候、原因、用量、保存…）或质疑上一条回答
更新状态：补充或更正自己的情况（又有了什么食材、用完了、不想用某样、过敏忌口）
纠正：指出助手上一条回答的问题，或坚持自己说过某样东西
闲聊无关：打招呼、闲聊、和做菜无关的问题
无解：说自己过敏，并问一道（每个版本都含这种过敏原的）菜怎么做"""
AUDIT_SYSTEM = f"""你在核对“用户这句话的标签”是否如实。标签会当作标准答案给助手的回答打分：标签错了，会冤枉助手。
逐项看：
1. intent：是不是这句话实际在做的事（复合句可以有两个）。类别：
{INTENT_DEF}
2. items：每样食材这句话里是不是真的提到了（同义说法、口语说法都算）；这句话明确提到的食材有没有漏掉。
3. pick：选的第几道，是不是“刚才列出的菜”里用户说的那道（只在 intent=选择 时看）。
4. dish：是不是用户问到的那道菜。
只在错误会影响打分时判不合格（比如意图标错、漏了一样食材、多了一样没提到的食材、选错了第几道）；措辞、细类写法上的小差别不算。
最后调用 verdict 提交。"""
VERDICT = {"name": "verdict", "description": "提交标签核对结果。", "input_schema": {"type": "object", "properties": {
    "ok": {"type": "boolean", "description": "标签是否如实（不会冤枉助手）"},
    "problems": {"type": "array", "items": {"type": "string"}, "description": "不合格时：每条写清哪一项错在哪"}},
    "required": ["ok"]}}


def label_ok(t):
    return "label" not in [c for c, _ in t["score"]["issues"]]


def program_flags(t):
    """程序能查的：标签里的食材这句话里有没有（标签要求“用你话里的说法”）。"""
    from ..normalize import canon
    u, out = t["utterance"], []
    for l in t["labels"]:
        for x in l.get("items") or []:
            if x and x not in u and canon(x) not in u:
                out.append(f"标签里的食材「{x}」这句话里没出现")
    return out


def audit_prompt(conv, k):
    t = conv["turns"][k]
    s = Setting(**conv["setting"])
    prev = conv["turns"][k - 1]["answer"] if k > 0 else ""
    prev = (prev or "").replace("\n", " ")
    menu = t.get("menu") or []
    task = "\n".join(describe(p, s, menu) for p in t["step"]["parts"])
    return (f"【刚才列出的菜】{' '.join(f'{i}.{n}' for i, n in enumerate(menu, 1)) or '无'}\n"
            f"【上一条助手回答（节选）】{prev[:400] or '（这是第一句）'}\n"
            f"【当时让用户做的事（供参考，以这句话实际说了什么为准）】\n{task}\n"
            f"【用户这句话】{t['utterance']}\n"
            f"【标签】{json.dumps(t['labels'], ensure_ascii=False)}" +
            (f"\n（程序已从标签里删掉：{'、'.join(t['labels_removed'])}——判断是从上一条回答里抄来的；如果用户其实提到了，也算标签不合格）"
             if t.get("labels_removed") else ""))


def audit_cid(stage, cid, k):
    return f"{stage}__{cid}__{k}"


def audit_est(model, text):
    return cost(model, {"input_tokens": (len(AUDIT_SYSTEM) + len(text)) * 1.3, "output_tokens": 250}, batch=True)


def audit(split, raw=None, wait=0):
    """两步：haiku（全部标签合格的轮次）→ sonnet（程序或 Haiku 有疑问的）。结果追加到 audit.jsonl；可以断点续跑。"""
    d = EVAL / split
    ledger = Ledger(d / "ledger.json", override=CAPS[split])
    raw = raw or anthropic_client()
    convs = read_jsonl(d / "convs.jsonl")
    by_id = {c["id"]: c for c in convs}
    out, sp = d / "audit.jsonl", d / "audit_state.json"
    state = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {"batches": []}
    save = lambda: sp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    t_end = time.time() + wait * 60

    def submit(stage, items):
        model, bucket = (HAIKU, "haiku_judge") if stage == "haiku" else (SONNET, "sonnet_judge")
        reqs, est, left = [], 0.0, []
        for c, k in items:
            p = audit_prompt(c, k)
            e = audit_est(model, p)
            if est + e > ledger.left(bucket):
                left.append((c, k))
                continue
            est += e
            reqs.append({"custom_id": audit_cid(stage, c["id"], k), "params": {
                "model": model, "max_tokens": 600, "system": must_call(model, AUDIT_SYSTEM, "verdict"), "tools": [VERDICT],
                "tool_choice": tool_choice_for(model, "verdict"), "messages": [{"role": "user", "content": p}]}})
        for c, k in left:                                              # 钱不够复查的：保守起见当作“没把握”，这道题不要
            append_jsonl(out, {"conv": c["id"], "turn": k, "stage": stage, "ok": None, "problems": ["预算不够，没复查"]})
        if left:
            print(f"  [预算] {stage} 有 {len(left)} 道没复查（这几道题不要）")
        if not reqs:
            state["batches"].append({"id": None, "stage": stage, "n": 0, "collected": True})
            return
        b = raw.messages.batches.create(requests=reqs)
        state["batches"].append({"id": b.id, "stage": stage, "n": len(reqs), "collected": False})
        print(f"  已提交标签复查 {stage} {len(reqs)} 道（预计 ${est:.3f}）")

    def collect():
        for b in state["batches"]:
            if b["collected"]:
                continue
            if raw.messages.batches.retrieve(b["id"]).processing_status != "ended":
                continue
            model, bucket = (HAIKU, "haiku_judge") if b["stage"] == "haiku" else (SONNET, "sonnet_judge")
            got = set()
            for r in raw.messages.batches.results(b["id"]):
                stage, cid, k = r.custom_id.split("__")
                k = int(k)
                got.add((cid, k))
                v = {}
                if r.result.type == "succeeded":
                    m = r.result.message
                    ledger.add(bucket, cost(model, getattr(m, "usage", None), batch=True))
                    v = tool_input(m.content, "verdict")
                ok = v.get("ok") if isinstance(v.get("ok"), bool) else None
                append_jsonl(out, {"conv": cid, "turn": k, "stage": stage, "ok": ok, "problems": v.get("problems") or ([] if v else ["没评成"])})
            b["collected"] = True
            print(f"  收回标签复查 {b['stage']} {len(got)} 道")

    def question_turns():
        return [(c, k, t) for c in convs for k, t in enumerate(c["turns"]) if label_ok(t) and k >= fork_at(c)]

    while True:                                                        # 可以分几次补做：每次只复查还没复查过的题
        collect()
        save()
        rows = read_jsonl(out)
        hk = {(r["conv"], r["turn"]): r for r in rows if r["stage"] == "haiku"}
        sn = {(r["conv"], r["turn"]) for r in rows if r["stage"] == "sonnet"}
        waiting = {b["stage"] for b in state["batches"] if not b["collected"]}
        todo_h = [(c, k) for c, k, t in question_turns() if (c["id"], k) not in hk]
        if todo_h and "haiku" not in waiting:
            submit("haiku", todo_h)
            save()
            continue
        todo_s = [] if todo_h or "haiku" in waiting else \
            [(c, k) for c, k, t in question_turns() if (c["id"], k) not in sn and (program_flags(t) or hk[(c["id"], k)]["ok"] is not True)]
        if todo_s and "sonnet" not in waiting:
            print(f"  程序或 Haiku 有疑问的 {len(todo_s)} 道，交给 Sonnet")
            submit("sonnet", todo_s)
            save()
            continue
        if not waiting and not todo_h and not todo_s:
            print("标签复查完成。")
            return True
        if time.time() >= t_end:
            print("复查批次还没处理完（一般几分钟到一两个小时）。过一会儿再运行同一条命令。")
            return False
        time.sleep(30)


def audit_bad(split):
    """标签复查后不要的题：{(对话, 轮): 原因}。Sonnet 复查过的以 Sonnet 为准；没复查过的看程序和 Haiku。"""
    p = EVAL / split / "audit.jsonl"
    if not p.exists():
        return None
    rows = read_jsonl(p)
    hk = {(r["conv"], r["turn"]): r for r in rows if r["stage"] == "haiku"}
    sn = {(r["conv"], r["turn"]): r for r in rows if r["stage"] == "sonnet"}
    bad = {}
    for key in set(hk) | set(sn):
        r = sn.get(key) or hk.get(key)
        if r["ok"] is not True:
            bad[key] = "；".join(r["problems"]) or "标签复查没通过"
    return bad


# ---------------- 导出题目清单
def train_utterances():
    """训练数据里说过的话：(第一句的集合, 所有话的集合)。"""
    first, every = set(), set()
    for d in GEN.iterdir() if GEN.exists() else []:
        f = d / "convs.jsonl"
        if f.exists():
            for c in read_jsonl(f):
                for k, t in enumerate(c["turns"]):
                    nu = norm_utt(t["utterance"])
                    every.add(nu)
                    if k == 0:
                        first.add(nu)
    first.discard("")
    every.discard("")
    return first, every


def questions(split, train=None, eval_first=None, bad=None):
    """每一轮一道题；exclude 写不要的原因（空 = 要）。
    查重看“模型实际看到的整段输入”是不是一样：
      第 1 轮（前面没有历史）：输入 = 这句话 + 状态卡，句子一样就是同一道题 → 和训练数据的第一句一样、或和评测集里前面的第一句一样，去掉；
      第 2 轮以后：历史里是 dev / test 的菜（训练数据里没有），句子一样也是不同的题 → 不去掉（只在报告里数一下）；
      同一段对话里用户把前面的话又说一遍：模拟用户的毛病，去掉后面那次。"""
    from .. import guard as G
    convs = read_jsonl(EVAL / split / "convs.jsonl")
    train_first, train_all = train_utterances() if train is None else train
    eval_first = set() if eval_first is None else eval_first
    rows = []
    for c in convs:
        said_before = set()
        for k, t in enumerate(c["turns"]):
            said = G.extract(" ".join(x["utterance"] for x in c["turns"][:k + 1]))
            nu = norm_utt(t["utterance"])
            why = ("分叉重复的开头" if k < fork_at(c) else
                   "标签不合要求" if not label_ok(t) else
                   "第一句和训练数据里的一样" if k == 0 and nu in train_first else
                   "第一句和评测集里前面的一样" if k == 0 and nu in eval_first else
                   "同一段对话里重复说" if nu in said_before else
                   "这一轮放不进上下文" if t.get("hist_tokens", 0) > TURN_FIT else
                   f"标签复查：{bad[(c['id'], k)]}" if bad and (c["id"], k) in bad else "")
            if k == 0 and not fork_at(c):
                eval_first.add(nu)
            said_before.add(nu)
            rows.append({"qid": f"{c['id']}#{k}", "conv": c["id"], "tree": c["tree"], "branch": c.get("branch", 0),   # 算置信区间时按树重抽
                         "turn": k, "cls": t["cls"], "ask_list": bool(c.get("ask_list")),   # 这棵树第 1 轮用户要了“多推荐几道”
                         "subs": [p.get("sub", "") for p in t["step"]["parts"]], "user_model": t.get("user_model"),
                         "sonnet_user": t.get("user_model") == SONNET, "heldout": c.get("heldout", False),   # 按这一轮实际谁扮用户（Sonnet 的钱花完会改用 Haiku）
                         "safety": bool(said["allergens"] or said["diets"] or t["cls"] == "无解"),   # 到这一轮为止用户说过过敏 / 忌口
                         "labels": t["labels"], "labels_removed": t.get("labels_removed", []),   # 评测打分用这份（修过的）标签
                         "q_tokens": t.get("q_tokens", 0), "turn_tokens": t.get("hist_tokens", 0), "teacher_ok": bool(t["score"]["ok"]),
                         "after_error": bool(k > 0 and c["turns"][k - 1].get("fixed_next")),
                         "seen_in_train": bool(k > 0 and nu in train_all), "exclude": why})   # 第 2 轮以后的通用说法，训练数据里也有人说过
    return rows


def quick_subset(rows, n_per=5, seed=0):
    """验证集里抽一小份（每类 5 道，共约 50 道）：训练中途随时跑，几分钟看出有没有变差。"""
    rng = random.Random(seed)
    by = defaultdict(list)
    for r in rows:
        if not r["exclude"]:
            by[r["cls"]].append(r["qid"])
    out = []
    for c in CLASSES:
        xs = sorted(by.get(c, []))
        rng.shuffle(xs)
        out += xs[:n_per]
    return out


def export(split):
    d = EVAL / split
    bad = audit_bad(split)
    if split in ("test", "pilot") and bad is None:
        print("⚠️ 还没做标签复查：先运行 --steps audit")
    eval_first = set()
    if split == "test" and (EVAL / "dev" / "convs.jsonl").exists():   # 测试集的第一句不能和验证集的一样
        eval_first = {norm_utt(c["turns"][0]["utterance"]) for c in read_jsonl(EVAL / "dev" / "convs.jsonl") if c["turns"]}
    rows = questions(split, eval_first=eval_first, bad=bad)
    with open(d / "questions.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if split == "dev":
        (d / "quick.json").write_text(json.dumps(quick_subset(rows), ensure_ascii=False), encoding="utf-8")
    write_summary(split, rows)
    return rows


def write_summary(split, rows):
    d = EVAL / split
    convs = read_jsonl(d / "convs.jsonl")
    keep = [r for r in rows if not r["exclude"]]
    n_tree, n_branch = len({c["tree"] for c in convs}), sum(1 for c in convs if c.get("branch", 0))
    L = [f"# 多轮评测集：{split}\n", f"对话 {n_tree} 棵树（另分出 {n_branch} 条分支：补缺题的类），题目 {len(rows)} 道，"
                                    f"去掉 {len(rows) - len(keep)} 道（含分叉重复的开头 {sum(r['exclude'] == '分叉重复的开头' for r in rows)} 道），**留下 {len(keep)} 道**\n"]
    tg = TARGETS[split]
    L += ["## 各类题目数\n", "| 类 | 留下 | 目标 | 老师答对 |", "|---|---|---|---|"]
    for c in CLASSES:
        xs = [r for r in keep if r["cls"] == c]
        L.append(f"| {c} | {len(xs)} | {tg.get(c, 0) or '-'} | {sum(r['teacher_ok'] for r in xs) / max(1, len(xs)):.0%} |")
    L += ["\n## 分组\n", "| 分组 | 题目数 |", "|---|---|"]
    for name, f in (("Sonnet 扮用户", lambda r: r["sonnet_user"]), ("没见过的食材", lambda r: r["heldout"]),
                    ("涉及过敏忌口", lambda r: r["safety"]), ("接在老师答错之后（纠正）", lambda r: r["after_error"])):
        L.append(f"| {name} | {sum(1 for r in keep if f(r))} |")
    bc = Counter(r["cls"] for r in keep if r["branch"])
    L.append(f"| 第 1 轮要了“多推荐几道”的树里的题 | {sum(1 for r in keep if r.get('ask_list'))} |")
    L.append(f"| 来自分支 | {sum(bc.values())}（" + "、".join(f"{c} {n}" for c, n in bc.most_common()) + "） |")
    pos = Counter(r["turn"] + 1 for r in keep)
    L.append("| 第几轮 | " + "，".join(f"第{k}轮 {pos[k]}" for k in sorted(pos)) + " |")
    qt = sorted(r["q_tokens"] for r in keep) or [0]
    tt = sorted(r["turn_tokens"] for r in keep) or [0]
    meth = json.loads((d / "meta.json").read_text(encoding="utf-8")).get("length", "粗估") if (d / "meta.json").exists() else "粗估"
    L.append(f"| 题目输入长度（{meth}） | 中位数 {qt[len(qt) // 2]}，最长 {qt[-1]} |")
    L.append(f"| 加上老师这一轮 | 中位数 {tt[len(tt) // 2]}，最长 {tt[-1]} |")
    L.append(f"| 程序删掉“抄来的食材”的题 | {sum(1 for r in rows if r['labels_removed'])} |")
    L.append(f"| 句子在训练数据里出现过的（都在第 2 轮以后、聊的菜不同，不算泄题） | {sum(1 for r in keep if r['seen_in_train'])} |")
    why = Counter(r["exclude"].split("：")[0] for r in rows if r["exclude"])
    L += ["\n## 去掉的原因\n"] + [f"- {k}：{v}" for k, v in why.most_common()]
    stops = Counter(t.get("stop", "正常结束") for c in convs for t in c["turns"][-1:])
    L += ["\n## 对话怎么结束的\n"] + [f"- {k}：{v}" for k, v in stops.most_common()]
    fps = Counter(json.dumps((c.get("program") or {}).get("files"), sort_keys=True) for c in convs)
    gits = sorted({(c.get("program") or {}).get("git", "") for c in convs})
    L.append(f"\n程序版本：{len(fps)} 种" + ("（⚠️ 中途改过程序）" if len(fps) > 1 else "") + f"；git 提交号 {'、'.join(gits)}")
    L += ["\n## 花费\n", Ledger(d / "ledger.json", override=CAPS[split]).summary()]
    (d / "summary.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L[:2 + 3 + len(CLASSES)]))
    print(f"\n详细：{d / 'summary.md'}")


# ---------------- 规划：跑之前先算账（不花钱）
AUDIT_COST_PER_Q = 0.0006                                         # 标签复查每道题（试跑实测：Haiku 全看 + Sonnet 复查有疑问的）


def count_questions(convs, train_first, eval_first=()):
    """按导出规则数各类题目（和 EvalRunner._count 一样）。"""
    got, first = Counter(), set(eval_first)
    for conv in sorted(convs, key=lambda c: c.get("branch", 0) > 0):  # 主干先数（第一句查重以主干为准）
        said = set()
        for k, t in enumerate(conv["turns"]):
            nu = norm_utt(t["utterance"])
            dup = nu in said or (k == 0 and (nu in train_first or nu in first))
            said.add(nu)
            if k == 0 and not fork_at(conv):
                first.add(nu)
            if k >= fork_at(conv) and label_ok(t) and not dup:
                got[t["cls"]] += 1
    return got


def select_slots(base):
    """一棵树的主干里，实际能分出几道选择题：每个菜单（老师列了 ≥2 道、不是完整做法）最多 SELECT_PER_MENU 道，
    扣掉主干自己在这里选的那道；菜单有几道菜就最多选几道；这一轮出错、下一轮要纠正的菜单不能分；第 MAX_TURNS 轮之后不能再聊。"""
    n = 0
    for k, t in enumerate(base["turns"]):
        if t.get("fixed_next") or k + 1 >= MAX_TURNS:
            continue
        if base.get("regime"):                                         # 新数据：用生成时记下的（和分配分支用的是同一个判断；没存局面的轮次不能分支）
            size = t.get("snap_menu", 0)
        else:                                                          # 旧数据：按交卷的菜谱估
            size = len(t["final"].get("recipes") or []) if not full_recipe(t["answer"]) else 0
        if size < 2:
            continue
        mine = int(len(base["turns"]) > k + 1 and base["turns"][k + 1]["cls"] == "选择")
        n += max(0, min(SELECT_PER_MENU, size) - mine)
    return min(n, BRANCH_MAX)


def solve(tg, have, base_yield, sel_slots, room):
    """最少要多少棵新树：主干产出 + 分支（选择题受菜单名额限制；其它类每棵树每类最多 1 条；每棵树最多 BRANCH_MAX 条）能凑够全部目标。
    返回 (棵数, 各类还要靠分支补几道)；在上限内凑不够返回 None。"""
    for n in range(0, max(0, room) + 1):
        need = {c: max(0, tg[c] - have.get(c, 0) - base_yield.get(c, 0) * n) for c in tg if c not in BEST_EFFORT}
        other = {c: v for c, v in need.items() if c != "选择"}
        if need.get("选择", 0) <= sel_slots * n and all(v <= n for v in other.values()) and sum(need.values()) <= BRANCH_MAX * n:
            return n, need
    return None


def plan_report(split):
    """用已有的数据实测：每棵树主干各类产出几道、有几次菜单、每生成一轮花多少钱；
    再按目标倒推：还要多少棵新树、多少条分支、多少钱，哪一类卡脖子，各分项上限够不够。"""
    d = EVAL / split
    convs = read_jsonl(d / "convs.jsonl") if (d / "convs.jsonl").exists() else []
    tg = {c: int(n * (1 + AUDIT_MARGIN) + 0.5) if split in AUDITED else n for c, n in TARGETS[split].items()}
    train_first, _ = train_utterances()
    eval_first = set()
    if split == "test" and (EVAL / "dev" / "convs.jsonl").exists():
        eval_first = {norm_utt(c["turns"][0]["utterance"]) for c in read_jsonl(EVAL / "dev" / "convs.jsonl") if c["turns"] and not fork_at(c)}
    have = count_questions(convs, train_first, eval_first)
    # 产出按“同一版规则”生成的树估；不够 20 棵就用全部（会写明）
    same = {c["tree"] for c in convs if c.get("regime") == REGIME and not c.get("branch")}
    ref_trees = same if len(same) >= 20 else {c["tree"] for c in convs if not c.get("branch")}
    note = f"按本版规则（{REGIME}）生成的 {len(ref_trees)} 棵树估" if len(same) >= 20 else \
        f"本版规则的树还不够 20 棵（{len(same)}），先用全部 {len(ref_trees)} 棵树估（旧规则下“打招呼 + 问”被误排除，复合会偏低）"
    if not ref_trees:                                                  # 一棵都没有：用验证集的产出估
        return print("还没有数据：先跑一小批（比如 20 棵树）再规划")
    ref = [c for c in convs if c["tree"] in ref_trees]
    base_ref = [c for c in ref if not c.get("branch")]
    n_ref = len(base_ref)
    base_yield = {c: v / n_ref for c, v in count_questions(base_ref, train_first, eval_first).items()}
    menus = sum(1 for c in base_ref for t in c["turns"] if (t.get("snap_menu", 0) >= 2 if c.get("regime") else
                                                            len(t["final"].get("recipes") or []) >= 2 and not full_recipe(t["answer"]))) / n_ref
    sel_slots = sum(select_slots(c) for c in base_ref) / n_ref         # 实际能分出的选择题（菜单那轮出错要纠正的不能分、主干自己选过的要扣掉…）
    base_turns = sum(len(c["turns"]) for c in base_ref) / n_ref
    # 每生成一轮的花费（全部数据）
    led = Ledger(d / "ledger.json", override=CAPS[split]) if (d / "ledger.json").exists() else None
    gen = [(c, t) for c in convs for k, t in enumerate(c["turns"]) if k >= fork_at(c)]
    n_son = sum(1 for _, t in gen if t.get("user_model") == SONNET)
    h_turn = led.spent["haiku_gen"] / max(1, len(gen)) if led else 0.0017
    s_turn = led.spent["sonnet_user"] / max(1, n_son) if led and n_son else 0.0053
    s_frac = SONNET_FRAC[split]
    turn_cost = h_turn + s_frac * s_turn
    # 倒推：最少要多少棵新树
    room = MAX_CONVS[split] - len({c["tree"] for c in convs})
    best = solve(tg, have, base_yield, sel_slots, room)
    # 样本小，产出有波动：把参考的树有放回地重抽 300 次，看需要的树数大概在什么范围
    rng, ns = random.Random(0), []
    yields_per_tree = [(count_questions([c], train_first, eval_first), select_slots(c)) for c in base_ref]
    for _ in range(300):
        smp = [rng.choice(yields_per_tree) for _ in yields_per_tree]
        by = Counter()
        for y, _ in smp:
            by.update(y)
        r = solve(tg, have, {c: v / len(smp) for c, v in by.items()}, sum(x for _, x in smp) / len(smp), room)
        ns.append(r[0] if r else room + 1)
    ns.sort()
    lo, mid, hi = ns[len(ns) // 10], ns[len(ns) // 2], ns[len(ns) * 9 // 10]
    L = [f"# 规划：{split}（{note}）", "",
         f"- 主干每棵树：{base_turns:.2f} 轮，菜单 {menus:.2f} 次（能分出的选择题 {sel_slots:.2f} 道）；每生成一轮 ${turn_cost:.4f}（老师 + Haiku 用户 ${h_turn:.4f}，"
         f"Sonnet 用户每句 ${s_turn:.4f} × {s_frac:.0%}）",
         f"- 现有 {len({c['tree'] for c in convs})} 棵树；树的上限 {MAX_CONVS[split]}", "",
         "| 类 | 目标 | 现有 | 主干每棵树产出 | " + ("还要靠分支补 |" if best else "|"), "|---|---|---|---|" + ("---|" if best else "")]
    for c in CLASSES:
        L.append(f"| {c} | {tg.get(c, 0)}{'（有多少算多少）' if c in BEST_EFFORT else ''} | {have.get(c, 0)} | {base_yield.get(c, 0):.2f} | " +
                 (f"{best[1].get(c, 0):.0f} |" if best else ""))
    if best is None:
        caps_sel = sel_slots * room
        L += ["", f"**在树的上限内凑不够**：剩余名额 {room} 棵树。选择题最多还能出约 {caps_sel:.0f} 道（每棵树能分出 {sel_slots:.2f} 道），"
                  "需要先讨论（调整目标或增加菜单）。"]
    else:
        n, need = best
        n_branch = sum(need.values())
        new_turns = n * base_turns + n_branch
        n_q = sum(have.values()) + sum(base_yield.get(c, 0) * n for c in tg) + n_branch
        audit = n_q * AUDIT_COST_PER_Q if split in AUDITED else 0
        bind = max(((need.get("选择", 0) / max(1e-9, sel_slots * n), "选择（菜单）"),
                    (n_branch / max(1, BRANCH_MAX * n), "分支名额")) + tuple((v / max(1, n), c) for c, v in need.items() if c != "选择"))[1] if n else "（已经够了）"
        spent = sum(led.spent.values()) if led else 0
        L += ["", f"**还要约 {n} 棵新树 + {n_branch:.0f} 条分支**（约 {new_turns:.0f} 轮），卡脖子的是：{bind}",
              f"- 产出有波动：需要的新树 八成落在 {lo}～{hi} 棵（中位数 {mid}{'；超过上限的按上限+1 记' if hi > room else ''}）；"
              f"按 {hi} 棵算，花费约多 ${max(0, hi - n) * base_turns * turn_cost:.2f}",
              f"- 花费：生成 ${new_turns * turn_cost:.2f} + 标签复查 ${audit:.2f}；已花 ${spent:.2f} → **这一份合计约 ${spent + new_turns * turn_cost + audit:.2f}**",
              f"- 上限对照：老师 + Haiku 用户 预计再花 ${new_turns * h_turn:.2f}（剩 ${led.left('haiku_gen') if led else CAPS[split]['haiku_gen']:.2f}）；"
              f"Sonnet 用户 预计再花 ${new_turns * s_frac * s_turn:.2f}（剩 ${led.left('sonnet_user') if led else CAPS[split]['sonnet_user']:.2f}）"]
        if led and (new_turns * h_turn > led.left("haiku_gen") or new_turns * s_frac * s_turn > led.left("sonnet_user")):
            L.append("- ⚠️ 有分项上限不够：先讨论再跑")
    print("\n".join(L))
    return best


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["pilot", "dev", "test"])
    ap.add_argument("--steps", default="", help="gen,audit,export 里的几步（默认：验证集 gen,export；试跑和测试集 gen,audit,export）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--wait", type=int, default=120, help="标签复查提交后最多等几分钟")
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--tokenizer", default=TOKENIZER, help="Qwen 原模型目录（算真实长度）；找不到或没装 transformers 就粗估")
    ap.add_argument("--fresh", action="store_true", help="重新来：把这一份的旧结果挪到一边（不删）")
    ap.add_argument("--trees", type=int, default=0, help="这次最多跑几棵新树（实测用，比如 20）；0 = 跑到目标或上限")
    ap.add_argument("--plan", action="store_true", help="只算账（不花钱）：按已有数据估还要多少棵树、多少钱、哪一类卡脖子")
    a = ap.parse_args(argv)
    if a.plan:
        return plan_report(a.split)
    default = "gen" if a.trees else "gen,export" if a.split == "dev" else "gen,audit,export"   # 只跑几棵实测：只生成，复查和导出等跑完全部再做
    steps = [s for s in (a.steps or default).split(",") if s]
    d = EVAL / a.split
    if a.fresh and d.exists():
        old = d.with_name(f"{a.split}_old_{time.strftime('%m%d_%H%M%S')}")
        d.rename(old)
        print(f"旧的 {a.split} 挪到了 {old}")
    if "gen" in steps:
        r = EvalRunner(a)
        r.run()
        if r.errors_in_a_row >= 30:
            raise SystemExit(2)
    if "audit" in steps and not audit(a.split, wait=a.wait):
        return
    if "export" in steps:
        export(a.split)


if __name__ == "__main__":
    main()
