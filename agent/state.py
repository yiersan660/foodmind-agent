"""对话状态卡 + 统一的食材识别器（聊天前端用；评测不用，保证分数可比）。

每轮第 1 步：用户原话 → 食材识别器 → 更新状态卡 → 算出“这一轮变了什么”（Diff）。
状态卡五栏：有的食材 / 不要的（含“没有了”）/ 要求（人数、时间、口味、厨具、难度）/ 正在聊的菜 / 最近推荐。
规则都是表，表都在 lexicon.py：多认一种说法 = 往对应的表里加一行，不用改这里的流程代码。
  食材词表      vocab()：菜谱库里常见的食材名 + 口语别名（冷饭、蛋…）
  否定 / 没有了  AVOID_BEFORE / AVOID_AFTER / GONE_BEFORE / GONE_AFTER
  算“我有”的说法 HAVE_CUE
  要求          REQS
  抱怨 / 指代全部 COMPLAINT / REFERS_ALL
  改菜 / 追问 / 换菜 MODIFY / QUESTION / NEW_DISH
识别器在用户的话、模型的回答、自检里共用同一套规则，不再各认各的。"""
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from .normalize import canon, clean_term, name_matches, ALIASES, SYNONYMS
from . import context as C
from .lexicon import (STAPLES, NONFOOD, EXTRA_WORDS, FOOD_SPOKEN, PUNCT, LEFT_OK, RIGHT_OK, COOK, DISH_SUF, AVOID_BEFORE, GONE_BEFORE, AVOID_AFTER, GONE_AFTER, LINK, HAVE_CUE, NOT_HAVE_Q, FILLER, REQS, EQUIP, COMPLAINT, COMPLAINT_RE, REFERS_ALL, MODIFY, QUESTION, QUESTION_WEAK, ON_TOPIC, NEW_DISH, REPEAT_OK, QUESTION_ONLY, LACK_ASK, DOUBT, FULL_ASK, DISH_SPAN, OPEN_ASK, REFERS_FOCUS, spoken)   # noqa: F401（别的模块从这里取）

# ---------------- 食材识别器（词表在 lexicon.py）


def vocab(kb, min_freq=15, syn=False):
    """能认出的食材词：菜谱库里出现 ≥15 次的食材名 + 口语别名，长的优先匹配。
    syn=True：再加上同物异名表里的说法（西红柿、马铃薯、红萝卜、圆白菜…，认出来按标准名记）。
    只用在认用户的话上；评测打分看回答时照旧（syn=False），分数和考试时可比。"""
    v = getattr(kb, "_cons_vocab", None)
    if v is None:
        v = sorted(({n for n, ids in kb.inv.items() if n and len(ids) >= min_freq} | set(ALIASES) | set(ALIASES.values())
                    | EXTRA_WORDS) - NONFOOD, key=len, reverse=True)
        kb._cons_vocab = v
    if not syn:
        return v
    vs = getattr(kb, "_cons_vocab_syn", None)
    if vs is None:
        vs = sorted(set(v) | (set(SYNONYMS) - NONFOOD) | {w for w, x in FOOD_SPOKEN.items() if x in v}, key=len, reverse=True)
        kb._cons_vocab_syn = vs
    return vs


@dataclass
class Mention:
    name: str            # 标准名（米饭）
    surface: str         # 原话里的说法（冷饭）
    start: int
    end: int
    pol: str = "have"    # have / avoid / gone
    topic: bool = False  # 菜名里的食材（“火腿炒鸡蛋怎么做”），不算“我有”
    nlu: str = ""        # 小模型的判断（有 / 没有 / 不要 / 问到 / 菜名；没开或没把握是空的）


def _single_ok(t, s, e):
    """单字（饭、面、蛋、肉…）只有单独出现时才算：前后是标点、连接词、量词等。“下饭、做饭、表面、蛋糕”都不算。"""
    left = s == 0 or t[s - 1] in LEFT_OK or t[s - 1].isdigit() or bool(AVOID_BEFORE.search(t[max(0, s - 6):s]))
    right = e >= len(t) or t[e] in RIGHT_OK
    return left and right


def _is_topic(t, s, e):
    """紧挨着烹饪动词 / 菜型字：是菜名的一部分（番茄炒蛋、鸡蛋羹）。“冷饭炒什么好”不算。"""
    r1, r2 = t[e:e + 1], t[e + 1:e + 2]
    if r1 and r1 in COOK and r2 not in "什啥一着了点个":
        return True
    if s > 0 and t[s - 1] in COOK:
        return True
    return bool(r1) and r1 in DISH_SUF and not (r1 == "饭" and t[s:e] in ("米", "剩", "冷"))


def find_terms(text, kb, strict=False, syn=False):
    """认出一段话里的食材，带上“有 / 不要 / 没有了”。strict=True（看模型回答时用）：单字一律不算。"""
    t = text or ""
    taken = [False] * len(t)
    out = []
    # 先长后短；一样长的，靠前的先认（“红辣椒粉”→ 红辣椒）。顺序固定：每次运行结果都一样
    cands = sorted(((m.start(), m.end(), w) for w in vocab(kb, syn=syn) if not (len(w) == 1 and strict) and w in t
                    for m in re.finditer(re.escape(w), t)), key=lambda x: (-(x[1] - x[0]), x[0], x[2]))
    for s, e, w in cands:
        if any(taken[s:e]) or (len(w) == 1 and not _single_ok(t, s, e)):
            continue
        for k in range(s, e):
            taken[k] = True
        out.append(Mention(FOOD_SPOKEN[w] if syn and w in FOOD_SPOKEN else clean_term(canon(w)), w, s, e, topic=_is_topic(t, s, e)))
    out.sort(key=lambda x: x.start)
    # “抹茶吐司咋做”“凉粉怎么做”：问做法的那道菜名里的食材是菜名的一部分，不算“我有”
    for m in re.finditer(r"([一-龥]{2,12}?)(?:要)?(?:怎么做|咋做|的做法|怎么弄|咋弄|怎么烧|怎么炒)", t):
        for x in out:
            if m.start(1) <= x.start and x.end <= m.end(1):
                x.topic = True
    clauses = [m.span() for m in re.finditer(r"[^，,。.！!？?；;\n]+", t)]
    clause_of = lambda i: next(((a, b) for a, b in clauses if a <= i < b), (0, len(t)))
    prev = None
    for x in out:
        cs, ce = clause_of(x.start)
        linked = prev is not None and prev.start >= cs
        before = t[(prev.end if linked else cs):x.start]
        if AVOID_BEFORE.search(before):
            x.pol = "avoid"
        elif GONE_BEFORE.search(before):
            x.pol = "gone"
        elif linked and prev.pol != "have" and LINK.match(before):
            x.pol = prev.pol                                 # “不要葱和香菜”：否定管到用“和”连着的下一个
        nxt = next((y for y in out if y.start > x.start), None)
        after = t[x.end:min(ce, nxt.start if nxt and nxt.start < ce else ce)]
        pol = "avoid" if AVOID_AFTER.match(after) else "gone" if GONE_AFTER.match(after) else None
        if pol and x.pol == "have":                          # “鸡蛋和番茄都没了”：往前管到用“和”连着的
            x.pol = pol
            k = out.index(x)
            while k > 0:
                a, b = out[k - 1], out[k]
                if a.start < cs or a.pol != "have" or not LINK.match(t[a.end:b.start]):
                    break
                a.pol, k = pol, k - 1
        prev = x
    return out


LACK_TOOL = re.compile(rf"(没有|没|不用|缺)\s*({EQUIP})")


def intent_of(t, foods=False):
    """正在聊某道菜时，这句话是在改它（modify）、问它（question），还是别的（""）。又改又问 → 改。
    先把口语统一（spoken），再拿掉“只是在问”的说法（放冰箱、放多少合适…），剩下的里面有改菜的说法就是改。
    只靠“要不要 / 会不会 / 是不是”这类闲聊里也常用的问法时，要和做菜有关才算追问：句子里认出了食材（foods），
    或者有做菜的说法 / 指回上文（ON_TOPIC）；“今天天气咋样，要不要带伞”是闲聊。"""
    tn = spoken(t)
    if LACK_TOOL.search(tn) or MODIFY.search(QUESTION_ONLY.sub("", tn)):          # 没有某样厨具 → 问这道菜怎么做
        return "modify"
    if not QUESTION.search(tn):
        return ""
    strong = QUESTION.search(QUESTION_WEAK.sub("", tn))                             # 去掉闲聊也常用的问法后，还剩追问的说法
    return "question" if strong or foods or ON_TOPIC.search(tn) else ""


def ingredient_turn(t, ms):
    """这句话是不是在说“我有什么”：有“有 / 剩 / 冰箱 / 能做啥”这类说法，或者整句基本只是一串食材。"""
    real = [m for m in ms if not m.topic]
    if not real:
        return False
    if HAVE_CUE.search(t):
        return True
    if NOT_HAVE_Q.search(t):
        return False
    rest = "".join(ch for i, ch in enumerate(t) if not any(m.start <= i < m.end for m in ms))
    return len(FILLER.sub("", rest)) <= 2


FULL_RECIPE = re.compile(r"👩‍🍳|^\s*[#*\s]*(做法|步骤|制作步骤|具体做法)[：:\s*]*$", re.M)


def full_recipe(msg):
    """这条回答是不是给了一道菜的完整做法：有“👩‍🍳 做法”小标题（提示词规定的格式），或单独一行的“做法 / 步骤”标题。
    只看“做法”两个字不行：列菜单时常说“想要哪道的做法告诉我”。"""
    return bool(FULL_RECIPE.search(msg or ""))


def mentions_in_answer(msg, kb, synonyms=False):
    """回答里提到了哪些食材（单字不算，避免“下饭”被当成米饭）。
    synonyms=True：先把同物异名统一（西红柿 → 番茄、马铃薯 → 土豆），回答写“半个西红柿”也算提到了番茄。"""
    found = {m.name for m in find_terms(msg, kb, strict=True)}
    return found | {m.name for m in find_terms(canon(msg or ""), kb, strict=True)} if synonyms else found


def uses(kb, rid, term):
    names = [canon(i["name"]) for i in (kb.recs.get(rid) or {}).get("ingredients", []) if i.get("name")]
    return any(name_matches(term, n) or name_matches(clean_term(term), clean_term(n)) for n in names)


def in_source(kb, rid, term):
    """原文里有没有写到这样东西：原料表（含“或者大白菜”这类备选）、原文、步骤，任何一处写了都算。"""
    return uses(kb, rid, term) or canon(term) in kb.blob.get(rid, "") or canon(term) in kb.steps_blob.get(rid, "")


# ---- 输入理解小模型（可选）：FM_NLU=模型目录 时开启；没设就完全是原来的规则
NLU_TH = 0.8                      # 模型有把握（最高的那一类概率 ≥ 0.8）才用模型的判断，否则用规则
NLU_ALLERGY_TH = 0.5              # 过敏：模型和规则任一方认为有就算有（宁可多避开），所以门槛低一些
_NLU = {"m": None, "tried": False}
# 小模型认出的过敏，要同时满足才算（模型会把“莫得鸡蛋了”“鸡蛋换成鸭蛋行吗”也认成过敏；过敏一记进画像就一直筛掉这类菜，误认的代价大）：
#   这句话有过敏 / 身体反应的说法、又不是“我不过敏”；而且这一类的词（鸡蛋、虾、小麦…）在这句话里出现了
ALLERGY_CUE = re.compile(r"过敏|敏感|不耐|疹|发痒|痒|红肿|肿|喘|拉肚子|腹泻|肚子疼|胃疼|呕吐|难受|不舒服|不能吃|吃不了|不能碰|碰不了|不能喝|喝不了|忌口|不吃|不碰")


def allergy_ok(text, cat):
    """小模型认出的这一类过敏，原话里有没有根据。"""
    from .guard import ALLERGEN_WORDS, ALIASES, NOT_ALLERGIC
    t = text or ""
    if not ALLERGY_CUE.search(t) or re.search(NOT_ALLERGIC, t):
        return False
    words = list(ALLERGEN_WORDS.get(cat, [])) + [a for a, cats in ALIASES.items() if cat in cats]
    return any(w in t for w in words)


def nlu():
    """训练好的输入理解小模型；没设 FM_NLU 或加载失败返回 None（照旧用规则）。"""
    import os
    if not _NLU["tried"]:
        _NLU["tried"] = True
        path = os.environ.get("FM_NLU")
        if path:
            try:
                from .nlu_model import NLU
                _NLU["m"] = NLU(path)
                print(f"[输入理解] 用了小模型：{path}", flush=True)
            except Exception as e:                                   # 加载不了就用规则，不影响聊天
                print(f"[输入理解] 小模型加载失败，只用规则：{type(e).__name__}: {e}", flush=True)
    return _NLU["m"]


@dataclass
class Diff:
    added: list = field(default_factory=list)        # 新增的“有”
    gone: list = field(default_factory=list)         # 说没有了 / 用完了
    avoid_added: list = field(default_factory=list)  # 新增的“不要”
    reqs: dict = field(default_factory=dict)         # 这一轮变了的要求
    topic: list = field(default_factory=list)        # 菜名里的食材（不算拥有）
    ingredient_turn: bool = False
    intent: str = ""                                 # modify（改这道菜）/ question（追问这道菜）/ ""（其它）
    asked: list = field(default_factory=list)        # 改 / 问这道菜时提到的食材：回答里必须回应
    full: bool = False                               # 要正在聊的这道菜的完整做法（和 intent 独立：intent 照旧按改 / 问 / 其它认）
    taste: str = ""                                  # 这句话说的口味（喜欢辣 / 少辣 / 不辣；只有小模型开着时填）
    allergens: list = field(default_factory=list)    # 小模型认出的过敏（和规则的合在一起用）
    complaint: bool = False
    refers_all: bool = False
    repeat_ok: bool = False
    new_topic: bool = False                          # 要新的菜（“有推荐的简单的菜吗”“土豆牛肉怎么做”）：和正在聊的那道菜无关

    def changed(self):
        return bool(self.added or self.gone or self.avoid_added or self.reqs)


def similar(a, b):
    return SequenceMatcher(None, (a or "")[:800], (b or "")[:800], autojunk=False).ratio()


def contained(prev, cur):
    """上一次回答有多少内容原样出现在这次回答里（照抄再加一行也能认出来）。"""
    a, b = (prev or "")[:1500], (cur or "")[:3000]
    if len(a) < 40:
        return 0.0
    sm = SequenceMatcher(None, a, b, autojunk=False)
    return sum(x.size for x in sm.get_matching_blocks() if x.size >= 6) / len(a)


class DialogState:
    def __init__(self):
        self.have = {}          # 标准名 → 用户的说法（米饭 → 冷饭）
        self.avoid = {}         # 标准名 → “不要” / “没有”
        self.reqs = {}          # 栏目 → 要求
        self.rec_lists = []     # 最近 3 次推荐 [[(id, 菜名), ...]]
        self.last_ids = None    # 上一轮回答涉及的菜
        self.answers = []       # 最近 6 轮 {"q", "msg", "recipes"}（查照抄用）
        self.seen = []          # 查到过的菜谱 id（查编造菜名用）
        self.read = []          # 读过原文的菜谱 id
        self.menu_last = False  # 最新一次推荐是编号菜单（“1”就指它，哪怕只有 1 道）
        self.detailed = []      # 已经给过完整做法的菜谱 id（用户再选它时不用整份重写）
        self.taste = ""         # 用户最近说的口味（喜欢辣 / 少辣 / 不辣）：工具参数里和它矛盾的“不吃辣”会被去掉
        self.new_topic = False  # 这一轮要新的菜：状态卡不再写“正在聊 X”（小模型看到会接着用 X 的食材）

    # ---- 每轮开头
    def update(self, text, kb):
        t = (text or "").strip()
        ms = find_terms(t, kb, syn=True)                 # 用户的话：同物异名也认（西红柿 → 番茄）
        ref = C.resolve(t, self.rec_lists, self.last_ids, self.menu_last)
        d = Diff(ingredient_turn=ingredient_turn(t, ms))
        has_focus = len(ref.picks) == 1 or self.focus() is not None
        complaint = (any(w in t for w in COMPLAINT) or bool(COMPLAINT_RE.search(t))) and not DOUBT.search(t)   # “你确定…感觉不对”是在质疑（追问），不算抱怨
        P = self._nlu_read(t, ms, ref)                   # 小模型（开着时）：每个食材的态度先按模型改好，下面照旧走规则
        if has_focus and not NEW_DISH.search(spoken(t)) and not complaint:     # 抱怨 / 纠正按抱怨处理
            d.intent = intent_of(t, foods=any(not m.topic for m in ms))
            if P and max(P["intent"]) >= NLU_TH:
                from .nlu_data import INTENTS
                d.intent = INTENTS[P["intent"].index(max(P["intent"]))]
            # 这道菜缺东西：说“没有 X”而 X 之前没说过有、说“没有 X 怎么办”、或者没有某样厨具 → 在问怎么改
            gone = [m for m in ms if m.pol == "gone" and not m.topic]
            if any(m.name not in self.have or LACK_ASK.search(t[m.end:]) for m in gone) and not (P and max(P["intent"]) >= NLU_TH):
                d.intent = "modify"
        if has_focus and not complaint and (FULL_ASK.search(t) or (P and P["full"] >= NLU_TH)) and not NEW_DISH.search(spoken(t)):
            d.full = self._same_focus(t, ref)
        if d.intent or d.full:
            d.ingredient_turn = False                    # 在问这道菜，不是在说“我有什么”
            d.asked = list(dict.fromkeys(m.name for m in ms if not m.topic))
        for m in ms:
            nm = m.name
            if m.topic:
                d.topic.append(nm)
                continue
            if m.nlu == "问到":                              # 小模型：只是问到它，态度没定 → 不记有 / 没有
                continue
            if m.pol == "have":
                if (not d.ingredient_turn and m.nlu != "有") or nm in STAPLES:   # 小模型说“有”（“但是有火腿”）：问菜的句子里也记下
                    continue
                if nm not in self.have:
                    d.added.append(nm)
                if m.surface != nm or nm not in self.have:
                    self.have[nm] = m.surface
                self.avoid.pop(nm, None)
            else:
                had = nm in self.have
                # 抱怨时说“菜里没 X”，而 X 是用户说过有的（或这句话里就说了“有 X”）：是在说回答没用上 X，不是 X 用完了
                if complaint and m.pol == "gone" and (had or re.search("有" + re.escape(m.surface), t)):
                    continue
                self.have.pop(nm, None)
                label = "不要" if m.pol == "avoid" else "没有"
                # 改菜时说“没有 X（怎么办）”、X 之前也没说过有：是在问这道菜缺了 X 怎么办（X 记进“问到的”），不是“X 用完了”
                lacking = m.pol == "gone" and d.intent == "modify" and not had
                if self.avoid.get(nm) != label and not lacking:
                    (d.avoid_added if m.pol == "avoid" else d.gone).append(nm)
                self.avoid[nm] = label
        for key, pat, val in REQS:
            for m in re.finditer(pat, t):
                k, v = key(m) if callable(key) else key, val(m)
                if self.reqs.get(k) != v:
                    d.reqs[k] = v
                self.reqs[k] = v
        if P:
            from .nlu_data import TASTE, ALLERGENS
            k = P["taste"].index(max(P["taste"]))
            if max(P["taste"]) >= NLU_TH and TASTE[k] != "没说":
                d.taste = self.taste = TASTE[k]
                if self.reqs.get("口味") != TASTE[k]:
                    d.reqs["口味"] = TASTE[k]
                self.reqs["口味"] = TASTE[k]
            th = min(NLU_ALLERGY_TH, getattr(nlu(), "allergy_th", NLU_ALLERGY_TH))   # 训练时在验证集上挑的门槛（宁可多避开）
            d.allergens = [a for a, p in zip(ALLERGENS, P["allergens"]) if p >= th and allergy_ok(t, a)]
        d.complaint = complaint
        d.refers_all = bool(REFERS_ALL.search(t))
        d.repeat_ok = bool(REPEAT_OK.search(t))
        f = self.focus()
        sp = spoken(t)
        d.new_topic = bool(f) and not (d.intent or d.full or complaint or ref.picks) and not REFERS_FOCUS.search(t) \
            and C._core(f[1])[:4] not in t and bool(NEW_DISH.search(sp) or OPEN_ASK.search(sp))
        self.new_topic = d.new_topic
        d.added, d.gone, d.avoid_added = (list(dict.fromkeys(x)) for x in (d.added, d.gone, d.avoid_added))
        return d, ref

    def _nlu_read(self, t, ms, ref):
        """小模型开着时：读这句话（带上正在聊的菜、之前记下的），按模型有把握的判断改每个食材的态度。返回模型的概率（没开返回 None）。"""
        m = nlu()
        if m is None:
            return None
        from .nlu_data import prefix, POL
        f = self.focus_of(ref)
        P = m.predict(t, prefix(f[1] if f else "", list(self.have), dict(self.avoid)), [(x.start, x.end) for x in ms])
        for x, p in zip(ms, P["pol"]):
            if max(p) >= NLU_TH:
                lab = POL[p.index(max(p))]
                x.nlu, x.topic = lab, lab == "菜名"
                x.pol = {"有": "have", "没有": "gone", "不要": "avoid"}.get(lab, "have")
        return P

    def _same_focus(self, t, ref):
        """“完整做法”说的是不是正在聊的那道：句子里没点名别的菜（点了名，菜名最后两个字要在这道菜的名字里：蛋炒饭 / 鸡蛋炒饭 ✓，鸡蛋饼 / 鸡蛋炒饭 ✗）。"""
        f = self.focus_of(ref)
        if f is None:
            return False
        core = re.sub(r"[^一-龥]", "", f[1])
        for m in DISH_SPAN.finditer(re.sub(r"完整|版本|做法|步骤|详细|给我|替换成|换成|的", "，", t)):
            span = m.group(0)
            if len(span) >= 2 and span[-2:] not in core:
                return False
        return True

    def focus_of(self, ref):
        """这一轮在聊的那道菜 (id, 菜名)：说了“第几道”就是它，否则是上一轮讲的那道。"""
        items = self.items()
        if len(ref.picks) == 1 and items and 1 <= ref.picks[0] <= len(items):
            return items[ref.picks[0] - 1]
        return self.focus()

    def core_have(self):
        return [n for n in self.have if n not in STAPLES]

    def items(self):
        """“第几道”指的那张列表（和 context.resolve 的取法一样）。"""
        if self.menu_last and self.rec_lists:
            return self.rec_lists[-1]
        return next((x for x in reversed(self.rec_lists) if len(x) >= 2), self.rec_lists[-1] if self.rec_lists else [])

    def focus(self):
        """正在聊的那道菜 (id, 菜名)：上一轮只讲了一道菜时。"""
        if self.last_ids and len(self.last_ids) == 1 and self.rec_lists:
            return next(((r, n) for lst in reversed(self.rec_lists) for r, n in lst if r == self.last_ids[0]), None)
        return None

    def last_covers(self, kb):
        """上一次推荐的菜里，有没有一道把用户现有的食材全用上（上一次没推荐菜也算没有）。"""
        have = self.core_have()
        if not have:
            return True
        last = self.answers[-1]["recipes"] if self.answers else []
        return any(all(uses(kb, r, h) for h in have) for r in last)

    def card(self, profile=None):
        """一行说明：给模型的附注和过程区的 📋 都用它。"""
        p = profile or {}
        parts = []
        if self.have:
            parts.append("有 " + "、".join(n if s == n else f"{n}（{s}）" for n, s in self.have.items()))
        for label in ("不要", "没有"):
            xs = [n for n, v in self.avoid.items() if v == label]
            if xs:
                parts.append(f"{label} " + "、".join(xs))
        if self.reqs:
            parts.append("要求 " + "、".join(self.reqs.values()))
        cons = list(p.get("allergens") or []) + list(p.get("diets") or [])
        if cons:
            parts.append("过敏/忌口 " + "、".join(cons))
        f = self.focus()
        if f and not self.new_topic:
            parts.append(f"正在聊「{f[1]}」")
        return "；".join(parts)

    def note(self, d, ref, expects=(), profile=None):
        """附在用户原话后面给模型看的说明（原话不改）。"""
        lines = []
        show = d.changed() or d.complaint or d.refers_all or (d.ingredient_turn and self.have) or expects
        card = self.card(profile)
        if show and card:
            lines.append("用户目前" + card)
            if d.added:
                lines.append("本轮新增 " + "、".join(d.added))
            if d.gone:
                lines.append("本轮说没有了 " + "、".join(d.gone))
            if d.avoid_added:
                lines.append("本轮说不要 " + "、".join(d.avoid_added))
            if d.reqs:
                lines.append("本轮新要求 " + "、".join(d.reqs.values()))
        f = self.focus_of(ref) if (d.intent or d.full) else None
        if f and d.full:
            gone = [n for n, v in self.avoid.items() if n in d.asked or v == "没有"]
            extra = [x for x in d.asked if x not in gone and x not in self.avoid]
            lines.append(f"用户要正在聊的「{f[1]}」的完整做法：先用 get_recipe 读原文（id {f[0]}），按原文完整写出用料和步骤，不要换成别的菜"
                         + (f"；用户没有 / 不要的 {'、'.join(gone)}：写明可以不放或用什么代替" if gone else "")
                         + (f"；用户提到的 {'、'.join(extra)}：说明怎么用进这道菜" if extra else ""))
        elif f and d.intent == "modify":
            lack = [x for x in d.asked if self.avoid.get(x) == "没有"]
            lines.append(f"用户在问正在聊的「{f[1]}」能不能这样改" + (f"（提到 {'、'.join(d.asked)}）" if d.asked else "") +
                         "：围绕这道菜回答能不能、怎么改、对味道和时间有什么影响，不要换成别的菜；替换食材可以用 substitute 查"
                         + (f"；用户手边没有 {'、'.join(lack)}：不要再建议加{'、'.join(lack)}（切成末、花、段的也不行），"
                            "改用别的东西代替或直接说可以不放" if lack else ""))
        elif f and d.intent == "question":
            lines.append(f"用户在追问正在聊的「{f[1]}」：对照它的原文回答，原文怎么写就怎么说；原文没写、是你的经验的，前面加“约”或说明是经验")
        if d.new_topic and self.focus():
            lines.append(f"用户这一轮要的是新的菜，和前面聊的「{self.focus()[1]}」无关：不要沿用那道菜的食材，按这句话的要求重新找")
        picked = self.items()[ref.picks[0] - 1] if len(ref.picks) == 1 and 1 <= ref.picks[0] <= len(self.items()) else None
        if picked and picked[0] in self.detailed and not d.repeat_ok:
            lines.append(f"用户选的「{picked[1]}」前面已经给过完整做法：不用整份重写，简短确认，再问要不要按人数 / 口味调整")
        if d.complaint:
            lines.append("用户在纠正上一次的回答：先对照上面记下的食材和要求，找出哪里没做到，再重新回答，不要重复上一次的内容")
        lines += [e.advice for e in expects if e.advice]
        txt = "（对话状态，供参考：" + "；".join(lines) + "。）" if lines else ""
        if ref.note and (ref.cue or not d.complaint):         # 抱怨时附食材，不附菜单；说了“第几道”才附菜单
            txt += ("\n" if txt else "") + ref.note
        return txt

    # ---- 每轮结尾
    def after_answer(self, text, final, msg, traj, kb):
        ids = [r for r in (final.get("recipes") or []) if r in kb.recs]
        main = [r for r in ids if r not in (final.get("_extra") or [])]   # 末尾补的那句里的菜不算进“第几道”的编号
        ordered = C.order_by_text(main, {r: kb.recs[r].get("name", r) for r in main}, msg)[:5]
        if ordered:
            self.rec_lists = (self.rec_lists + [ordered])[-3:]
            self.menu_last = not full_recipe(msg) and \
                bool(re.search(r"(?m)^\s*1[.、)）]\s*(\*\*)?" + re.escape(C._core(ordered[0][1])[:4]), msg or ""))
        self.last_ids = [r for r, _ in ordered]
        for s in traj:
            o = s.get("out") or {}
            for k in ("results", "recipes"):
                self.seen += [x.get("id") for x in o.get(k) or [] if isinstance(x, dict) and x.get("id")]
            if s.get("tool") in ("get_recipe", "_program_read") and o.get("id"):
                self.read.append(o["id"])
        self.seen = list(dict.fromkeys(self.seen + ids))[-400:]
        self.read = list(dict.fromkeys(self.read))[-50:]
        if msg:
            self.answers = (self.answers + [{"q": text, "msg": msg[:1500], "recipes": ids}])[-6:]
        if ids and full_recipe(msg):
            self.detailed = list(dict.fromkeys(self.detailed + ids[:1]))[-20:]

    # ---- 存档
    def to_dict(self):
        return {k: getattr(self, k) for k in ("have", "avoid", "reqs", "rec_lists", "last_ids", "answers", "seen", "read", "menu_last", "detailed", "taste")}

    @classmethod
    def from_dict(cls, d, rec_lists=None, last_ids=None):
        st = cls()
        for k, v in (d or {}).items():
            if hasattr(st, k) and v is not None:
                setattr(st, k, v)
        if not d and rec_lists:                               # 旧存档：只有推荐列表
            st.rec_lists, st.last_ids = rec_lists, last_ids
        st.rec_lists = [[tuple(x) for x in lst] for lst in st.rec_lists or []]
        return st
