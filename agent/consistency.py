"""每轮第 3 步：交卷时的回答检查（聊天前端用；评测里不退回，保证分数可比）。
四条通用规则 + 第 2 步定下的“必须动作”：
  覆盖     用户现在有的食材，推荐的菜要用上；用不上要在回答里说明                       → 退回
  不违反   不要的 / 没有了的食材、没有的厨具，推荐的菜里不能有（说明了可以不放的除外）   → 退回
  有出处   回答里点名的菜（「」、加粗、编号列表）必须是这次对话查到过的                → 退回
           说“没有同时用到 X、Y 的菜”，推荐的菜却全用上了                           → 退回
           说“没有 / 找不到「X」”，而 X 这次对话查到过                               → 退回
  回应     改 / 问正在聊的菜时提到的食材（能放土豆吗、没有豆瓣酱咋办），回答里必须回应   → 补一句
  有变化   用户说了新内容，回答却和之前某一轮几乎一样，或者大段照抄后只加了一点
           （新内容——新食材、新要求、问到的东西——在回答里没有体现才算）                   → 退回
  对原文   讲做法时写的时间、温度（没写“约”的）必须在菜谱原文里出现（5 秒 ≠ 5 分钟）   → 退回
  必须动作 该按全部食材重新搜 / 该读菜谱原文，却没做                                  → 退回
  用量离谱（3 个鸡蛋约 40g）、系统用语（库里、已检查为安全…）                       → 只记录
（“退回”还是“只记录”不写在这里，查 issues.py 的问题目录；用到的词表在 lexicon.py。）
不传 ctx（状态卡）时退回到旧用法：只看用户这一句话（测试和旧代码用）。
每个问题带一个类型代码（Issue.code），失败日志按类型统计，第二阶段按类型造训练数据。"""
import re
from .normalize import canon, clean_term
from .issues import blocks
from .lexicon import (NO_SOL, UNIT_G, NAME_QUOTED, NAME_LISTED, SKIP_NAME, DENY, SYS_WORDS, DISHY, NOT_DISH, ENGLISH, EN_OK)   # noqa: F401
from .state import find_terms, mentions_in_answer, uses, in_source, similar, contained, vocab   # noqa: F401（vocab 给旧代码用）

# 说“原文 / 这道菜本来没有 X”（X 紧跟在后面：“原文里本来就没有牛奶”“原文本来就没有这两样食材”）
SRC_DENY = re.compile(r"(原文|原菜谱|菜谱|这道菜|这个菜|原版|本来|原本)[^。！？\n，,；;]{0,6}?(没有|没用到|没用|没放|不含|没加|不需要|不需|无需|用不到|不用|不放|不加)(用到|用|放|加)?")   # “本来就不需要姜”也算
SOFT_DENY = {"不需要", "不需", "无需", "用不到", "不用", "不放", "不加"}
PRONOUN = re.compile(r"这两样|这几样|这些|它们|这两种|这几种")
SRC_FILL = re.compile(r"和|、|及|与|或者?|跟|还有|以及|食材|东西|原料|材料|这两样|这几样|这些|它们|这两种|这几种|等|的|了|呢|啊|哦|\s")


def strip_names(msg, kb, ids):
    """去掉回答里的菜名（「番茄鸡蛋面」里的“番茄”不算回应了“番茄用多少”）。引号里引的原文（「用白胡椒粉腌制」）留着。"""
    names = [(kb.recs.get(r) or {}).get("name") or "" for r in ids]
    t = NAME_QUOTED.sub(lambda m: "「」" if any(_same_dish(m.group(1), n) for n in names) else m.group(0), msg or "")
    for name in names:
        for x in {name, re.sub(r"[^一-龥]", "", name)}:
            if len(x) >= 2:
                t = t.replace(x, "")
    return t


def in_dish_name(text, x, dish):
    """用户这句话里的 x 是不是在说菜名（“那个红豆山药粥能放几天”的红豆、“紫薯馒头”的馒头、就叫“蓝莓酱”的蓝莓酱；
    “番茄用多少”里的番茄不是）：x 连同前后几个字（至少 3 个字、比 x 长）和菜名对得上，或者 x 就是菜名 / 菜名最后的类别词。"""
    core = re.sub(r"[^一-龥]", "", dish or "")
    if not core or x == core or (len(x) >= 2 and core.endswith(x)):     # 就是菜名 / 菜名的类别词（“这个蛋糕”“那个饺子”）
        return bool(core)
    t = text or ""
    for m in re.finditer(re.escape(x), t):
        for a in range(max(0, m.start() - 6), m.start() + 1):
            for b in range(m.end(), min(len(t), m.end() + 6) + 1):
                w = t[a:b]
                if len(w) >= max(3, len(x) + 1) and re.fullmatch(r"[一-龥]+", w) and _same_dish(w, core):
                    return True
    return False


def names_dish(text, name):
    """用户这句话点名了这道菜（“三色彩椒炒鸡丁要炒多久”）：菜名（去掉括号里的说明）出现在原话里。"""
    core = _core(name)
    return len(core) >= 3 and core in re.sub(r"[^一-龥]", "", text or "")


def denied_in_source(msg, kb, rid, asked=()):
    """回答说“原文没有 X”，X 却是原文里有的：返回 [(X, 原文里那一行)]。"""
    out = []
    for m in SRC_DENY.finditer(msg or ""):
        if m.group(2) in SOFT_DENY and re.search(r"(可以|可|也|能)\s*$", msg[max(0, m.start(2) - 3):m.start(2)]):
            continue                                                  # “可以不放八角”是在说能不能省，不是说原文没有
        obj = re.split(r"[，,。！？!?\n；;：:（(）)」]", msg[m.end():m.end() + 16])[0].lstrip()
        terms = find_terms(obj, kb, strict=True, syn=True)
        if not terms:                                                 # 单字的“姜、蒜、葱”：整个宾语就是这一个字才算
            one = [x for x in find_terms(obj, kb, syn=True) if len(x.surface) == 1]
            if one and not SRC_FILL.sub("", obj.replace(one[0].surface, "", 1)):
                terms = one[:1]
        if terms and terms[0].start > 0 and not PRONOUN.match(obj):       # 后面紧跟着的不是食材（“原菜谱没有）和奶粉”）
            continue
        rest = obj
        for x in sorted(terms, key=lambda y: -y.start):
            rest = rest[:x.start] + rest[x.end:]
        if len(SRC_FILL.sub("", rest)) > 1:                          # 后面跟的不只是食材（“原文没有说番茄切多大”）：不是在说没有这样东西
            continue
        names = [x.name for x in terms]
        if not names and PRONOUN.search(obj):                         # “这两样”：指这句话前面说到的食材
            sent = NAME_QUOTED.sub("「」", re.split(r"[。！？!?\n]", msg[:m.start()])[-1])   # 「鸡蛋炒饭」里的鸡蛋不算
            names = [x.name for x in find_terms(sent, kb, strict=True, syn=True)] or list(asked)
        for t in dict.fromkeys(names):
            if in_source(kb, rid, t):
                line = next((i.get("raw") or i.get("name") for i in kb.recs[rid].get("ingredients") or []
                             if uses(kb, rid, t) and t in canon((i.get("raw") or "") + (i.get("name") or ""))), "")
                out.append((t, line))
    return out

_CN = {"半": 0.5, "一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
NUM_UNIT = re.compile(r"(约|大约|大概)?\s*([0-9]+(?:\.[0-9]+)?|[半一两二三四五六七八九十]{1,3})\s*(?:[-~～到至]\s*([0-9]+(?:\.[0-9]+)?|[一两二三四五六七八九十]{1,3})\s*)?"
                      r"(秒钟|秒|s(?![a-z])|分钟|min|小时|个小时|h(?![a-z])|度|℃|°C|°)(左右)?")
UNIT_CLASS = {"秒钟": "s", "秒": "s", "s": "s", "分钟": "m", "min": "m", "小时": "h", "个小时": "h", "h": "h", "度": "t", "℃": "t", "°C": "t", "°": "t"}
TO_SEC = {"s": 1, "m": 60, "h": 3600}


class Issue(str):
    """问题说明（字符串）+ 类型代码。"""
    code = "other"


def _I(code, text):
    x = Issue(text)
    x.code = code
    return x


def _num(x):
    if x is None:
        return None
    if re.fullmatch(r"[0-9.]+", x):
        return float(x)
    if x == "十":
        return 10.0
    if "十" in x:                                                     # 十五 / 二十 / 二十五
        a, _, b = x.partition("十")
        return float(_CN.get(a, 1) * 10 + _CN.get(b, 0))
    return float(sum(_CN.get(c, 0) for c in x)) if len(x) == 1 else None


def times(text):
    """带单位的时间、温度：[(类别, 下限, 上限, 原文片段, 是否写了“约”)]。"""
    out = []
    for m in NUM_UNIT.finditer(text or ""):
        lo, hi, cls = _num(m.group(2)), _num(m.group(3)), UNIT_CLASS[m.group(4)]
        if lo is None:
            continue
        out.append((cls, lo, hi if hi is not None else lo, m.group(0).strip(), bool(m.group(1) or m.group(5))))
    return out


def _same_time(a, b):
    """a 在 b 的范围里（换算成同一单位）。"""
    if a[0] == "t" or b[0] == "t":
        return a[0] == b[0] and b[1] - 1e-6 <= a[1] <= b[2] + 1e-6
    fa, fb = TO_SEC[a[0]], TO_SEC[b[0]]
    return b[1] * fb - 1e-6 <= a[1] * fa <= b[2] * fb + 1e-6 or b[1] * fb - 1e-6 <= a[2] * fa <= b[2] * fb + 1e-6


def source_mismatch(msg, src, user_text=""):
    """讲做法的回答里，没写“约”的时间 / 温度，原文里找不到 → 返回这些片段。💡 提示、⚠️ 易错点、⏱ 开头那行不查（本来就允许补经验）。
    原文根本没写时间的不查（只能靠经验补）；用户自己说的时间（“45 分钟内”）不查。"""
    src_t = times(src)
    if not src_t:
        return [], []
    src_t += times(user_text)
    bad = []
    for line in (msg or "").splitlines():
        if line.lstrip().startswith(("💡", "⚠️", "⏱", "🍽", ">")):
            continue
        for t in times(line):
            if not t[4] and not any(_same_time(t, s) for s in src_t):
                bad.append(t[3])
    return list(dict.fromkeys(bad)), sorted({s[3] for s in src_t})


def mentioned(text, kb):
    """用户这句话里提到的食材：(有 / 要用的, 不要 / 没有的)。菜名里的食材也算“要用的”（旧用法）。"""
    t = (text or "").split("\n\n（对话")[0]                          # 附加的上下文说明不算用户说的
    have, avoid = [], []
    for m in find_terms(t, kb):
        (have if m.pol == "have" else avoid).append(m.name)
    return list(dict.fromkeys(have)), list(dict.fromkeys(avoid))


def _core(n):
    return re.sub(r"[（(【\[].*?[）)】\]]|\s|[～~！!。]", "", canon(n or ""))


def _same_dish(a, b):
    """菜名对得上：一个包含另一个，或者短的那个按顺序出现在长的里（“火腿煎蛋”～“漂亮的火腿花边煎蛋”）。"""
    a, b = _core(a), _core(b)
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    s, l = (a, b) if len(a) <= len(b) else (b, a)
    if len(s) < 3:
        return False
    it = iter(l)
    return all(ch in it for ch in s)


def dish_names(msg, listed=True):
    """回答里点名的菜：「」里的；推荐列表里编号 / 加粗的，只认“像菜名”的（有炒、烧、汤、饼这类字，没有“可以 / 不放 / 判断”这类话），
    讲做法、回答追问时的加粗小标题（“**洋葱可以不放**：”“**以原文为准**：”）不算。"""
    names = NAME_QUOTED.findall(msg)
    if listed and not re.search(r"做法|👩‍🍳|步骤", msg):
        names += [n for n in NAME_LISTED.findall(msg) if DISHY.search(n) and not NOT_DISH.search(n)]
    return [n.strip() for n in dict.fromkeys(names) if n.strip() and n.strip() not in SKIP_NAME]


def coverage_need(st, d, ref):
    """这一轮要求“用上”的食材。"""
    if ref is not None and ref.picks and d.added:
        return [x for x in d.added if x in st.core_have()]
    if d.intent or d.full:                                               # 在改 / 问当前这道菜（或要它的完整做法）：看“回应”，不要求推荐的菜用上
        return []
    if d.added or d.refers_all or d.complaint or d.ingredient_turn:
        return st.core_have()
    return []


NUM_CN = {"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10, "半": 0.5}
QTY = r"(\d+(?:\.\d+)?|[一两二三四五六七八九十半])\s*(个|克|g|毫升|ml|勺|小勺|大勺|汤匙|茶匙|根|片|颗|瓣|把|碗|杯|只|块|斤|两)"
SRC_QTY = re.compile(r"原文[^。！？\n，,；;]{0,8}?" + QTY + r"\s*([一-龥]{1,6})")


def _qnum(x):
    try:
        return float(x)
    except ValueError:
        return NUM_CN.get(x)


def recipe_names(kb, rid):
    """这道菜原文用料里认得出的食材（同物异名按标准名）。"""
    r = kb.recs.get(rid) or {}
    out = {i.get("name") for i in r.get("ingredients") or [] if i.get("name")}
    for x in list(r.get("raw_ingredients") or []) + [i.get("raw") or "" for i in r.get("ingredients") or []]:
        out |= {m.name for m in find_terms(str(x), kb, syn=True)}
    return out


def qty_mismatch(msg, kb, rid):
    """回答说“原文写了 1 个西红柿”，原文那一行写的却是“半个西红柿”：返回 [(说的, 原文那一行)]。只比数字和单位都写出来的。"""
    out = []
    r = kb.recs.get(rid) or {}
    raws = [str(x) for x in r.get("raw_ingredients") or []] + [str(i.get("raw") or "") for i in r.get("ingredients") or []]
    for m in SRC_QTY.finditer(msg or ""):
        names = [x.name for x in find_terms(m.group(3), kb, strict=True, syn=True) if x.start == 0]
        if not names:
            continue
        lines = [x for x in raws if any(t.name == names[0] for t in find_terms(x, kb, syn=True))]
        if not lines:
            continue
        said = _qnum(m.group(1))
        nums = [_qnum(q.group(1)) for line in lines for q in re.finditer(QTY, line)]
        if nums and said is not None and said not in nums:
            out.append((m.group(0).replace("原文", "", 1).strip(), lines[0]))
    return out


# “加 / 放 / 撒 …X”：X 是用户没有 / 不要的东西（切法不同也算：蒜 → 蒜末、蒜蓉；葱 → 葱花、葱白）
ADD_VERB = re.compile(r"(加入|放入|拌入|下入|撒上|淋上|加上|放上|加(?![热工速快大盖压重倍长深强减])|放(?![凉置心着久一冰进到松])|撒|补|淋)")   # “加热、放凉”不算
ADD_NEG = re.compile(r"不|别|没|免|无")
ADD_ORIG = re.compile(r"原本|原来|原文|本来|原方|配方|代替|替代|换掉|看到|写着|写的")
ADD_STOP = re.compile(r"代替|替代|换成|取代|顶替|省略|去掉|跳过|不用|不放|不加|省掉")
CUT_FORM = set("末蓉泥瓣片丝段花白叶头粒丁块碎")


NONE_QUAL = re.compile(r"分钟|小时|快手|下饭|重口|清淡|口味|甜口|咸口|烤箱|微波炉|空气炸锅|烘焙|点心|主食|汤|不想用|不用")   # 搜索管不了的条件


def card_free(msg):
    """去掉回答里的菜谱卡部分（用料、做法这两节，到下一个加粗小标题为止）。"""
    out, card, gap = [], False, False
    for ln in (msg or "").splitlines():
        s = ln.strip()
        if s.startswith("**") and s.endswith("**") and len(s) <= 30:
            card = bool(re.search(r"用料|做法|步骤", s))
            if card:
                continue
        elif card and s and gap and not re.match(r"([-•*]|\d+[.、]|主料|配料|调味|辅料)", s):
            card = False                                                # 空行后接着的不是清单：菜谱卡结束了
        gap = not s
        if not card:
            out.append(ln)
    return "\n".join(out)


def adds_missing(msg, kb, lack):
    """回答让用户加他没有 / 不要的东西：返回 (那样东西, 那半句)；没有返回 None。"""
    for m in ADD_VERB.finditer(msg or ""):
        before = msg[max(0, m.start() - 8):m.start()]
        if ADD_NEG.search(before[-4:]) or ADD_ORIG.search(before):      # “不需要再加”“没有单独加”；“原本要放”“原文‘多加点糖’”
            continue
        clause = re.split(r"[，,。；;！!？?\n：:*（(]", msg[m.end():m.end() + 12])[0]
        stop = ADD_STOP.search(clause)
        clause = clause[:stop.start()] if stop else clause
        for x in find_terms(clause, kb, syn=True):
            if x.start > 6:                                            # 加的东西紧跟在“加 / 放”后面（隔着用量）；远处的不算（“加金针菇也没有花生风险”）
                break
            for t in lack:
                if x.name == t or (x.name.startswith(t) and len(x.name) == len(t) + 1 and x.name[-1] in CUT_FORM):
                    return t, (m.group(0) + clause).strip()
    return None


SPICY_CLAIM = re.compile(r"(微辣|香辣|麻辣|偏辣|辣味|鲜辣|酸辣|甜辣|辣乎乎|辣辣|带点辣|有点辣)")
SPICY_SRC = ("辣", "椒", "姜汁", "孜然", "泡菜", "韩式", "豆瓣酱", "火锅底料", "咖喱", "芥末")         # 宁松勿严：青椒、甜椒也算


WANT_SPICY = re.compile(r"(?<![不别没])(想|要|爱|喜欢|加|能|来点|整点)[^，,。！!？?不]{0,3}辣")   # 想吃辣（“不喜欢吃辣”“不吃辣”不算）


def fix_taste(msg, kb, recs, user_text="", d=None):
    """推荐菜时介绍里说“微辣 / 香辣”，可交的菜都不辣：程序直接把这几个字去掉（不退回、不花时间）。返回 (改好的回答, 去掉了什么)。"""
    recs = [r for r in recs or [] if r in kb.recs]
    if not msg or not recs or (d is not None and (d.intent or d.full)) or WANT_SPICY.search(user_text or "") or any(spicy(kb, r) for r in recs):
        return msg, []
    head, sep, rest = msg.partition("\n\n")
    cut = []

    def drop(m):
        if re.search(r"(不|没|没有|无|不带|不会)\s*$", m.string[max(0, m.start() - 3):m.start()]):
            return m.group(0)
        cut.append(m.group(0))
        return ""
    parts = re.split(r"(「[^」]*」)", head)                            # 菜名（「酸辣土豆丝」）里的不动
    new = "".join(p if p.startswith("「") else SPICY_CLAIM.sub(drop, p) for p in parts)
    if not cut:
        return msg, []
    new = re.sub(r"[、，,]\s*(?=[，,。！!；;])|(?<=[，,、])\s*[、，,]|(?<=」)\s*[、]", "", new)
    new = re.sub(r"(?<=」)[，,](?=[。！!])", "", new)
    return new + sep + rest, cut


def spicy(kb, rid):
    t = kb.recs[rid].get("name", "") + kb.blob.get(rid, "") + kb.steps_blob.get(rid, "")
    return any(w in t for w in SPICY_SRC)


def check(kb, final, user_text, seen_ids=(), have_override=None, ctx=None, scoring=False):
    """返回 (要退回的问题, 只记录的问题)。
    ctx（聊天前端）：{"state", "diff", "ref", "expects", "traj", "focus"}，按状态卡检查；不传就只看用户这一句话。
    scoring=True（评测打分 / 造数据筛选，gen/rules.py）：用考试时冻结的规则，保证前后的分数可比——
      不查部署后新加的 2 条（说原文没有 X、换了菜），“回应”也照旧不去掉菜名。"""
    msg = final.get("message") or ""
    recs = [r for r in (final.get("recipes") or []) if r in kb.recs]
    found = []                                                         # 退回还是只记录：查 issues.py 的目录
    st, d = (ctx or {}).get("state"), (ctx or {}).get("diff")
    if st is not None:
        need, avoid = coverage_need(st, d, ctx.get("ref")), dict(st.avoid)
        known_ids = list(recs) + list(seen_ids) + list(st.seen)
    else:
        have, av = mentioned(user_text, kb)
        need, avoid, known_ids = (have_override if have_override is not None else have), {a: "不要" for a in av}, list(recs) + list(seen_ids)
    req = [clean_term(canon(x)) for x in (final.get("requested_ingredients") or [])] or need

    # 有出处 ①：说“没有同时用到 X、Y”，推荐的菜却全用上了
    m = NO_SOL.search(msg)
    if recs and m and not final.get("no_solution"):
        sent = re.split(r"[。！？\n]", msg[:m.end()])[-1] + msg[m.end():m.end() + 12]
        terms = [x for x in sum(mentioned(sent, kb), []) if x] or req
        full = [kb.recs[r]["name"] for r in recs if terms and all(uses(kb, r, t) for t in terms)]
        if full:
            found.append(_I("claims_none", f"回答里说“没有”，但你推荐的「{full[0]}」已经同时用到了 {'、'.join(terms)}，不要说没有"))
    # 有出处 ②：点名的菜必须查到过
    known = [kb.recs[r]["name"] for r in dict.fromkeys(known_ids) if r in kb.recs]
    for nm in dish_names(msg):
        if _core(nm) and _core(nm) in re.sub(r"\s", "", user_text or ""):   # 用户自己问到的菜（“暂时没有「鱼翅羹」的菜谱”）
            continue
        if known and not any(_same_dish(nm, k) for k in known) and clean_term(canon(nm)) not in mentions_in_answer(nm, kb):
            found.append(_I("ungrounded", f"回答里提到的「{nm}」不在查到的菜谱里：只推荐查到过的菜，或者先查一下"))
            break
    # 有出处 ③：说“没有「X」”，X 却是这次对话查到过的菜
    for m in NAME_QUOTED.finditer(msg):
        clause = re.split(r"[。！？\n；;，,]", msg[:m.start()])[-1] + msg[m.end():m.end() + 8].split("。")[0]
        if DENY.search(clause) and not re.search(r"推荐|可以|试试|相近|换成|代替", clause) and \
                any(_same_dish(m.group(1), k) for k in known):
            found.append(_I("denies_known", f"回答里说没有「{m.group(1)}」，但它就是这次对话查到过的菜：不要说没有"))
            break
    # 覆盖：要用上的食材
    if need and (recs or st is not None):                                  # 旧用法（没有状态卡）：没交菜谱就不查
        miss = [t for t in need if not any(uses(kb, r, t) for r in recs)]
        said = mentions_in_answer(msg, kb)                                # 回答里说了（怎么用 / 为什么不用）也算；单字不算（“下饭”≠米饭）
        surf = {t: (st.have.get(t) if st is not None else None) for t in miss}
        miss = [t for t in miss if t not in said and not (surf[t] and len(surf[t]) >= 2 and surf[t] in msg)]
        if miss:
            found.append(_I("coverage", f"用户有 {'、'.join(miss)}，推荐的菜都没用上，回答里也没提：尽量推荐能用上的菜，或者说明为什么用不上"))
    focus = (ctx or {}).get("focus")
    # 回应：改 / 问这道菜时提到的食材（菜名不算：「番茄鸡蛋面」里的“番茄”不算回应了“番茄用多少”）
    if d is not None and d.intent and d.asked:
        m2 = msg if scoring else strip_names(msg, kb, list(recs) + ([focus[0]] if focus else []))
        said = mentions_in_answer(m2, kb, synonyms=not scoring)
        asked = d.asked if scoring or not focus else [t for t in d.asked if not in_dish_name(user_text, t, focus[1])]
        if scoring:
            miss = [t for t in asked if t not in said and t not in m2 and (st.have.get(t) or t) not in m2]
        else:                                                         # 按认出的食材算：“高筋面粉”算回应了“面粉”，可原菜谱把“番茄”“番茄酱”分开列，“番茄酱”就不算“番茄”
            said |= {m.name for m in find_terms(m2, kb, syn=True)}
            two = recipe_names(kb, focus[0]) if focus else set()
            hit = lambda t: t in said or any(t in x and not (t in two and x in two) for x in said) or (len(t) == 1 and t in m2)
            miss = [t for t in asked if not hit(t) and not hit(st.have.get(t) or t)]
        if miss:
            found.append(_I("unanswered", f"用户问到了 {'、'.join(miss)}，回答里没有回应：直接回答能不能这样改、怎么改"))
    # 说错原文：在聊的这道菜原文里有 X，回答却说原文没有（“原文里本来就没有牛奶 / 这两样”）
    if not scoring and d is not None and focus and (d.intent or d.full):
        bad = denied_in_source(msg, kb, focus[0], d.asked)
        if bad:
            t, line = bad[0]
            found.append(_I("denies_ingredient", f"回答说「{focus[1]}」原文没有{t}，但原文里有（{line or t}）：照原文说，不要说没有"))
    # 说错原文的用量：“原文写了 1 个西红柿”，原文是“半个西红柿”
    if not scoring and d is not None and focus and (d.intent or d.full):
        bad = qty_mismatch(msg, kb, focus[0])
        if bad:
            found.append(_I("src_qty", f"回答说原文{bad[0][0]}，原文写的是“{bad[0][1]}”：照原文说"))
    # 让用户加他没有 / 不要的东西：说了“没有大蒜”，回答却让“最后再加少量蒜末”
    if not scoring and st is not None:
        # 只管“没有”（东西不在手边）：“不放葱行不行”“对花生过敏”这类，回答说“想要葱香可以撒点葱花”是给选择，不算错（过敏另有检查）
        lack = {m.name for m in find_terms(user_text, kb, syn=True) if m.pol == "gone" and not m.topic} | {t for t, v in st.avoid.items() if v == "没有"}
        ut = user_text or ""
        lack = {t for t in lack if not re.search(rf"{re.escape(t)}.{{0,3}}(代替|替代|替换|顶替)|(用|换成|拿){re.escape(t)}", ut)}   # “没有酸菜，娃娃菜能代替吗”
        talk = card_free(msg)                                          # 菜谱卡的用料、做法是原文，不算在劝用户加
        bad = adds_missing(talk, kb, lack) if lack else None
        if bad:
            found.append(_I("adds_missing", f"用户说了没有 / 不要{bad[0]}，回答却让他「{bad[1]}」：别让用户加他没有的东西，换成能用的或直接说可以不放"))
    # 查到了却说没有：这一轮的搜索找到了符合条件的菜（避开过敏忌口后还有），回答却说“暂时没有……的菜谱”
    # 只管“食材 + 过敏忌口”这类搜索管得了的条件；说的是没有某道菜（「印度咖喱角」）、还有时间口味等别的条件、或多排除了别的东西，都不管
    if not scoring and st is not None and not recs:
        m = NO_SOL.search(msg)
        tj = ctx.get("traj") or []
        sent = re.split(r"[。！？\n]", msg[:m.end()])[-1] + msg[m.end():m.end() + 12] if m else ""
        args = [s_.get("args") or {} for s_ in tj if s_.get("tool") == "search_recipes"]
        banned = {x for a in args for x in (a.get("allergens") or []) + (a.get("diets") or [])} | set(st.avoid)
        have_s, avoid_s = mentioned(sent, kb)
        if m and args and "「" not in sent and not any(s_.get("tool") == "search_by_name" for s_ in tj) \
                and not NONE_QUAL.search(sent) and set(avoid_s) <= banned:
            want = list(dict.fromkeys(have_s + (list(need) if re.search(r"同时|一起|[几两三四五六七八九十\d]\s*样|这些|它们|全部|全都|都用", sent) else [])))
            ok = [x for s_ in tj if s_.get("tool") == "search_recipes" for x in (s_.get("out") or {}).get("recipes") or []
                  if x.get("id") in kb.recs and x.get("verdict") in (None, "safe") and all(uses(kb, x["id"], t) for t in want)]
            if want and ok:
                found.append(_I("found_but_none", f"这一轮的搜索找到了用上 {'、'.join(want)}、也避开了过敏忌口的菜（比如「{ok[0]['name']}」），回答却说没有：从查到的菜里挑合适的推荐"))
    # 介绍说“微辣 / 香辣”，菜谱里却没有一样辣的东西（“红烧排骨，酸甜微辣”）
    if not scoring and recs and d is not None and not (d.intent or d.full) and not WANT_SPICY.search(user_text or ""):   # 改菜、想吃辣时不查
        intro = strip_names(msg.split("\n\n")[0], kb, recs)
        intro = NAME_QUOTED.sub("", intro)
        m = next((x for x in SPICY_CLAIM.finditer(intro) if not re.search(r"(不|没|没有|无|不带|不会)\s*$", intro[max(0, x.start() - 3):x.start()])), None)
        if m and not any(spicy(kb, r) for r in recs):
            found.append(_I("taste_claim", f"回答说这道菜「{m.group(0)}」，可菜谱里没有辣椒、花椒这类辣的东西：照原菜谱说口味"))
    # 换了菜：在改 / 问正在聊的菜（或要它的完整做法），交的菜里却没有它
    # （要完整做法：交的菜里必须有它；改 / 问：和造数据的规则一样，看第一道，先说明了这道改不了再推荐别的可以）
    if not scoring and d is not None and focus and (d.intent or d.full) and recs and \
            (focus[0] not in recs if d.full else recs[0] != focus[0]):
        cant = re.search(r"没法|不能|改不了|不适合|做不成|改不成|不太适合|不建议|做不完|来不及|离不开|赶不上|不够|更快|换成", msg)
        asked_it = names_dish(user_text, kb.recs[recs[0]]["name"]) and not names_dish(user_text, focus[1])   # 用户自己点名问的就是那道
        if not asked_it and (d.full or (not cant and not _same_dish(kb.recs[recs[0]]["name"], focus[1]))):
            found.append(_I("switched", f"用户在问「{focus[1]}」，回答却换成了「{kb.recs[recs[0]]['name']}」：围绕「{focus[1]}」回答（id {focus[0]}）"))
    # 不违反：不要的 / 没有了的（改菜时问到的那几样由“回应”把关）
    for t, label in avoid.items():
        if d is not None and d.intent and t in d.asked:
            continue
        # 追问 / 改正在聊的菜、交的还是这道菜：之前几轮说过的“没有 X”那一轮已经回应过，不用每轮都重提（要完整做法时照查）
        if not scoring and d is not None and d.intent and not d.full and focus and set(recs) <= {focus[0]} \
                and t not in d.gone + d.avoid_added:
            continue
        bad = [kb.recs[r]["name"] for r in recs if uses(kb, r, t)]
        ok = re.search(rf"{re.escape(t)}.{{0,8}}(不放|不加|省略|可省|去掉|不用|换成|代替)|(不放|不加|不用|去掉|省略|没有)[^。\n]{{0,4}}{re.escape(t)}", msg)
        if bad and not ok:
            found.append(_I("avoid", f"用户说{label} {t}，但「{bad[0]}」里要用 {t}：换一道，或者在回答里说明可以不放 / 用什么代替"))
            break
    if st is not None:
        # 不违反：没有的厨具
        for k, v in st.reqs.items():
            if k.startswith("厨具:") and v.startswith("没有"):
                tool = v[2:]
                bad = [kb.recs[r]["name"] for r in recs if tool in " ".join(e.get("name", "") for e in kb.recs[r].get("equipment") or [])
                       or tool in kb.steps_blob.get(r, "")]
                if bad and not re.search(rf"(没有|不用){tool}[^。\n]{{0,12}}(可以|也能|改用|换成)|(改用|换成|代替){tool}", msg):
                    found.append(_I("equipment", f"用户没有{tool}，但「{bad[0]}」要用{tool}：换一道，或者说明不用{tool}怎么做"))
                    break
        # 有变化：照抄之前的回答
        if not d.repeat_ok and len(msg) >= 40:
            q = re.sub(r"\W", "", user_text or "")
            news = list(d.asked) + d.added + d.gone + d.avoid_added + list(d.reqs.values())
            for a in reversed(st.answers):
                if re.sub(r"\W", "", a["q"] or "") == q:
                    continue
                if similar(msg, a["msg"]) >= 0.85 or contained(a["msg"], msg) >= 0.8:
                    if news and any(k in msg and k not in a["msg"] for k in news):   # 改人数、换食材后重写同一道菜：新内容体现了就不算照抄
                        continue
                    found.append(_I("copy", "这次的回答和之前的一次回答几乎一样，但用户这次说的是新内容：针对用户这句话重新回答，不要照抄"))
                    break
        # 必须动作
        from .policy import satisfied
        for e in ctx.get("expects") or []:
            if e.hard and not satisfied(e, ctx.get("traj") or [], st):
                found.append(_I(e.code, e.hint))
    # 对原文：讲做法时的时间、温度
    if st is not None and recs and re.search(r"做法|👩‍🍳", msg):
        read = {(s.get("out") or {}).get("id") for s in (ctx.get("traj") or []) if s.get("tool") in ("get_recipe", "_program_read")}
        rid = recs[0]
        if rid in read or rid in st.read:
            r = kb.recs[rid]
            src = "\n".join(str(x) for x in (r.get("raw_ingredients") or [])) + "\n" + "\n".join(
                str(x) for x in (r.get("steps") or []))
            bad, src_t = source_mismatch(msg, src, user_text)
            if bad:
                found.append(_I("number", f"做法里的「{'」「'.join(bad[:3])}」原文里没有（原文写的是：{'、'.join(src_t[:6]) or '没写时间'}）："
                                         "照原文写；原文没写、你补充的要在前面加“约”"))
    # 系统用语
    for m in SYS_WORDS.finditer(msg):
        found.append(_I("sysword", f"回答里有系统用语：{m.group(0)}"))
        break
    # 夹英文：菜名（「」里的、推荐的菜的名字和原料）里的英文不算
    rest = NAME_QUOTED.sub("", msg)
    for r in recs:
        for w in [kb.recs[r].get("name") or ""] + [str(x) for x in kb.recs[r].get("raw_ingredients") or []]:
            rest = rest.replace(w, "")
    known_en = {w.lower() for r in recs for w in ENGLISH.findall(" ".join([kb.recs[r].get("name") or ""] + [str(x) for x in kb.recs[r].get("raw_ingredients") or []]))}
    for m in ENGLISH.finditer(rest):
        if m.group(0).lower() not in EN_OK and m.group(0).lower() not in known_en and not SYS_WORDS.search(m.group(0)):
            found.append(_I("english", f"回答里夹了英文：{m.group(0)}（用中文说）"))
            break
    # 用量离谱
    for name, (lo, hi) in UNIT_G.items():
        for m in re.finditer(name + r"\s*(\d+)\s*个[^，。\n]{0,4}?约?\s*(\d+)\s*(g|克)", msg):
            n, g = int(m.group(1)), int(m.group(2))
            if n > 0 and not lo <= g / n <= hi:
                found.append(_I("qty", f"用量可疑：{m.group(0)}（每个约 {g / n:.0f}g）"))
    hard = [x for x in found if blocks(x.code)]
    return hard, [x for x in found if not blocks(x.code)]


# ---------------- 程序直接清理（不退回、不花时间）
LEAK_HEAD = re.compile(r"^\s*(同上|如上|见上)[，,。.:：!！\s]*(但是?|不过)?[，,\s]*")
LEAK_ANY = re.compile(r"</?tool_call>|<\|im_(start|end)\|>|^\s*\{\s*\"(name|arguments|message|recipes)\".*$", re.M)


def sanitize(msg):
    """去掉漏进回答的内部用语：开头的“同上，但…”、工具调用 / JSON 残片。"""
    return LEAK_ANY.sub("", LEAK_HEAD.sub("", msg or "")).strip()


def _key(s):
    return re.sub(r"[\W_💡⚠️]+", "", s or "")


def clean_lines(msg, other_msgs=()):
    """删掉重复的提示：从别的菜的回答里整行抄来的 💡 / 易错点，以及同一个回答里重复的提示（易错点重复 💡）。
    只删提示，不动做法步骤和用料。返回 (清理后的回答, 删掉了几处)。"""
    prev = set()
    for m in other_msgs:
        for ln in (m or "").splitlines():
            for seg in ln.split("💡"):
                k = _key(seg)
                if len(k) >= 8:
                    prev.add(k)
    seen, out, removed, warn = [], [], 0, False
    dup = lambda k: len(k) >= 8 and (k in prev or any(k in x or x in k for x in seen if len(x) >= 8))
    for ln in (msg or "").splitlines():
        s = ln.strip()
        if "易错点" in s and len(_key(s)) <= 6:
            warn = True
            out.append(ln)
            continue
        if s.startswith("**") and s.endswith("**") and "易错点" not in s:
            warn = False
        head, *tips = ln.split("💡")
        is_tip_line = not _key(head) or warn                           # 整行都是提示（💡 开头，或在“易错点”下面）
        if is_tip_line:
            k = _key(ln)
            if dup(k):
                removed += 1
                continue
            seen.append(k)
            out.append(ln)
            continue
        keep = []
        for t in tips:                                                 # 步骤行里夹着的 💡
            k = _key(t)
            if dup(k):
                removed += 1
            else:
                seen.append(k)
                keep.append(t)
        out.append("💡".join([head] + keep).rstrip())
    text = "\n".join(out)
    text = re.sub(r"\n*\**\s*⚠️\s*易错点\s*\**\s*$", "", text.rstrip())  # 易错点下面全删光了：标题也去掉
    return re.sub(r"\n{3,}", "\n\n", text).strip(), removed
