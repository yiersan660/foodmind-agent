"""对话上下文跟踪：用户说“1”“第二道”“前两个”“除了第一个”“那个炒饭”“这道”时，弄清楚指的是哪道菜。

原则（比“改写用户原话”更稳）：
- 列表从哪来：模型交卷时提交的菜谱（结构化数据），按菜名在回答里出现的先后排序；保留最近 3 次推荐。
  不从回答文字里猜——做法步骤“1. 打蛋液：…”长得也像列表，猜会误伤。
- 怎么交给模型：**不改用户原话**，在后面附一段上下文说明（最近推荐了哪些菜；能确定时再加一句“可能指第几道”）。
  就算判断错了，原话还在，模型能自己纠正。
- 什么时候只给列表、不下判断：话里已经出现了菜名，或者是在抱怨/纠正（“你明明…”“不对”）。
- 说不清时反问：编号超出范围、前面根本没推荐过菜。
用法：r = resolve(text, lists, last_ids)；r.ask 不为空就直接反问；否则把 text + r.note 发给模型。"""
import re
from dataclasses import dataclass, field

CN = {"一": 1, "二": 2, "两": 2, "俩": 2, "三": 3, "仨": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
NUM = r"([0-9]{1,2}|[一二两俩三仨四五六七八九十])"
UNIT = r"(?:道|个|种|款|样|号|份菜|项)"
COMPLAINT = ("你明明", "明明", "不对", "不是这", "不是这个", "错了", "搞错", "笨", "我说的是", "我要的是", "我问的是", "答非所问",
             "没听懂", "理解错", "你咋", "怎么又", "说过了", "我刚说")
PRONOUN = ("这道", "那道", "这个菜", "那个菜", "这菜", "那菜", "它", "刚才那个", "刚才那道", "上一个", "上一道", "上面那个",
           "上面那道", "你说的那个", "这个怎么", "那个怎么", "这个要", "那个要", "这个能", "那个能")


PICKING = re.compile(r"吧|怎么做|咋做|做法|想做|就做|要这|选|来个|来一个")    # 在“选一道”的说法


def _n(s):
    return int(s) if s.isdigit() else CN.get(s, 0)


@dataclass
class Ref:
    picks: list = field(default_factory=list)      # 判断出的第几道（从 1 开始）
    excluded: list = field(default_factory=list)   # 用户排除的第几道
    note: str = ""                                 # 附在用户原话后面给模型看的上下文
    ask: str = ""                                  # 非空：直接反问用户，不交给模型
    show: str = ""                                 # 给用户看的一行说明（过程区）
    kind: str = "none"
    cue: bool = False                              # 话里有没有“第几道 / 那个炒饭 / 这道”这类指代


_DECOR = re.compile(r"[【\[(（][^】\])）]*[】\])）]|[～~！!。…♥❤]+|\s+")
_PREFIX = re.compile(r"^(超级好吃的|超好吃的|好吃的|漂亮的|美味的|简单的|简易版?|家常版?|自制的?|懒人版?|快手版?|超简单的?|超下饭的?|网红版?)+")


_EMOJI = re.compile("[\U0001F000-\U0001FFFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F☆★♡]+")


def display_name(nm):
    """给人看的菜名：去掉表情、【】（）里的备注、～！符号；“#宝宝辅食#6+土豆牛肉泥”“六月龄辅食｜土豆牛肉泥米糊”取菜名那段；
    “方便经济好吃日常的西红柿鸡蛋炒面”“漂亮的火腿花边煎蛋”去掉“…的”这类形容；“超级好吃的 / 自制”这类前缀也去掉。剩不到 2 个字就不去。"""
    raw = nm or ""
    x = _DECOR.sub("", _EMOJI.sub("", raw))
    if len(x) < 2:                                                    # 整个菜名都在括号里（“【南瓜饼】”）：只去掉括号
        x = re.sub(r"[【】\[\]（）()～~！!。…♥❤\s]", "", _EMOJI.sub("", raw)) or raw
    segs = [p for p in re.split(r"[|｜#/／]+", x) if p]
    if len(segs) > 1:
        x = max(segs, key=len)
    x = re.sub(r"^[0-9+＋\-.、]+", "", x) or x
    if re.search(r"[：:]", x) and len(re.split(r"[：:]", x)[-1]) >= 2:     # “广东靓汤之一：鱼头汤” → 鱼头汤
        x = re.split(r"[：:]", x)[-1]
    if "的" in x and len(x.rsplit("的", 1)[1]) >= 3:
        x = x.rsplit("的", 1)[1]
    y = _PREFIX.sub("", x)
    return y if len(y) >= 2 else (x if len(x) >= 2 else raw)


def order_by_text(final_ids, names, message):
    """交卷的菜谱按菜名在回答里第一次出现的位置排序（没出现的排在后面，保持原顺序）。
    names：{id: 菜名}。返回 [(id, 菜名)]，同名只留一个。"""
    seen, rows = set(), []
    for i, rid in enumerate(final_ids or []):
        nm = names.get(rid) or rid
        key = re.sub(r"[（(【\[].*?[）)】\]]|\s", "", nm)
        if key in seen:
            continue
        seen.add(key)
        pos = message.find(key) if message else -1
        if pos < 0 and message:                                  # 回答里写的是去掉修饰的菜名（“自制海鲜蛋炒饭”→“海鲜蛋炒饭”）
            pos = message.find(display_name(nm))
        rows.append((pos if pos >= 0 else 10 ** 6 + i, rid, nm))
    return [(rid, nm) for _, rid, nm in sorted(rows)]


def _core(nm):
    return re.sub(r"[（(【\[].*?[）)】\]]|\s", "", nm)


def _mentions_name(t, items):
    """话里是不是已经说出了某道菜的名字（或 3 个字以上的一段）。"""
    for _, nm in items:
        c = _core(nm)
        if c and (c in t or any(c[i:i + 3] in t for i in range(max(0, len(c) - 2)) if len(c) >= 4)):
            return True
    return False


def _name_hits(t, items):
    """话里说出了第几道的名字（整个菜名，或 4 个字以上菜名里的 3 个字一段）。"""
    out = []
    for i, (_, nm) in enumerate(items, 1):
        c = _core(nm)
        if c and (c in t or display_name(nm) in t or (len(c) >= 4 and any(c[j:j + 3] in t for j in range(len(c) - 2)))):
            out.append(i)
    return out


def _list_text(items):
    return " ".join(f"{i}.「{nm}」" for i, (_, nm) in enumerate(items, 1))


def resolve(text, lists, last_ids=None, menu_last=False):
    """text：用户这句话；lists：最近几次推荐 [[(id, 菜名), ...], ...]（最新的在最后）；
    last_ids：上一轮回答涉及的菜谱 id（讲了一道菜的做法时只有 1 个，“这道”“它”就指它）；
    menu_last：最新一次是编号菜单（哪怕只有 1 道），“1”就指它。"""
    t = (text or "").strip()
    items = next((x for x in reversed(lists or []) if len(x) >= 2), [])   # 最近一次“列了 2 道以上”的推荐
    single = (lists or [[]])[-1] if lists and len(lists[-1]) == 1 else []
    if menu_last and lists:
        items, single = lists[-1], []
    complaint = any(w in t for w in COMPLAINT)
    named = _mentions_name(t, items) if items else False
    r = Ref()

    # ---- 1. 先认出各种“第几道”的说法
    picks, excluded, kind, cue = [], [], None, False
    m_ex = re.search(r"(?:除了|不要|去掉|排除)\s*第?\s*" + NUM + r"\s*" + UNIT + r"?", t) or \
        re.search(r"第\s*" + NUM + r"\s*" + UNIT + r"\s*(?:不要|不行|算了|去掉)", t)
    m_front = re.search(r"前\s*" + NUM + r"\s*" + UNIT, t)
    m_multi = re.search(r"第?\s*" + NUM + r"\s*" + UNIT + r"?\s*(?:和|跟|与|、|,|，|还有)\s*第?\s*" + NUM + r"\s*" + UNIT + r"?", t)
    m_last = re.search(r"倒数第\s*" + NUM + r"\s*" + UNIT + r"?", t)
    m_final = re.search(r"最后(?:一|那)\s*" + UNIT, t)
    m_ord = re.search(r"第\s*" + NUM + r"\s*" + UNIT + r"(?!\s*(?:步|次|遍|天|回))", t)
    m_bare = re.match(r"^\s*" + NUM + r"\s*" + UNIT + r"?\s*(?=$|[，,。.、！!？?~～\s]|吧|呗|呀|啊|好|怎么|咋|要|吧)", t)
    m_all = re.search(r"(都要|全都要|全部都|都想做|几道都)", t)
    if m_ex:
        excluded, kind = [_n(m_ex.group(1))], "exclude"
    elif m_front:
        picks, kind = list(range(1, _n(m_front.group(1)) + 1)), "front"
    elif m_multi and (re.search(UNIT, m_multi.group(0)) or re.match(r"^\s*[0-9一二三四五六七八九十]", t)):
        picks, kind = [_n(m_multi.group(1)), _n(m_multi.group(2))], "multi"
    elif m_last:
        picks, kind = [-_n(m_last.group(1))], "from_end"
    elif m_final:
        picks, kind = [-1], "last"
    elif m_ord:
        picks, kind = [_n(m_ord.group(1))], "ordinal"
    elif m_bare and not re.match(r"^\s*" + NUM + r"\s*(?:个|份|斤|两|克|g|勺|碗|分钟|小时|人|次|遍)", t):
        picks, kind = [_n(m_bare.group(1))], "ordinal"
    elif m_all and items:
        picks, kind = list(range(1, len(items) + 1)), "all"
    cue = bool(kind)

    # ---- 2. 菜名片段：“那个炒饭”“煎蛋那道”“炒饭那个呢”
    if not cue and items:
        after = re.search(r"(?:那个|那道|这个|这道)([一-龥]{2,8})", t)
        before = re.search(r"([一-龥]{2,8})(?:那个|那道|这个|这道)", t)
        cands = ([after.group(1)[:L] for L in range(len(after.group(1)), 1, -1)] if after else []) + \
                ([before.group(1)[-L:] for L in range(len(before.group(1)), 1, -1)] if before else [])
        TYPE1 = "汤饭面粥饼包饺粉锅羹煲卷糕"                   # “那个汤”“那个饼”：单字的菜型也算
        cands += [x[0] for x in ([after.group(1)] if after else []) if x[0] in TYPE1] + \
                 [x[-1] for x in ([before.group(1)] if before else []) if x[-1] in TYPE1]
        for kw in cands:
            hits = [i for i, (_, nm) in enumerate(items, 1) if kw in nm]
            if len(hits) == 1:
                picks, kind, cue = hits, "fragment", True
                break
            if len(hits) > 1:
                kind, cue = "fragment_ambiguous", True
                break

    r.cue = cue
    # ---- 3. 代词：“这道”“它”“刚才那个”
    pron = any(p in t for p in PRONOUN)
    if not cue and pron:
        if single:
            r.note = f"（对话上下文，供参考：上一轮讲的是「{single[0][1]}」，用户说的“这道/它”应该指它。）"
            r.show, r.kind, r.cue = f"理解为：指上一轮的「{single[0][1]}」", "pronoun", True
            return r
        if items:
            kind, cue = "pronoun_ambiguous", True
            r.cue = True

    if not cue and not complaint:
        return r                                     # 和前面的推荐无关：原样交给模型

    # ---- 4. 编号换成菜名；说不清就反问
    if (picks or excluded) and not items:
        if single and picks == [1]:
            items = single
        else:
            r.ask = "你指的是哪道菜呀？前面还没有列出几道菜，可以直接告诉我菜名～"
            r.kind = "ask_no_list"
            return r
    n = len(items)
    norm = [p if p > 0 else n + 1 + p for p in picks]
    bad = [p for p in norm + excluded if not 1 <= p <= n]
    if bad:
        r.ask = f"你指的是哪一道？最近推荐的是：{_list_text(items)}"
        r.kind = "ask_out_of_range"
        return r
    ctx = f"（对话上下文，供参考：最近一次推荐的菜依次是 {_list_text(items)}。"
    if named and not complaint and not excluded and PICKING.search(t):   # 在选菜时说了菜名：只对上一道、和“第几道”不矛盾 → 就是它
        hits = _name_hits(t, items)
        if len(hits) == 1 and (not norm or norm == hits):
            norm, kind, named = hits, kind or "named", False
    if complaint or named:                           # 抱怨 / 菜名对上好几道或和“第几道”矛盾：只给列表，不替用户下判断
        r.note, r.kind = ctx + "）", "list_only"
        r.show = "附上了最近推荐的菜单，供助手核对"
        return r
    if excluded:
        keep = [i for i in range(1, n + 1) if i not in excluded]
        names = "、".join(f"第{i}道「{items[i - 1][1]}」" for i in keep)
        r.note = ctx + f"用户不要第{excluded[0]}道「{items[excluded[0] - 1][1]}」，剩下的是 {names}。）"
        r.show, r.kind = f"理解为：不要第{excluded[0]}道「{items[excluded[0] - 1][1]}」", "exclude"
        return r
    if norm:
        names = "、".join(f"第{i}道「{items[i - 1][1]}」" for i in norm)
        r.picks, r.note = norm, ctx + f"用户这句话指的应该是 {names}。）"
        r.show, r.kind = f"理解为：{names}", kind
        return r
    r.note, r.kind = ctx + "）", kind or "list_only"            # 有指代但说不准（“这个”“那个炒饭”对上好几道）
    r.show = "附上了最近推荐的菜单，供助手判断"
    return r
