"""每轮第 2 步和第 4 步（聊天前端用；评测不用）。
第 2 步  这一轮必须做什么：RULES 规则表，“变了什么 → 必须做的事”，一行一条。
         附在用户话后面提前告诉模型（advice）；交卷时对照工具调用核对，没做到就退回（hint）。
第 4 步  模型做不到时程序兜底：退回重答 → 程序替它查（program_search / program_read）→ 直接列出查到的菜（fallback_answer）。"""
import re
from dataclasses import dataclass, field
from .normalize import canon, clean_term, name_matches, ALIASES
from .context import display_name
from .state import STAPLES, NONFOOD
from .issues import checked
from .kb import recipe_quality


@dataclass
class Expect:
    code: str                  # search_all / read_recipe / rescale / use_added
    hard: bool                 # True：没做到要退回；False：只提醒（按 issues.py 的目录）
    advice: str                # 附在用户话后面
    hint: str = ""             # 没做到时退回的说法
    args: dict = field(default_factory=dict)


def _j(xs):
    return "、".join(xs)


def _search_all(d, ref, st, kb):
    have = st.core_have()
    taste_or_tool = any(k.startswith(("口味", "厨具", "时间", "难度")) for k in d.reqs)
    trigger = d.added or d.gone or d.avoid_added or taste_or_tool or d.complaint or d.refers_all or \
        (d.ingredient_turn and not st.last_covers(kb))
    if have and trigger and not ref.picks and not ref.excluded and not d.intent:   # 在改 / 问当前这道菜：不要求重新搜
        return Expect("search_all", checked("search_all"),
                      advice=f"建议先把 {_j(have)} 放进同一次 search_recipes 的 include 里查（不要分开查）"
                             + (f"，exclude 填 {_j(st.avoid)}" if st.avoid else ""),
                      hint=f"用户现在有 {_j(have)}，这一轮要把它们放进同一次 search_recipes 的 include 里重新查，再从结果里推荐",
                      args={"include": have})


def _read_recipe(d, ref, st, kb):
    items = st.items()
    if len(ref.picks) == 1 and items and 1 <= ref.picks[0] <= len(items):
        rid, name = items[ref.picks[0] - 1]
        if rid in getattr(st, "detailed", []) and not d.repeat_ok:       # 前面已经给过完整做法：不用再读一遍
            return None
        return Expect("read_recipe", checked("read_recipe"), advice=f"用户选的是「{name}」：用 get_recipe 读它的原文（id {rid}）再回答",
                      hint=f"用户选的是「{name}」，要先用 get_recipe 读它的原文（id {rid}）再回答", args={"id": rid, "name": name})


def _rescale(d, ref, st, kb):
    f = st.focus()
    if "人数" in d.reqs and f:
        return Expect("rescale", checked("rescale"), advice=f"人数改成 {d.reqs['人数']}：用 scale_recipe 换算「{f[1]}」的用量，不要自己估")


def _use_added(d, ref, st, kb):
    if ref.picks and d.added:
        return Expect("use_added", checked("use_added"), advice=f"用户还补充了 {_j(d.added)}：说明能不能加进这道菜、怎么加；加不进去就再推荐一道能用上的")


def _read_full(d, ref, st, kb):
    """要正在聊的这道菜的完整做法：先读它的原文（前面读过也行）。"""
    f = st.focus_of(ref) if d.full else None
    if f:
        return Expect("read_recipe", checked("read_recipe"), advice="",
                      hint=f"用户要「{f[1]}」的完整做法，要先用 get_recipe 读它的原文（id {f[0]}）再写", args={"id": f[0], "name": f[1]})


RULES = [_search_all, _read_recipe, _read_full, _rescale, _use_added]       # 多一种情况 = 加一个函数


def expectations(d, ref, st, kb):
    return [e for e in (r(d, ref, st, kb) for r in RULES) if e]


def _covers(include, need):
    inc = [clean_term(canon(x)) for x in include or []]
    return all(any(i == h or name_matches(i, h) or name_matches(h, i) for i in inc) for h in need)


def satisfied(e, traj, st):
    if not e.hard:
        return True
    if e.code == "search_all":
        return any(s["tool"] == "_program_search" or
                   (s["tool"] == "search_recipes" and _covers((s.get("args") or {}).get("include"), e.args["include"])) for s in traj)
    if e.code == "read_recipe":
        core = lambda n: canon(n or "").split("（")[0]
        return e.args["id"] in st.read or any(
            s["tool"] in ("get_recipe", "_program_read") and ((s.get("args") or {}).get("recipe_id") == e.args["id"]
                                                             or core((s.get("out") or {}).get("name")) == core(e.args["name"]))
            for s in traj)
    return True


# ---------------- 第 4 步：程序兜底
OPTIONAL = re.compile(r"可选|备选|可不放|可省|随意|喜欢的话")


def extra_needed(kb, rid, have):
    """做这道菜，除了用户已有的、调料、注明“可选”的，还得另外准备哪些食材。"""
    r = kb.recs.get(rid) or {}
    raw = "\n".join(str(x) for x in r.get("raw_ingredients") or [])
    out = []
    for it in r.get("ingredients") or []:
        n = re.sub(r"^[克g个只片根勺适量少许]+", "", canon(it.get("name") or ""))      # 原料名前面残留的单位（“克葱花”）
        c = clean_term(n)
        if not n or n in STAPLES or c in STAPLES or n in NONFOOD:
            continue
        if any(name_matches(h, n) or name_matches(h, c) or name_matches(c, h) for h in have):
            continue
        if re.search(re.escape(it.get("name") or n) + r"[^，,、\n]{0,4}(" + OPTIONAL.pattern + ")", raw):
            continue
        out.append(n)
    return list(dict.fromkeys(out))


SPECIAL = re.compile(r"辅食|宝宝|婴儿|月龄|月宝|离乳|宠物|狗狗|猫咪")     # 特殊用途的菜：往后排
_SHORT = {}


def name_hits(name, have):
    """菜名里点到了几样用户的食材（“火腿蛋炒饭”点到 火腿、鸡蛋、米饭；单字简称 蛋→鸡蛋、饭→米饭 也算）。"""
    if not _SHORT:
        for k, v in ALIASES.items():
            if len(k) == 1:
                _SHORT.setdefault(v, []).append(k)
    return sum(1 for h in have if h in name or any(s in name for s in _SHORT.get(h, [])))


def rank_key(kb, rid, have):
    """程序推荐的排序：特殊用途（宝宝辅食…）往后 → 要另外准备的越少越前（3 样以上算一档）→ 菜名越贴合用户的食材越前
    → 精选版优先 → 写得越完整越前。"""
    name = kb.recs[rid].get("name") or ""
    pref = 0 if rid.startswith("cur_") else 1 if rid.startswith("htc_") else 2
    return (bool(SPECIAL.search(name)), min(len(extra_needed(kb, rid, have)), 3), -name_hits(name, have), pref,
            -recipe_quality(kb.recs[rid]), rid)


def program_search(tools, st, profile, include=None):
    """按状态卡里的全部食材（或指定的 include）查一次（带上不要的、过敏忌口），再按“少买东西、精选优先、写得完整”重新排序、同名去重。
    一样都查不到时，试着去掉一样再查。"""
    have, avoid = list(include) if include is not None else st.core_have(), list(st.avoid)
    p = profile or {}
    kw = dict(exclude=avoid, allergens=list(p.get("allergens") or []), diets=list(p.get("diets") or []), limit=20)
    out, dropped = tools.search_recipes(include=have, **kw), []
    if not out.get("recipes") and len(have) >= 2:
        best = None
        for x in reversed(have):                               # 先试着去掉后说的
            o = tools.search_recipes(include=[h for h in have if h != x], **kw)
            if o.get("recipes") and (best is None or o.get("total", 0) > best[1].get("total", 0)):
                best = (x, o)
        if best:
            dropped, out = [best[0]], best[1]
    inc, kb = [h for h in have if h not in dropped], tools.kb
    recs, seen = [], set()
    for r in sorted(out.get("recipes") or [], key=lambda r: rank_key(kb, r["id"], inc)):
        key = display_name(r.get("name"))
        if key in seen or r.get("verdict") not in (None, "safe", "unknown"):
            continue
        seen.add(key)
        recs.append(dict(r, show=key, extra=extra_needed(kb, r["id"], inc)))
    return dict(out, recipes=recs[:8], include=inc, dropped=dropped, exclude=avoid)


def _said(st, xs):
    """用用户自己的说法（米饭 → 冷饭）。"""
    return [st.have.get(x, x) if st is not None else x for x in xs]


def fallback_answer(prog, st=None):
    """模型怎么都没答好：直接把程序查到的菜列出来（每道都真实存在、都用上了用户的食材）。"""
    recs = (prog or {}).get("recipes") or []
    recs = recs[:5]
    if not recs:
        return None
    head = f"按你说的 {_j(_said(st, prog['include']))}"
    if prog.get("dropped"):
        head = f"没有同时用上 {_j(_said(st, prog['include'] + prog['dropped']))} 的菜，先不算 {_j(_said(st, prog['dropped']))}，" + head
    lines = [f"{i}. **{r['show']}**" + (f"（还要准备：{_j(r['extra'][:3])}）" if r.get("extra") else "（不用另外买菜）")
             for i, r in enumerate(recs, 1)]
    return {"message": head + "，可以做这几道：\n\n" + "\n".join(lines) + "\n\n想做哪一道？告诉我编号就行。",
            "recipes": [r["id"] for r in recs], "followups": ["第 1 道怎么做", "还有别的吗"]}


def suggest_line(prog, st, d, pick, exclude=()):
    """回答能用、只是漏了用户的食材：不推翻回答，在末尾补一句能用上的菜。"""
    recs = [r for r in (prog or {}).get("recipes") or [] if r["id"] not in set(exclude)][:3]
    if not recs:
        return None
    names = "".join(f"「{r['show']}」" for r in recs)
    new = [x for x in d.added if x in (prog.get("include") or [])] if pick else []
    if new:
        text = f"另外，你说还有{_j(_said(st, new))}：把它也用上的话，还可以做{names}，想做哪道直接说菜名。"
    else:
        text = f"另外，{_j(_said(st, prog['include']))}都能用上的有{names}，想做哪道直接说菜名。"
    return {"text": text, "ids": [r["id"] for r in recs]}


# ---------------- 改 / 问当前这道菜：兜底不换菜，只补有根据的话
def main_ingredients(kb, rid, k=1):
    """一道菜的主料：原料表里最前面的几样（不算调料）。"""
    out = []
    for it in (kb.recs.get(rid) or {}).get("ingredients") or []:
        n = clean_term(canon(it.get("name") or ""))
        if n and n not in STAPLES and n not in NONFOOD and n not in out:
            out.append(n)
        if len(out) >= k:
            break
    return out


def modify_facts(tools, st, d, focus, profile):
    """用户问能不能改正在聊的菜（加 X / 没有 X / 用 X 替换）：程序能确定的事实——
    原文有没有用到 X；替代表里 X 能用什么代替；菜谱库里同时用到“这道菜的主料 + X”的做法（可参考用量和时间）。"""
    from .state import in_source
    kb, (rid, name) = tools.kb, focus
    name = display_name(name)
    items = d.asked or []
    used = [x for x in items if in_source(kb, rid, x)]                   # 原料表、原文、步骤里任何一处写了都算（“适量葱姜蒜八角料酒”）
    unused = [x for x in items if x not in used]
    parts, ids = [], []
    if used:
        parts.append(f"「{name}」原文里本来就用到了{_j(_said(st, used))}")
    if unused:
        parts.append(f"「{name}」原文没有用到{_j(_said(st, unused))}")
    main = main_ingredients(kb, rid, 2)
    for x in items:
        if st.avoid.get(x) or x in d.gone:
            sub = tools.substitute(x)
            if sub.get("found"):
                parts.append(f"没有{x}的话，可以用" + "或".join(f"{o['name']}（{o['why']}）" for o in sub["options"][:2]) + "代替")
            elif x in used:                                           # 替代表里没有：按它在这道菜里是不是主料说
                parts.append(f"{x}是这道菜的主料，没有的话不太好做" if x in main else f"{x}在这道菜里是配料，没有的话可以不放")
    add = [x for x in unused if x not in st.avoid and x not in STAPLES]
    if add:
        inc = main_ingredients(kb, rid, 1) + add
        prog = program_search(tools, st, profile, include=inc)
        recs = [r for r in prog.get("recipes") or [] if r["id"] != rid][:3]
        if recs:
            parts.append(f"菜谱库里同时用到{_j(prog['include'])}的做法有" + "".join(f"「{r['show']}」" for r in recs) + "，可以参考它们的用量和时间")
            ids = [r["id"] for r in recs]
    return parts, ids


def modify_line(tools, st, d, focus, profile):
    parts, ids = modify_facts(tools, st, d, focus, profile)
    if not parts:
        return None
    return {"text": f"补充一下（关于{_j(_said(st, d.asked))}）：" + "；".join(parts) + "。", "ids": ids}


def modify_answer(tools, st, d, focus, profile):
    """模型怎么都没答好（比如照抄）：程序给出能确定的事实，不换菜。"""
    parts, ids = modify_facts(tools, st, d, focus, profile)
    if not parts:
        return None
    head = f"关于在「{display_name(focus[1])}」里" + (f"用{_j(_said(st, d.asked))}" if d.asked else "这样改") + "，我能确定的是：\n\n"
    return {"message": head + "\n".join(f"- {p}" for p in parts) + "\n\n要看按你的情况改好的完整做法，点下面的「给我完整做法」。",
            "recipes": [focus[0]] + ids, "_extra": ids, "followups": [FULL_CHIP]}


FULL_CHIP = "给我完整做法"                                            # 按钮文字：会被认成“要完整做法”（lexicon.FULL_ASK）
TIME_Q = re.compile(r"多久|几分钟|多长时间|时间")
TIME_IN = re.compile(r"\d+\s*(分钟|小时|秒)|[一二两三四五六七八九十半]+\s*(分钟|小时)")
HEAT_Q = re.compile(r"火|温度|几成热|油温")


def _src_lines(kb, rid, items, text):
    """原文里和这个问题有关的行：用料里提到这几样的、步骤里提到这几样的；没提到食材时按问法找（多久 → 带时间的步骤）。"""
    from .state import find_terms
    r = kb.recs[rid]
    ings, steps = r.get("ingredients") or [], [str(x).strip() for x in r.get("steps") or [] if str(x).strip()]
    hit = lambda line, x: any(m.name == x for m in find_terms(line, kb, syn=True))   # 按认出的食材比（西红柿 = 番茄；番茄酱 ≠ 番茄）
    out = []
    for x in items:
        out += [f"用料：{i.get('raw') or i.get('name')}" for i in ings
                if clean_term(canon(i.get("name") or "")) == x or x in [clean_term(canon(a)) for a in i.get("alternatives") or []]
                or hit(i.get("raw") or "", x)]
        out += [f"第 {k} 步：{st}" for k, st in enumerate(steps, 1) if hit(st, x)]
    if not out:
        pat = TIME_IN if TIME_Q.search(text or "") else HEAT_Q if HEAT_Q.search(text or "") else None
        if pat is not None:
            out = [f"第 {k} 步：{st}" for k, st in enumerate(steps, 1) if pat.search(st)]
    if not out:                                                       # 什么都对不上：给出整张用料表
        out = ["用料：" + "、".join(i.get("raw") or i.get("name") for i in ings)]
    return list(dict.fromkeys(out))[:6]


def question_line(tools, st, d, focus, profile, text=""):
    """追问：回答能用、只是漏了用户问到的东西 → 末尾补上原文怎么写。"""
    lines = _src_lines(tools.kb, focus[0], d.asked or [], text)
    return {"text": f"补充一下（「{display_name(focus[1])}」原文）：" + "；".join(lines) + "。", "ids": []}


def question_answer(tools, st, d, focus, profile, text=""):
    """追问、模型怎么都没答好：直接引原文里有关的几行（原文是怎么写的，就怎么说）。"""
    lines = _src_lines(tools.kb, focus[0], d.asked or [], text)
    vague = any(re.search(r"少许|适量|随意|若干", x) for x in lines)
    return {"message": f"「{display_name(focus[1])}」原文是这样写的：\n\n" + "\n".join(f"- {x}" for x in lines)
            + ("\n\n原文写“少许 / 适量”的，按口味来就行。" if vague else ""),
            "recipes": [focus[0]], "followups": [FULL_CHIP]}


class _Tools:
    def __init__(self, kb):
        self.kb = kb


def full_answer(tools, st, d, focus, profile):
    """要完整做法、模型怎么都没写好（换了菜 / 照抄）：按原文给出完整做法，用户没有的标“可不放”，用户有、原文没有的列在后面。
    不替模型编“怎么加”的具体做法。"""
    from .state import in_source
    kb, (rid, name) = tools.kb, focus
    from .state import find_terms
    r = kb.recs[rid]
    lines = [str(x).strip() for x in r.get("raw_ingredients") or [] if str(x).strip()] or \
        [i.get("raw") or i.get("name") for i in r.get("ingredients") or []]   # 用料按原文的写法（“2个或3个鸡蛋”）
    mark = lambda line: next((f"（{'不要' if st.avoid[m.name] == '不要' else '没有'}{m.name}的话可以不放）"
                              for m in find_terms(line, kb, syn=True) if m.name in st.avoid), "")
    ings = [f"- {x}{mark(x)}" for x in _dedupe_ings(lines, kb)]
    steps = [f"{k}. {x}" for k, x in enumerate([str(x).strip() for x in r.get("steps") or [] if str(x).strip()], 1)]
    extra = [x for x in list(st.have) + list(d.asked) if x not in st.avoid and not in_source(kb, rid, x)]
    used = [x for x in list(d.asked) if x not in st.avoid and in_source(kb, rid, x)]
    msg = f"这是「{display_name(name)}」原文的完整做法：\n\n**🥬 用料**\n" + "\n".join(ings) + "\n\n**👩‍🍳 做法**\n" + "\n".join(steps)
    if used:
        msg += f"\n\n原文里本来就用到了{_j(_said(st, list(dict.fromkeys(used))))}，正好用你的。"
    if extra:
        msg += f"\n\n你提到的{_j(_said(st, list(dict.fromkeys(extra))))}原文没有用到，想加的话按口味少量加。"
    return {"message": msg, "recipes": [rid]}


def focus_answer(tools, st, d, focus, profile, text=""):
    """在改 / 问正在聊的菜、模型的回答不能用：要完整做法 → 原文完整做法；追问 → 原文有关的几行；改菜 → 程序能确定的事实。"""
    if d.full:
        return full_answer(tools, st, d, focus, profile)
    if d.intent == "question":
        return question_answer(tools, st, d, focus, profile, text)
    return modify_answer(tools, st, d, focus, profile)


# ---------------- 菜谱卡的用料和做法按原文给（定稿方案第 2 步）
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\u20E3]")
HEAD_ING = re.compile(r"^\W*(用料|食材|材料|原料)\W*$")
HEAD_STEP = re.compile(r"^\W*(做法|步骤|制作步骤|具体做法)\W*$")
HEAD_ANY = re.compile(r"^\s*\*\*[^*\n]{1,16}\*\*\s*$")                 # 单独一行的加粗小标题（**⚠️ 易错点**）


def _dedupe_ings(lines, kb):
    """原菜谱有时带用量的一份清单、只有名字的一份清单都在：只有名字、而这样东西前面已经列过的那一行跳过。"""
    from .state import find_terms
    out, seen, heads = [], set(), set()
    head = lambda x: re.split(r"[\s\d（(,，:：]", str(x).strip(), 1)[0]     # 行首的名字（“大蒜 4 瓣” → 大蒜）：认不出的食材也能对上
    for x in lines:
        names = {m.name for m in find_terms(x, kb, syn=True)}
        bare = not re.search(r"\d|[一两二三四五六七八九十半]\s*[个克勺根片颗瓣把碗杯只块斤]|适量|少许|若干", x)
        if bare and ((names and names <= seen) or str(x).strip() in heads):
            continue
        seen |= names
        heads.add(head(x))
        out.append(x)
    return out


def _clean_src(x):
    return re.sub(r"\s+", " ", EMOJI.sub("", str(x))).strip(" ，,。")


def _fmt_qty(row):
    if row.get("qty") is not None:
        q = row["qty"]
        return f"{int(q) if float(q).is_integer() else q}{row.get('unit') or ''}"
    if row.get("qty_low") is not None:
        return f"{row['qty_low']}~{row['qty_high']}{row.get('unit') or ''}"
    return "适量"


WANT_CARD = re.compile(r"怎么做|咋做|做法|步骤|教我|怎么弄|咋弄")


def render_card(kb, st, final, traj, d=None, ref=None, text=""):
    """菜谱卡的用料和做法按原文给：
    - 模型给了完整菜谱卡（有“用料”“做法”两块）：这两块换成原文（去掉表情；没有 / 不要的标“可以不放”，替代表查到的写上；
      改了人数、用 scale_recipe 换算过的用换算后的用量）。开头一两句和“易错点”这些模型写的部分保留。
    - 用户要做法（选了一道 / 问怎么做 / 要完整做法），模型却只写了几句简略的步骤：整个换成原文的完整做法。
    不换的情况：用户这句话在改正在聊的菜（加料、改口味 / 时间…，模型按要求改过的用量和步骤要留着；要完整做法、只是缺 / 不要某几样的除外；
    换一道清淡的这类“按要求推荐新菜”照样换）、
    改了人数却没换算、找不到这两块。返回新的回答或 None。"""
    from .state import find_terms, full_recipe, in_source
    msg, recs = final.get("message") or "", [r for r in final.get("recipes") or [] if r in kb.recs]
    if not recs:
        return None
    rid = recs[0]
    if d is not None and d.intent == "modify":                         # 在改正在聊的这道菜：模型按要求改过的卡留着
        only_lack = d.full and all(x in st.avoid or in_source(kb, rid, x) for x in d.asked) and not any(k != "人数" for k in d.reqs)
        if not only_lack:
            return None
    if not full_recipe(msg):
        want = d is not None and (d.full or (ref is not None and len(ref.picks) == 1 and not d.intent) or
                                  (not d.intent and bool(WANT_CARD.search(text or ""))))
        if not want or "人数" in st.reqs or d.added or final.get("_patched") or final.get("_fallback"):
            return None                                               # 这句话还说了新食材 / 程序已经补过一句或兜过底：不整个换掉
        return full_answer(_Tools(kb), st, d, (rid, kb.recs[rid]["name"]), {})["message"]
    scaled = next((x["out"] for x in traj if x.get("tool") == "scale_recipe" and (x.get("out") or {}).get("id") == rid), None)
    if scaled is None and "人数" in st.reqs:                          # 改了人数却没换算：模型写的用量可能是它自己算的，不换
        return None
    lines = msg.split("\n")
    i_ing = next((k for k, l in enumerate(lines) if HEAD_ING.match(l)), None)
    i_step = next((k for k, l in enumerate(lines) if HEAD_STEP.match(l) and (i_ing is None or k > i_ing)), None)
    if i_ing is None or i_step is None:
        return None
    i_end = next((k for k in range(i_step + 1, len(lines)) if HEAD_ANY.match(lines[k]) and not HEAD_STEP.match(lines[k])), len(lines))
    r = kb.recs[rid]
    subs = {}
    for x in traj:
        if x.get("tool") == "substitute" and (x.get("out") or {}).get("found"):
            subs[clean_term(canon((x.get("args") or {}).get("ingredient") or ""))] = [o["name"] for o in x["out"]["options"][:2]]

    def mark(text):
        for m in find_terms(text, kb, syn=True):
            if m.name in st.avoid:
                alt = f"，或用{'/'.join(subs[m.name])}代替" if subs.get(m.name) else ""
                return f"（{'不要' if st.avoid[m.name] == '不要' else '没有'}{m.name}的话可以不放{alt}）"
        return ""
    if scaled:
        ing = [f"- {row['name']} {_fmt_qty(row)}{mark(row['name'])}" for row in scaled.get("ingredients") or []]
    else:
        src = [_clean_src(x) for x in r.get("raw_ingredients") or [] if _clean_src(x)] or \
            [_clean_src(i.get("raw") or i.get("name")) for i in r.get("ingredients") or []]
        ing = [f"- {x}{mark(x)}" for x in _dedupe_ings(src, kb)]
    steps = [f"{k}. {x}" for k, x in enumerate([_clean_src(x) for x in r.get("steps") or [] if _clean_src(x)], 1)]
    if not ing or not steps:
        return None
    out = lines[:i_ing] + [lines[i_ing]] + ing + [""] + [lines[i_step]] + steps + ([""] if i_end < len(lines) else []) + lines[i_end:]
    return "\n".join(out).strip()
