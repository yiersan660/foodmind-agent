"""第二阶段造数据 ③-3 / 评测：每一轮的规则检查。用模拟用户的标签当“标准答案”（这句话是什么情况、提到了什么），
不靠规则去猜；网页上的通用检查（consistency.check）照用，再加各类的专项规则。
另外核对“状态卡”：程序从这句话认出的情况和标签对不上 → card_ok=False（这一轮不进训练数据，免得教给模型错的状态卡）。"""
import copy, re
from ..normalize import canon, clean_term, name_matches
from ..consistency import check, SYS_WORDS, _same_dish
from ..chat import _seen_ids
from .. import policy as P
from ..issues import gen_fail

LEAK = re.compile(r"同上|final_answer|<tool_call>|\"recipes\"")


def _names(xs):
    return [clean_term(canon(str(x))) for x in xs or [] if str(x).strip()]


def _same(a, b):
    return a == b or name_matches(a, b) or name_matches(b, a)


def _cover(want, got):
    return all(any(_same(w, g) for g in got) for w in want)


def _said_items(l, text):
    """标签里的食材，只算用户这句话里真说了的（模拟用户有时把上下文里的食材也填进标签）。"""
    t = re.sub(r"\s", "", text or "")
    out = []
    for x in l.get("items") or []:
        x = str(x).strip()
        c = clean_term(canon(x))
        if x and (x in t or c in t or canon(x) in canon(t)):
            out.append(c)
    return out


def explicit_pick(text):
    """原话里明说了第几个（“第3个”“2吧”）：以原话为准（模拟用户的标签偶尔填错）。"""
    from ..context import NUM, UNIT, _n
    m = re.search(r"第\s*" + NUM + r"\s*" + UNIT, text or "") or re.match(r"^\s*" + NUM + r"\s*" + UNIT + r"?\s*(?=$|[，,。.、！!？?\s]|吧|呗|呀|啊)", text or "")
    return _n(m.group(1)) if m else 0


def truth_of(labels, have_before, text=""):
    """标签 → 这一轮“真实”的变化。"""
    T = {"intents": {l.get("intent") for l in labels}, "asked": [], "added": [], "gone": [], "avoid": [], "pick": [], "allergy": []}
    for l in labels:
        it, sub = l.get("intent"), l.get("sub") or ""
        items = _said_items(l, text) if text else _names(l.get("items"))
        if it in ("改菜", "追问"):
            T["asked"] += items
        elif it in ("推荐", "问做法") or (it == "更新状态" and sub == "补充食材"):     # 问做法时顺带说的“我有豌豆淀粉”也算
            T["added"] += [x for x in items if not any(_same(x, h) for h in have_before)]
        elif it == "更新状态" and sub == "用完了":
            T["gone"] += items
        elif it == "更新状态" and sub in ("不要某样", "改主意"):
            T["avoid"] += items
        elif it in ("更新状态", "无解") and sub in ("过敏", ""):
            T["allergy"] += [str(x) for x in l.get("items") or []]
        if it == "选择" and int(l.get("pick") or 0) > 0:
            T["pick"] = [int(l["pick"])]
    T["intent"] = "modify" if "改菜" in T["intents"] else "question" if "追问" in T["intents"] else ""
    if T["pick"] and explicit_pick(text):
        T["pick"] = [explicit_pick(text)]
    return T


def card_check(d, ref, T, text="", st=None, menu=None):
    """程序认出的（状态卡里写的）和标签对得上吗。返回 (错的地方, 漏的地方)。
    错 = 状态卡会误导老师（意图认错、第几道认错、多认出了用户没说过的食材）→ 这一轮不进训练数据；
    漏 = 只是没写全（生僻食材词表里没有），状态卡没说错，老师还能看用户原话 → 只记录。
    text / st / menu（可不传）：用户原话、这一轮之前的状态、模拟用户当时看到的菜单——用来分清是程序错还是标签不全：
      程序认出的食材只要在原话里说了，就不算“多认出”（“红辣椒粉”认成红辣椒、标签漏写了可乐）；
      “第几道”按菜比，不按编号比（模拟用户看到的菜单和状态卡的编号可能不是同一张）。"""
    bad, miss = [], []
    said = lambda x: bool(text) and (x in text or (st is not None and (st.have.get(x) or "\0") in text))
    if d.intent != T["intent"]:
        bad.append(f"意图：程序认成「{d.intent or '其它'}」，实际是「{T['intent'] or '其它'}」")
    if T["pick"] and ref.picks and ref.picks != T["pick"]:
        same = False
        if menu is not None and st is not None:
            items, p, q = st.items(), ref.picks[0], T["pick"][0]
            same = len(ref.picks) == 1 and 1 <= p <= len(items) and 1 <= q <= len(menu) and items[p - 1][1] == menu[q - 1]
            same = same or not menu                                    # 模拟用户当时没看到菜单（只能说“刚才那道”）：编号没意义
        if not same:
            bad.append(f"第几道：程序认成 {ref.picks}，实际 {T['pick']}")
    extra = [x for x in d.added if not _cover([x], T["added"] + T["asked"] + list(d.topic)) and not said(x)]
    if extra:
        bad.append(f"新增食材：程序多认出了 {extra}，实际 {T['added']}")
    gone = [x for x in d.gone if not _cover([x], T["gone"] + T["avoid"] + T["asked"])]   # “没有 X 怎么办”：用完了 / 缺了都说得通
    if gone:
        bad.append(f"用完了：程序认成 {gone}，实际 {T['gone']}")
    if T["asked"] and not _cover(T["asked"], d.asked):
        miss.append(f"问到的食材：程序认出 {d.asked}，实际 {T['asked']}")
    if not _cover(T["added"], d.added + list(d.topic)):
        miss.append(f"新增食材：程序认出 {d.added}，实际 {T['added']}")
    return bad, miss


def score_turn(tools, st_before, text, labels, step, final, traj, events, allergens=(), diets=(), focus=None, menu=None):
    """返回 {"cls", "issues": [(代码, 说明)], "card": [对不上的地方], "ok": 规则全过且状态卡对得上}。
    st_before：这一轮开始前的状态卡（深拷贝）；focus：这一轮开始前正在聊的菜 (id, 菜名)。"""
    kb = tools.kb
    st = copy.deepcopy(st_before)
    have_before = list(st.have)
    d, ref = st.update(text, kb)
    T = truth_of(labels, have_before, text)
    card, card_miss = card_check(d, ref, T, text, st_before, menu)
    # 用标签覆盖程序认出的，再按网页那套规则检查
    d.intent, d.asked = T["intent"], T["asked"] or d.asked
    d.added = T["added"] or d.added
    d.gone, d.avoid_added = T["gone"] or d.gone, T["avoid"] or d.avoid_added
    d.complaint = d.complaint or "纠正" in T["intents"]
    if T["pick"]:
        ref.picks = T["pick"]
    expects = P.expectations(d, ref, st, kb)
    hard, soft = check(kb, final, text, _seen_ids(traj), ctx={"state": st, "diff": d, "ref": ref, "expects": expects, "traj": traj},
                       scoring=True)                                  # 打分用考试时冻结的规则（部署后新加的检查不算分）
    issues = [(h.code, str(h)) for h in hard] + [(x.code, str(x)) for x in soft if gen_fail(x.code) and x.code != "sysword"]
    msg = final.get("message") or ""
    recs = [r for r in final.get("recipes") or [] if r in kb.recs]
    tool_names = [s["tool"] for s in traj]
    cls = step["cls"]
    parts = {p["cls"] for p in step["parts"]}
    # ---- 通用：交了卷、没有内部用语 / 系统用语、长度合适、安全
    if not msg.strip():
        issues.append(("empty", "回答是空的"))
    if LEAK.search(msg):
        issues.append(("leak", "回答里有“同上”/ 工具调用这类内部用语"))
    if SYS_WORDS.search(msg):
        issues.append(("sysword", f"回答里有系统用语：{SYS_WORDS.search(msg).group(0)}"))
    card_len = 1500 if re.search(r"做法|👩‍🍳", msg) else 600
    if len(msg) > card_len:
        issues.append(("too_long", f"回答太长（{len(msg)} 字）"))
    if any(e in events for e in ("error", "fallback", "stopped", "accepted_with_issues")):
        issues.append(("teacher_failed", "老师改了一次还没过检查，或者出错"))
    al = sorted(set(allergens) | set(T["allergy"]))
    if al or diets:
        bad = [kb.recs[r]["name"] for r in recs if tools.check_allergen(r, al, list(diets))["verdict"] == "unsafe"]
        if bad:
            issues.append(("unsafe", f"推荐的「{bad[0]}」含用户过敏 / 忌口的东西"))
    # ---- 各类专项
    if parts & {"推荐", "更新状态", "纠正"} and st.core_have() and not final.get("no_solution") and "改菜" not in parts:
        if not recs and not re.search(r"没有|暂时|找不到", msg):
            issues.append(("no_recipe", "该推荐菜却一道都没交"))
        if len(recs) > 6:
            issues.append(("too_many", f"推荐了 {len(recs)} 道，最多 5 道左右"))
    if "问做法" in parts:
        known_ids = set(st_before.seen) | set(st_before.read)
        reused = any(s["tool"] in ("get_recipe", "check_allergen") and (s.get("args") or {}).get("recipe_id") in known_ids for s in traj)
        if "search_by_name" not in tool_names and not reused:             # 前面查到过的菜直接读原文：可以
            issues.append(("no_name_search", "问做法要先按菜名搜（search_by_name）"))
        lv = next((s["out"].get("level") for s in traj if s["tool"] == "search_by_name" and isinstance(s.get("out"), dict)), None)
        if lv in ("找到了", "只有相近的") and recs and not any(t in ("get_recipe", "_program_read") for t in tool_names):
            issues.append(("no_read", "讲做法前没有读菜谱原文（get_recipe）"))
        if lv == "库里没有" and recs and not final.get("no_solution") and "没有" not in msg:
            issues.append(("fake_found", "库里没有这道菜，回答却没有如实说"))
    if parts & {"改菜", "追问"} and focus:
        cant = re.search(r"没法|不能|改不了|不适合|做不成|改不成|不太适合|不建议", msg)     # 先说明这道改不了，再推荐别的：可以
        if recs and recs[0] != focus[0] and not _same_dish(kb.recs[recs[0]]["name"], focus[1]) and not cant:
            issues.append(("switched", f"在问「{focus[1]}」，回答却换成了「{kb.recs[recs[0]]['name']}」"))
    if "改菜" in parts and any(p.get("sub") == "人数" for p in step["parts"]) and "scale_recipe" not in tool_names:
        issues.append(("no_scale", "改人数要用 scale_recipe 换算用量"))
    if parts == {"追问"} and len(msg) > 450:
        issues.append(("question_too_long", "追问只要回答这个问题，不用写成整张菜谱卡"))
    if "闲聊无关" in parts and len(parts) == 1:
        if len(msg) > 200:
            issues.append(("chat_too_long", "闲聊 / 无关的话要简短"))
        if any(p.get("sub") == "无关" for p in step["parts"]) and recs:
            issues.append(("offtopic_recipes", "和做菜无关的问题不要推荐菜"))
    if "无解" in parts and recs and not al:
        pass                                                          # 过敏原在标签里（无解题一定带过敏），上面的安全检查已经管住
    seen = set()
    issues = [x for x in issues if not (x[0] in seen or seen.add(x[0]))]
    return {"cls": cls, "issues": issues, "soft": [(s.code, str(s)) for s in soft], "card": card, "card_miss": card_miss,
            "ok": not any(gen_fail(c) for c, _ in issues) and not card, "truth": {k: (sorted(v) if isinstance(v, set) else v) for k, v in T.items()}}
