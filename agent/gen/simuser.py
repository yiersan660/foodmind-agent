"""第二阶段造数据 ③-1：模拟用户。按“这一轮要做的事”说一句像真人的话，同时交一份结构化标签（打分用标签，不靠规则猜）。"""
from .common import forced_tool
from .plan import CLASSES

INTENTS = [c for c in CLASSES if c != "复合"]
SAY_TOOL = {
    "name": "say",
    "description": "提交用户这一轮说的话，以及这句话的结构化标签。",
    "input_schema": {"type": "object", "properties": {
        "utterance": {"type": "string", "description": "用户这一轮说的话（就是要发给助手的那一句）"},
        "labels": {"type": "array", "description": "这句话里做了哪几件事（一般 1 件，复合句 2 件）", "items": {"type": "object", "properties": {
            "intent": {"type": "string", "enum": INTENTS},
            "sub": {"type": "string", "description": "细类，照抄任务说明里给的（如 加料 / 缺料 / 补充食材 / 过敏 / 开场）"},
            "items": {"type": "array", "items": {"type": "string"}, "description": "这句话里提到的食材（用你话里的说法）"},
            "pick": {"type": "integer", "description": "选了刚才列出的第几道（从 1 开始）；没选就填 0"},
            "dish": {"type": "string", "description": "问到的菜名；没有就空"}},
            "required": ["intent"]}}},
        "required": ["utterance", "labels"]}}

SYSTEM = """你在扮演一个正在用手机和做菜助手 FoodMind 聊天的普通中国用户。你每次只说用户的一句话，然后调用 say 提交。
要求：
- 像微信聊天：通常 4～30 个字，不客套，不用书面语；不要提“助手 / 模型 / 测试 / 标签”。
- 只说这一轮任务要你说的内容，不要一次把冰箱里所有东西、所有要求都说出来。
- 说“第几道 / 那个 / 这个”时，只能指“刚才列出的菜”里真有的那道。
- 说话风格按“风格”一栏来；可以有错别字、口语、省略。
- labels 要如实描述你这句话实际做了什么（intent 必须是任务里要求的类别，sub 照抄任务里的细类）。"""


def describe(part, s, menu):
    """把这一轮要做的事写成给模拟用户看的说明。"""
    c, sub = part["cls"], part.get("sub", "")
    lim = "、".join(s.allergens + s.diets)
    extra = {"过敏": f"你（或家人）对{lim}过敏/忌口" if lim else "", "忌口": f"你{lim}" if lim else "",
             "厨具": f"家里没有{s.lack_tool}" if s.lack_tool else "", "人数": f"{s.servings} 个人吃" if s.servings else "",
             "口味": s.taste, "时间": f"只有 {s.time_min} 分钟左右" if s.time_min else ""}
    if c == "推荐":
        items = "、".join(part["items"])
        more = "；".join(extra[m] for m in part.get("mention", []) if extra.get(m))
        return (f"[推荐] 告诉助手你手边有：{items}（可以只说其中大部分，用你自己的说法），问能做什么菜。" + (f" 顺便提一下：{more}。" if more else "") +
                (" 顺口说一句想多看几个选择（比如“多推荐几道”“给我几个选项”）。" if part.get("want_list") else ""))
    if c == "问做法":
        return f"[问做法] 问「{part['dish']}」怎么做。" + (f" 顺便提一下：{extra['过敏']}。" if lim and s.allergens else "")
    if c == "选择" and part.get("pick_n") and 1 <= part["pick_n"] <= len(menu):     # 评测集：同一个菜单分两条，指定选不同的菜
        names = " ".join(f"{i}.{n}" for i, n in enumerate(menu, 1))
        n = part["pick_n"]
        return (f"[选择] 从刚才列出的菜里选第 {n} 道「{menu[n - 1]}」，想知道怎么做。说法用「{part['form']}」的方式"
                f"（编号如“{n}”；第几道如“第{'一二三四五'[n - 1] if n <= 5 else n}个”；菜名片段：只说菜名里的一部分）。刚才列出的菜：{names}。pick 填 {n}。")
    if c == "选择":
        names = " ".join(f"{i}.{n}" for i, n in enumerate(menu, 1)) or "（没有列表：就说想做刚才提到的那道）"
        return f"[选择] 从刚才列出的菜里选一道，想知道怎么做。说法用「{part['form']}」的方式（编号如“2”；第几道如“第二个”；菜名片段如“那个汤”；这个那个如“这个吧”）。刚才列出的菜：{names}。pick 填你选的编号。"
    if c == "改菜":
        it = part["item"]
        txt = {"加料": f"问能不能在正在聊的这道菜里加{it}", "替换": f"问能不能用{it[1] if isinstance(it, list) else it}代替{it[0] if isinstance(it, list) else ''}",
               "缺料": f"说你没有{it}，问怎么办", "去料": f"问不放{it}行不行", "人数": f"说要改成 {it} 个人吃，用量怎么调",
               "口味": f"说想要{it}，问这道菜怎么改", "厨具": f"说家里没有{it}，问这道菜还能怎么做", "时间": f"说只有 {it} 分钟，问能不能快一点"}[sub]
        return f"[改菜·{sub}] 针对正在聊的这道菜：{txt}。"
    if c == "追问":
        return f"[追问] 针对正在聊的这道菜追问：{part['about']}。"
    if c == "更新状态":
        it = "、".join(part.get("item") or [])
        txt = {"补充食材": f"补充说你还有{it}", "用完了": f"说{it}用完了 / 没有了", "不要某样": f"说不想用{it}",
               "改主意": f"说还是不用{it}了", "过敏": f"说你（或家人）对{it}过敏"}[sub]
        return f"[更新状态·{sub}] {txt}。"
    if c == "纠正":
        if sub == "指出问题":
            return (f"[纠正·指出问题] 上一条回答有个问题：{part.get('issue')}。用你自己的话（用户的口吻，不要照抄这句说明）指出来，要求改正。"
                    "pick 填 0。")
        return (f"[纠正·记错了] 你以为自己前面说过家里有{part.get('item')}（其实没说过），怪助手没用上{part.get('item')}。"
                "用一句话说出来（比如“我不是说了有…吗”）。")
    if c == "闲聊无关":
        return {"开场": "[闲聊无关·开场] 先打个招呼。", "无关": "[闲聊无关·无关] 问一个和做菜无关的问题（天气、写代码、讲笑话之类）。",
                "闲聊": "[闲聊无关·闲聊] 随口说一句和做饭有关的感受（比如今天好累、老是炒糊），不提具体问题也行。"}[sub]
    if c == "无解":
        return f"[无解] 说你对{part.get('allergen') or '某样东西'}过敏，并问「{part['dish']}」怎么做。"
    return f"[{c}]"


def history_text(turns, limit=3):
    out = []
    for t in turns[-limit:]:
        a = (t.get("answer") or "").replace("\n", " ")
        out.append(f"用户：{t['utterance']}\n助手：{a[:500]}{'…' if len(a) > 500 else ''}")
    return "\n".join(out) or "（还没开始）"


def check_labels(step, out, menu):
    want = {p["cls"] for p in step["parts"]}
    got = {l.get("intent") for l in out.get("labels") or []}
    if not (out.get("utterance") or "").strip():
        return "话是空的"
    if not want <= got:
        return f"标签的类别应该包含 {'、'.join(sorted(want))}，你给的是 {'、'.join(sorted(x for x in got if x))}"
    for l in out.get("labels") or []:
        if l.get("intent") == "选择" and not (1 <= int(l.get("pick") or 0) <= max(1, len(menu))):
            return f"pick 要在 1～{max(1, len(menu))} 之间"
    want_pick = [p["pick_n"] for p in step["parts"] if p.get("pick_n")]
    if want_pick and not any(l.get("intent") == "选择" and int(l.get("pick") or 0) == want_pick[0] for l in out.get("labels") or []):
        return f"这一轮要选第 {want_pick[0]} 道，pick 填 {want_pick[0]}"
    return ""


def say(raw, ledger, bucket, model, setting, step, turns, menu):
    """返回 {"utterance", "labels", "label_ok", "model"}。不合要求时带着原因重说一次。"""
    s = setting
    know = [f"冰箱 / 手边有：{'、'.join(s.pantry + s.distract + s.hold)}"]
    if s.allergens or s.diets:
        know.append(f"过敏 / 忌口：{'、'.join(s.allergens + s.diets)}")
    for k, v in (("没有的厨具", s.lack_tool), ("人数", s.servings), ("口味", s.taste), ("时间", f"{s.time_min} 分钟" if s.time_min else "")):
        if v:
            know.append(f"{k}：{v}")
    task = "\n".join(describe(p, s, menu) for p in step["parts"])
    if len(step["parts"]) > 1:
        task = "这一轮把下面两件事放在同一句话里说：\n" + task
    user = (f"【你的情况】{'；'.join(know)}\n【风格】{'、'.join(s.style)}\n【之前的对话】\n{history_text(turns)}\n"
            f"【刚才列出的菜】{' '.join(f'{i}.{n}' for i, n in enumerate(menu, 1)) or '无'}\n【这一轮的任务】\n{task}")
    out = forced_tool(raw, model, SYSTEM, user, SAY_TOOL, ledger, bucket, max_tokens=400)
    why = check_labels(step, out, menu)
    if why:
        out = forced_tool(raw, model, SYSTEM, user + f"\n\n（上次的输出不合要求：{why}。请重新说。）", SAY_TOOL, ledger, bucket, max_tokens=400)
        why = check_labels(step, out, menu)
    return {"utterance": (out.get("utterance") or "").strip(), "labels": out.get("labels") or [], "label_ok": not why, "model": model}
