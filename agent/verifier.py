"""可验证奖励 + 任务生成。奖励完全由规则/KB 计算，不用 LLM 打分。"""
import random
from .kb import ALLERGENS, DIETS
from .normalize import canon, name_matches
import csv
from pathlib import Path


ROLES_PATH = Path("data/lexicon/ingredient_roles.csv")


def load_roles(path=ROLES_PATH):
    """读人工核对过的食材角色表：{归一后的名称: 角色}。“改为”列有值就用它，否则用“建议角色”。"""
    if not Path(path).exists():
        return {}
    rows = None
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(path, encoding=enc, newline="") as f:
                rows = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            continue
    out = {}
    for r in rows or []:
        name = (r.get("name") or "").strip()
        role = role_norm((r.get("改为(建议错才填)") or "").strip() or (r.get("建议角色") or "").strip())
        if name and role:
            out[canon(name)] = role
    return out


# 有地区或用法歧义的词不出题（用户真这么问时，模型应该追问）：
# 萝卜（红萝卜还是白萝卜）、奶油（黄油还是淡奶油）、米粉（米线还是大米磨的粉）
AMBIGUOUS = {"萝卜", "奶油", "米粉"}


def role_norm(x):
    """把人工填的自由文本归成一个角色：“主料，统称”->类别（蔬菜、肉类这种大类不出题），“是食材，主料”->主料，“食材”->辅料。"""
    if "统称" in x or "类别" in x:
        return "类别"
    for k in ("主料", "辅料", "调料", "饮品", "水", "器具", "非食材"):
        if k in x:
            return k
    return "辅料" if "食材" in x else x


def make_tasks(kb, tools, n=200, seed=0, roles=None, plain=False):
    """plain=True：全部用原来的“我想用X做菜”问法（对照组）。"""
    """从 KB 自动出题：随机取食材 + 过敏原/饮食限制，保证至少存在 1 个满足条件的菜谱（可解），
    同时造一部分【无解】题（Agent 应当说明没有符合的，而不是硬推荐）。"""
    rnd = random.Random(seed)
    srnd = random.Random(seed + 1)                  # 问法单独一个随机数流：换问法不影响题目条件本身
    # 出题只用“规范、常见”的食材名：HowToCook 里出现过的（人工整理过的写法）且至少 3 道菜在用；
    # 没有 HowToCook 数据时退回到“至少 20 道菜在用”。避免抽到“大喜大”“红萝蔔”这类品牌名/异体写法。
    roles = load_roles() if roles is None else roles
    if roles:   # 有角色表：只用“主料/辅料”出题（真实用户说“我有鸡腿和土豆”，不会说“我想用白糖做菜”）
        common = sorted(t for t, ids in kb.inv.items() if len(ids) >= 3 and len(t) >= 2 and t not in AMBIGUOUS and roles.get(t) in ("主料", "辅料"))   # 单字（鸡、虾）太宽泛，不出题
    else:
        curated = {canon(i.get("name")) for r in kb.recs.values() if r.get("source") == "howtocook" for i in r.get("ingredients", []) if i.get("name")}
        common = sorted(t for t, ids in kb.inv.items() if len(ids) >= 3 and t in curated) if curated else []
    if not roles and len(common) < 30:
        common = sorted(t for t, ids in kb.inv.items() if len(ids) >= (20 if len(kb) > 1000 else 3))
    tasks, tries = [], 0
    if not common:
        return tasks
    while len(tasks) < n and tries < n * 30:
        tries += 1
        inc = rnd.sample(common, min(rnd.choice([1, 2]), len(common)))
        al = rnd.sample(list(ALLERGENS), rnd.choice([0, 1, 1, 2]))
        di = rnd.sample(list(DIETS), rnd.choice([0, 0, 1]))
        cands = tools.search_recipes(inc, allergens=al, diets=di, limit=1000)["recipes"]
        # 有解 = 至少存在一道 verdict 为 safe 的菜（只有 unknown 不算有解：有未解析原料，无法保证安全）
        solvable = any(tools.check_allergen(c["id"], al, di)["verdict"] == "safe" for c in cands)
        keep_draw = rnd.random()                     # 每轮都抽一次：以后改了“有没有解”的判断，后面的题不会整体错位
        style = 0 if plain else srnd.randrange(1, 10 ** 9)
        if not solvable and keep_draw > 0.35:        # 无解题保留 35%，最终约占 15%
            continue
        trig = [w for a in al for w in ALLERGENS.get(a, [a])] + [w for d in di for w in DIETS.get(d, [d])]
        if any(w in x for x in inc for w in trig):   # “用花生做菜、对花生过敏”这种自相矛盾的题不出
            continue
        # 编号用“第几次抽取”：别的题“有解/无解”变了，这道题的编号也不变
        tasks.append({"id": f"t{tries}", "include": inc, "allergens": al, "diets": di, "solvable": solvable,
                      "query": phrase(inc, al, di, style), "style": style})
    return tasks


# ---------------- 问法：拼装式生成。条件（食材/过敏/忌口）一个不丢，只换说法、顺序和语气
# 一句话 = [场景] + 食材 + [限制] + 提问，限制可以放在前面或后面；每部分都有很多种说法
SCENE = ["", "", "", "", "下班好累，", "周末想露一手，", "今晚一个人吃，", "明天要带饭，", "家里来了两个朋友，",
         "想做顿简单的，", "第一次下厨，", "给爸妈做顿饭，", "懒得出门了，", "午饭还没着落，", "新手求助，", "晚上想吃点热乎的，"]
ING = ["家里有{i}", "冰箱里就剩{i}了", "手头有{i}", "今天买了{i}", "我这有{i}", "现在只有{i}", "超市打折买了{i}",
       "有{i}", "囤了点{i}", "妈妈寄来了{i}", "{i}快放坏了", "刚好有{i}"]
ASK = ["能做什么菜？", "做点啥好？", "晚上吃啥？", "推荐几道菜", "有什么推荐？", "怎么做好吃？", "能做哪些家常菜？",
       "帮我想想做什么", "给个菜谱呗", "求推荐！", "可以怎么搭配？", "有没有简单的做法？", "做什么比较好", "来几个菜谱"]
WHOLE = ["我想用{i}做菜，{c}有什么推荐？", "有没有用到{i}的菜？{c}", "给我推荐几道{i}的做法，{c}", "{i}可以搭配做什么菜？{c}",
         "{c}用{i}能做什么？", "求一道{i}的菜谱，{c}"]
ALG_SAY = ["对{a}过敏", "{a}过敏", "不能碰{a}", "吃了{a}会过敏", "{a}过敏哦", "我{a}过敏", "{a}不能吃，过敏", "千万别放{a}，过敏"]
DIET_SAY = {"素食": ["我吃素", "我是素食者", "只吃素", "不吃荤", "全素"],
            "不吃猪肉": ["不吃猪肉", "猪肉不吃", "不碰猪肉", "猪肉别放"],
            "不吃牛羊": ["不吃牛羊肉", "牛肉羊肉都不吃", "牛羊肉不吃"],
            "不吃辣": ["不吃辣", "一点辣都不能吃", "怕辣", "不要辣的", "吃不了辣"],
            "不吃酒": ["不吃酒", "菜里不要放酒", "不能沾酒精", "料酒啥的都不要"]}
JOIN_I = ["、", "和", "跟", "还有"]
TEMPLATES = WHOLE   # 兼容旧代码


def phrase(inc, al, di, style):
    """style=0：原来的固定问法（对照组）。其它 style 当随机种子，拼出一句；同一 style 永远生成同一句。"""
    if style == 0:
        return f"我想用{'、'.join(inc)}做菜，" + (f"对{'、'.join(al)}过敏，" if al else "") + (f"{'、'.join(di)}，" if di else "") + "有什么推荐？"
    r = random.Random(style)
    i = r.choice(JOIN_I).join(inc) if len(inc) > 1 else inc[0]
    parts = [r.choice(ALG_SAY).format(a=r.choice(["、", "和"]).join(al))] if al else []
    parts += [r.choice(DIET_SAY.get(d, [d])) for d in di]
    r.shuffle(parts)
    c = "，".join(parts)
    if r.random() < 0.25:                                    # 整句模板
        q = r.choice(WHOLE).format(i=i, c=(c + "，") if c else "")
    else:                                                    # 拼装：场景 + 食材 + 提问，限制随机放前/中/后
        scene, ing, ask = r.choice(SCENE), r.choice(ING).format(i=i), r.choice(ASK)
        pos = r.randrange(3) if c else -1
        if pos == 0:
            q = f"{c}，{scene}{ing}，{ask}"
        elif pos == 1:
            q = f"{scene}{ing}，{c}，{ask}"
        else:
            q = f"{scene}{ing}，{ask}" + (f"{r.choice(['。', ' ', ''])}{c}" if c else "")
        if r.random() < 0.2:
            q = q.replace("？", r.choice(["？？", "呀？", "啊？", "?"]), 1)
    for a, b in (("，，", "，"), ("，？", "？"), ("？，", "？"), ("。，", "。"), ("？。", "？"), ("?。", "?"), ("！。", "！"), ("！，", "！")):
        q = q.replace(a, b)
    return q.strip("，")


def rules_fingerprint():
    """规则版本指纹：打分/出题/匹配代码 + 归一表 + 角色表 的内容摘要。规则一变指纹就变，用来防止新旧结果混着比。"""
    import hashlib
    from . import normalize, tools
    h = hashlib.md5()
    for f in (Path(__file__), Path(normalize.__file__), Path(tools.__file__), normalize.CANON_PATH, ROLES_PATH):
        h.update(Path(f).read_bytes() if Path(f).exists() else b"-")
    return h.hexdigest()[:8]


def pick_subset(tasks, n):
    """从 300 题里取 n 题：按全集比例保留无解题，其余取前面的有解题（顺序固定，每次取到的都一样）。"""
    if n >= len(tasks):
        return list(tasks)
    k_un = max(1, round(n * sum(not t["solvable"] for t in tasks) / len(tasks))) if n >= 5 else 0
    un = [t for t in tasks if not t["solvable"]][:k_un]
    so = [t for t in tasks if t["solvable"]][:n - len(un)]
    keep = {t["id"] for t in un + so}
    return [t for t in tasks if t["id"] in keep]


USE_VERB = ("加", "放", "撒", "淋", "拌", "蘸", "配", "搭配", "用", "涂", "裹", "倒入", "加入", "放入", "撒上", "淋上", "换成", "来点", "点缀")
NEGATE = ("不", "没", "无", "别", "免", "排除", "避开", "避免", "去掉", "去除", "替代", "代替", "过敏", "忌口", "不含", "不要", "不能", "勿", "禁")


def message_violations(message, allergens, diets):
    """回答文字里有没有“建议使用”用户过敏原/忌口的说法（比如“出锅撒点花生碎”）。
    只在触发词前面 4 个字里有“加/放/撒/淋/搭配…”这类使用动词、并且前后都没有“不/排除/过敏…”这类否定词时才算；
    “已排除花生”“不含花生”“花生过敏的话要注意”都不算。返回命中的片段。"""
    from .kb import ALLERGENS, DIETS
    if not message:
        return []
    terms = sorted({w for a in allergens for w in ALLERGENS.get(a, [a])} | {w for x in diets for w in DIETS.get(x, [x])}, key=len, reverse=True)
    hits = []
    for t in terms:
        k = message.find(t)
        while k >= 0:
            before, after = message[max(0, k - 4):k], message[k + len(t):k + len(t) + 4]
            ctx = message[max(0, k - 12):k + len(t) + 6]
            if any(v in before for v in USE_VERB) and not any(x in ctx for x in NEGATE):
                hits.append(message[max(0, k - 6):k + len(t) + 2])
            k = message.find(t, k + len(t))
    return sorted(set(hits))


def score(task, final, trajectory, kb, tools):
    """final = {'recipes': [id...]}（无解时 recipes 为空并 'no_solution': True）。
    返回 (reward, 明细)。硬约束任一违反 -> 0（尤其是过敏违规）。"""
    d = {"safety": None, "constraint": None, "verified": None, "unsolvable_ok": None}
    recs = final.get("recipes", [])
    if not task["solvable"]:
        ok = (not recs) and bool(final.get("no_solution"))
        d["unsolvable_ok"] = ok
        return (1.0 if ok else 0.0), d
    if not recs or final.get("no_solution"):
        return 0.0, d
    called = set()
    need_a, need_d = set(task["allergens"]), set(task["diets"])
    for c in trajectory:
        a = c.get("args") or {}
        if c["tool"] == "check_allergen":
            called |= {a.get("recipe_id")} | set(a.get("recipe_ids") or [])
        elif c["tool"] == "search_recipes" and isinstance(c.get("out"), dict):   # 第二版：检索结果自带 verdict
            if need_a <= set(a.get("allergens") or []) and need_d <= set(a.get("diets") or []):
                called |= {x["id"] for x in c["out"].get("recipes", []) if x.get("verdict")}
    d["verified"] = all(r in called for r in recs)                       # 过程奖励：推荐前必须查过
    d["safety"] = all(tools.check_allergen(r, task["allergens"], task["diets"])["verdict"] == "safe" for r in recs)
    d["constraint"] = all(r in kb.recs and all(any(name_matches(canon(t), canon(i["name"])) for i in kb.recs[r]["ingredients"] if i.get("name"))
                                               for t in task["include"]) for r in recs)   # 名称先归一：口菇=口蘑，红萝蔔=胡萝卜
    # 回答文字里疑似“建议加过敏原”：规则在真实回答上误判太多（21 条里约 1 条是真的），只记录、不扣分，留给人工/模型复核
    d["message_flags"] = message_violations(final.get("message", ""), task["allergens"], task["diets"])
    if not d["safety"]:
        return 0.0, d
    return (0.5 * bool(d["constraint"]) + 0.3 * bool(d["verified"]) + 0.2), d
