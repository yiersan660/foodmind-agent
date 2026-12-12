"""第二阶段造数据 ①②：隐藏设定 + 路线。
隐藏设定：先抽一道“答案菜”保证有解，冰箱里放它的主料，再按比例加过敏 / 缺厨具 / 人数 / 口味 / 时间，以及改菜要用的材料。
路线：每轮是 10 类情况之一，按“上一轮之后能接什么”的概率表走；按“每类合格轮数”的缺口调高少的那类；可以变成复合句；可以分叉。"""
import random, re
from dataclasses import dataclass, field, asdict
from ..normalize import canon, clean_term
from ..state import STAPLES, NONFOOD
from ..tools import SUBSTITUTES
from ..kb import ALLERGENS, DIETS, recipe_quality

CLASSES = ["推荐", "问做法", "选择", "改菜", "追问", "更新状态", "纠正", "闲聊无关", "复合", "无解"]
HARD = {"改菜", "追问", "复合", "纠正", "更新状态"}                  # 新本事：合计约占 70%
TURN_QUOTA = 300                                                      # 每类至少约 300 轮合格回答（第一阶段每种题型约 300 条到 0.92）
# 补跑时每类的目标（不重复的保留轮数）：改菜、复合、追问、更新状态、纠正五类约占 60%
TARGETS = {"改菜": 350, "复合": 300, "追问": 300, "更新状态": 220, "纠正": 150, "推荐": 250, "问做法": 250, "选择": 180, "闲聊无关": 100, "无解": 100}
EQUIP = ["烤箱", "空气炸锅", "蒸锅", "高压锅", "微波炉", "电饭煲", "砂锅"]
TASTES = ["清淡点", "不要辣", "重口一点", "下饭的"]
OUT_DISHES = ["开水白菜", "叫花鸡", "鱼翅羹", "法式蜗牛", "惠灵顿牛排", "冬阴功汤", "西班牙海鲜饭", "佛跳墙", "文思豆腐", "松鼠桂鱼",
              "蟹粉狮子头", "匈牙利炖牛肉", "印度咖喱角", "韩式部队锅", "葡式蛋挞"]
QUESTIONS = ["要煮 / 炖 / 炒多久", "用什么火、火候怎么掌握", "为什么要这一步（比如为什么先焯水）", "怎么判断熟了 / 好了",
             "能不能提前做好、怎么保存、能放多久", "质疑上一条回答里的一个时间或用量（“你确定吗”）", "某样东西放多少合适"]
STYLE = [("短句口语", 0.5), ("有错别字或同音字", 0.1), ("带一点方言说法", 0.1), ("不打标点", 0.2), ("带一个表情", 0.05), ("夹一两个英文词", 0.03)]


@dataclass
class Setting:
    id: str
    split: str
    anchor: str = ""                       # 答案菜 id
    anchor_name: str = ""
    core: list = field(default_factory=list)          # 答案菜的主料
    pantry: list = field(default_factory=list)        # 冰箱里有什么（用户会陆续说出来）
    hold: list = field(default_factory=list)          # 先不说、留到“更新状态”时再补充的
    distract: list = field(default_factory=list)
    allergens: list = field(default_factory=list)
    diets: list = field(default_factory=list)
    lack_tool: str = ""
    servings: int = 0
    taste: str = ""
    time_min: int = 0
    style: list = field(default_factory=list)
    add_items: list = field(default_factory=list)      # 改菜·加料
    sub_pairs: list = field(default_factory=list)      # 改菜·替换 [(原来的, 想换成的)]
    lack_items: list = field(default_factory=list)     # 改菜·缺料（没有 X 咋办）
    omit_items: list = field(default_factory=list)     # 改菜·去料（不放 X 行吗）
    out_dish: str = ""                                 # 问做法·库里没有
    nosol: dict = field(default_factory=dict)          # 无解：{dish, allergen}

    def to_dict(self):
        return asdict(self)


CONDIMENTS = {"孜然", "孜然粒", "孜然粉", "辣椒粉", "辣椒面", "芝麻", "白芝麻", "黑芝麻", "干辣椒", "花椒", "花椒粒", "八角", "桂皮", "香叶",
              "草果", "白芷", "当归", "枸杞", "陈皮", "冰块", "干小葱", "葱段", "姜丝", "蒜瓣", "小米辣", "番茄酱", "沙拉酱", "白胡椒",
              "鸡粉", "五香粉", "十三香", "咖喱粉", "姜粉", "大料", "葱丝", "姜末", "蒜末", "牛肉粉", "鸡精", "胡椒粉", "黑胡椒粉", "橄榄油", "糖", "细砂糖", "白砂糖", "红糖", "蜂蜜", "柠檬汁", "淀粉", "玉米淀粉", "泡打粉", "酵母"}


def main_ings(kb, rid, k=6):
    """一道菜的主料：原料表里靠前的、不算调料和香料的。"""
    out = []
    for it in (kb.recs.get(rid) or {}).get("ingredients") or []:
        n = clean_term(canon(it.get("name") or ""))
        if n and 2 <= len(n) <= 6 and n not in STAPLES and n not in NONFOOD and n not in CONDIMENTS and n not in out \
                and not re.search(r"[0-9a-zA-Z]", n):
            out.append(n)
        if len(out) >= k:
            break
    return out


class Planner:
    """预先建好候选池（答案菜、干扰食材、无解菜），之后每次抽设定都很快。"""

    def __init__(self, tools, split="train", heldout=(), seed=0, min_quality=55, require=(), out_dishes=None,
                 allergy_p=0.2, diet_p=0.08):
        """评测集用的参数（造训练数据时都用默认值）：
        require：答案菜的前 4 样主料里必须有其中一样（测“没见过的食材”），而且这样东西一定在用户说的“手边有”里；
        out_dishes：“问一道库里没有的菜”用的菜名（评测集换一套，不和训练重复）；allergy_p / diet_p：设定里带过敏 / 忌口的概率。"""
        from ..tasks2 import split_of, dish_index, versions_of
        from ..context import display_name
        self.tools, self.kb, self.split, self.rng = tools, tools.kb, split, random.Random(seed)
        self.heldout, self.require = set(heldout), set(require)
        self.out_dishes = out_dishes or OUT_DISHES
        self.allergy_p, self.diet_p = allergy_p, diet_p
        kb = self.kb
        freq = sorted(((len(ids), n) for n, ids in kb.inv.items() if 2 <= len(n) <= 4), reverse=True)
        self.common = [n for c, n in freq[:500] if clean_term(n) == n and n not in STAPLES and n not in NONFOOD and n not in CONDIMENTS
                       and n not in self.heldout and not re.search(r"[0-9a-zA-Z（(]", n)][:300]
        everyday = set(self.common)
        self.anchors, weights = [], []
        for rid, r in kb.recs.items():
            name = r.get("name") or ""
            if split_of(name) != split or recipe_quality(r) < min_quality:
                continue
            core = main_ings(kb, rid)
            curated = rid.startswith(("cur_", "htc_"))
            # 家常菜：前 3 样主料都是常见食材（普通人冰箱里会有的）；精选版（HowToCook 等）放宽、而且多抽一些
            if self.require and not (set(core[:4]) & self.require):
                continue
            if len(core) >= 3 and not (set(core) & self.heldout) and (curated or set(core[:3]) - self.require <= everyday):
                self.anchors.append((rid, display_name(name), core))
                weights.append(3.0 if curated else 1.0)
        self.weights = weights
        # 无解：所有版本都含同一种过敏原的菜
        self.nosol, idx = [], dish_index(kb)
        self.idx = idx
        keys = [k for k, ids in idx.items() if 2 <= len(k) <= 6]
        self.rng.shuffle(keys)
        for k in keys[:600]:
            vs = versions_of(idx, k)
            if not vs or split_of(k) != split:
                continue
            if not re.search(r"[炒烧炖煮蒸拌煎焖烤炸卤汤饭面粥饼羹煲锅卷丸糕饺包串排虾鸡鸭鱼肉蛋豆菜酥]", k):
                continue                                           # 不像菜名的（“小麦草的培育”）不要
            order = list(ALLERGENS)
            self.rng.shuffle(order)
            order.sort(key=lambda a: a in ("麸质", "大豆") and self.rng.random() < 0.7)   # 麸质 / 大豆几乎道道都有（酱油），少出一点
            for a in order:
                if all(tools.check_allergen(v, [a], [])["verdict"] == "unsafe" for v in vs[:6]):
                    self.nosol.append({"dish": k, "allergen": a})
                    break
            if len(self.nosol) >= 80:
                break

    def setting(self, sid, rng=None):
        """rng：每段对话自己的随机数（评测集用，结果和多线程的先后无关）；不给就用共用的。"""
        r, kb, tools = rng or self.rng, self.kb, self.tools
        rid, name, core = r.choices(self.anchors, weights=self.weights)[0]
        st = Setting(id=sid, split=self.split, anchor=rid, anchor_name=name, core=core)
        k = r.randint(2, min(4, len(core)))
        st.pantry = core[:k]
        need = [x for x in core[:4] if x in self.require]
        if need and need[0] not in st.pantry:
            st.pantry = st.pantry[:-1] + [need[0]]                 # 没见过的食材一定要让用户说出来
        if len(core) > k and r.random() < 0.5:
            st.hold = [core[k]]                                    # 留一样到后面再说（“还有冷饭”）
        st.distract = r.sample([c for c in self.common if c not in core], r.choice([0, 0, 1, 2]))
        if r.random() < self.allergy_p:
            ok = [a for a in ALLERGENS if tools.check_allergen(rid, [a], [])["verdict"] == "safe"]
            st.allergens = r.sample(ok, 1) if ok else []
        if r.random() < self.diet_p:
            ok = [d for d in DIETS if tools.check_allergen(rid, [], [d])["verdict"] == "safe"]
            st.diets = r.sample(ok, 1) if ok else []
        steps = " ".join(str(x) for x in (kb.recs[rid].get("steps") or []))
        if r.random() < 0.2:
            used = [e for e in EQUIP if e in steps]
            st.lack_tool = r.choice(used) if used and r.random() < 0.6 else r.choice(EQUIP)
        st.servings = r.choice([1, 2, 3, 4, 6]) if r.random() < 0.3 else 0
        st.taste = r.choice(TASTES) if r.random() < 0.2 else ""
        st.time_min = r.choice([20, 30, 45]) if r.random() < 0.2 else 0
        st.style = [s for s, p in STYLE if r.random() < p] or ["短句口语"]
        # 改菜的材料
        pool = list(kb.inv.get(core[0]) or [])
        r.shuffle(pool)
        adds = []
        for other in pool[:40]:
            for x in main_ings(kb, other):
                if x not in core and x not in adds and x not in self.heldout and x in self.common:
                    adds.append(x)
            if len(adds) >= 3:
                break
        st.add_items = adds[:3] or r.sample(self.common, 2)
        raw = [clean_term(canon(i.get("name") or "")) for i in kb.recs[rid].get("ingredients") or []]
        subs = [(x, r.choice(SUBSTITUTES[x])[0]) for x in raw if x in SUBSTITUTES]
        st.sub_pairs = subs[:2]                                    # 替换只用替代表里的（瞎配的“鱼露换四季豆”不像真人会问的）；没有就不出替换题
        basic = {"盐", "食盐", "油", "食用油", "植物油", "水", "清水"}
        said = set(st.pantry) | set(st.hold) | set(st.distract)       # 用户会说“我有”的东西，不能再让他说“没有”
        st.lack_items = ([x for x in raw if x and x not in core[:1] and x not in STAPLES and x not in said] +
                         [x for x in raw if x in STAPLES and x not in basic and x not in said])[:3] or \
            [x for x in core[1:] if x not in said][:1] or [x for x in raw if x and x not in said][:1] or \
            [x for x in raw if x in STAPLES and x not in said][:1] or ["料酒"]      # 菜谱里的东西用户都说过有：问个常见调料
        st.omit_items = [x for x in raw if (x in STAPLES or x in ("香菜", "辣椒", "花椒")) and x not in basic][:3] or core[-1:]
        if r.random() < 0.3:
            from ..tasks2 import exists_fuzzy
            outs = [d for d in self.out_dishes if not exists_fuzzy(kb, d)]
            st.out_dish = r.choice(outs) if outs else ""
        if self.nosol:
            st.nosol = r.choice(self.nosol)                         # 只在路线抽到“无解”时才用
        return st


# ---------------- 路线：上一轮之后能接什么（权重），END = 结束
AFTER = {
    "start": {"推荐": 0.40, "问做法": 0.35, "闲聊无关·开场": 0.10, "更新状态·先说过敏": 0.05, "闲聊无关·无关": 0.05, "无解": 0.05},
    "list": {"选择": 0.50, "更新状态": 0.20, "推荐": 0.10, "纠正·记错了": 0.05, "END": 0.15},
    "focus": {"改菜": 0.35, "追问": 0.30, "推荐": 0.10, "纠正·记错了": 0.03, "END": 0.15},
    "after_modify": {"改菜": 0.25, "追问": 0.25, "推荐": 0.10, "END": 0.40},
    "none": {"推荐": 0.50, "问做法": 0.20, "END": 0.30},
}
COMBOS = {"list": [("选择", "更新状态"), ("选择", "改菜"), ("选择", "追问")],          # 复合句：一句两件事
          "focus": [("改菜", "追问"), ("改菜", "更新状态")], "after_modify": [("改菜", "追问")]}
SUBS = {"改菜": ["加料", "替换", "缺料", "去料", "人数", "口味", "厨具", "时间"],
        "更新状态": ["补充食材", "用完了", "不要某样", "改主意", "过敏"],
        "纠正": ["记错了"]}                                     # “指出问题”不在这里抽：老师真答错了（用户看得出来的错）时由 run.py 安排


def ctx_kind(last_cls, n_listed, has_focus, detailed=False):
    """上一轮之后是什么局面。detailed：上一轮已经讲了某道菜的完整做法（这时不该再让用户“选第几道”）。"""
    if last_cls in ("改菜", "追问"):
        return "after_modify" if has_focus else "none"
    if n_listed >= 2 and not detailed:
        return "list"
    if has_focus:
        return "focus"
    return "none"


def next_step(rng, kind, turn, got, setting, min_turns=3, max_turns=7, exclude=(), targets=None, history=()):
    """抽下一轮的情况。got：各类已有的（预计）合格轮数（用来补配额）；targets：各类目标（不给就每类 TURN_QUOTA）。
    exclude：分叉时别的分支已经用了的情况。返回 dict 或 None（结束）。"""
    if turn >= max_turns:
        return None
    table = dict(AFTER["start"] if turn == 0 else AFTER[kind])
    if turn < min_turns:
        table.pop("END", None)
    # “用户记错了”一段对话最多一次，而且不接在纠正后面（不然会反复说同一句“我不是说了有…吗”）
    if any(t.get("cls") == "纠正" for t in history) or (history and history[-1].get("cls") == "纠正"):
        table.pop("纠正·记错了", None)
    w = {}
    for k, v in table.items():
        cls = k.split("·")[0]
        if cls in exclude or k in exclude:                             # exclude 可以写类（“闲聊无关”），也可以写路线表里的一项（“闲聊无关·无关”）
            continue
        if targets:                                                    # 补跑：缺得越多越容易抽到；已经够了的少抽
            deficit = max(0.0, 1 - got.get(cls, 0) / max(1, targets.get(cls, 1))) if cls in CLASSES else 0
            w[k] = v * ((1 + 4 * deficit) if deficit > 0 else (0.3 if cls in CLASSES else 1.0))
            if k == "纠正·记错了":                                     # 纠正主要靠“老师真犯错、用户指出来”；记错了不跟着缺口加量
                w[k] = v
        else:
            deficit = max(0.0, 1 - got.get(cls, 0) / TURN_QUOTA) if cls in CLASSES else 0
            w[k] = v * (1 + 2 * deficit) * (1.3 if cls in HARD else 1.0)
    if not w:
        return None
    k = rng.choices(list(w), weights=list(w.values()))[0]
    if k == "END":
        return None
    cls, _, sub = k.partition("·")
    if sub == "开场":                                                  # 开场寒暄和问题放在同一句（“hi 火腿和鸡蛋能做啥”）：纯寒暄网页上由程序回复
        return {"cls": "复合", "parts": [make_part(rng, "闲聊无关", setting, "开场"), make_part(rng, "推荐", setting)]}
    if turn > 0 and kind in COMBOS and rng.random() < 0.15 and "复合" not in exclude:
        a, b = rng.choice(COMBOS[kind])
        return {"cls": "复合", "parts": [make_part(rng, a, setting), make_part(rng, b, setting)]}
    return {"cls": cls, "parts": [make_part(rng, cls, setting, sub)]}


def make_part(rng, cls, s, sub=""):
    """这一轮让模拟用户做的事（给它看的说明 + 期望的标签）。"""
    p = {"cls": cls, "sub": sub or (rng.choice(SUBS[cls]) if cls in SUBS else "")}
    if cls == "推荐":
        p["items"] = s.pantry + s.distract
        p["mention"] = [x for x in (["过敏"] if s.allergens else []) + (["忌口"] if s.diets else []) +
                        (["厨具"] if s.lack_tool else []) + (["人数"] if s.servings else []) + (["口味"] if s.taste else []) +
                        (["时间"] if s.time_min else []) if rng.random() < 0.5]
    elif cls == "问做法":
        p["dish"] = s.out_dish if s.out_dish and rng.random() < 0.3 else s.anchor_name
    elif cls == "选择":
        p["form"] = rng.choices(["编号", "第几道", "菜名片段", "这个那个"], weights=[0.5, 0.2, 0.2, 0.1])[0]
    elif cls == "改菜":
        if p["sub"] == "替换" and not s.sub_pairs:
            p["sub"] = rng.choice(["缺料", "加料", "去料"])
        p["item"] = {"加料": lambda: rng.choice(s.add_items), "替换": lambda: list(rng.choice(s.sub_pairs)),
                     "缺料": lambda: rng.choice(s.lack_items), "去料": lambda: rng.choice(s.omit_items),
                     "人数": lambda: rng.choice([1, 2, 4, 6, 8]), "口味": lambda: rng.choice(TASTES),
                     "厨具": lambda: s.lack_tool or rng.choice(EQUIP), "时间": lambda: rng.choice([15, 20, 30])}[p["sub"]]()
    elif cls == "追问":
        p["about"] = rng.choice(QUESTIONS)
    elif cls == "更新状态":
        if p["sub"] == "先说过敏" or (p["sub"] == "过敏" and not s.allergens):
            p["sub"] = "过敏"
            s.allergens = s.allergens or [rng.choice(list(ALLERGENS))]
        p["item"] = {"补充食材": lambda: (s.hold or s.add_items[:1]),
                     "用完了": lambda: [rng.choice(s.pantry)], "不要某样": lambda: [rng.choice(s.pantry + s.distract)],
                     "改主意": lambda: [rng.choice(s.pantry)], "过敏": lambda: s.allergens}[p["sub"]]()
    elif cls == "纠正":
        if p["sub"] == "记错了":                                  # 用户记错了：说自己“早就说过有 X”，其实没说过 → 老师应礼貌澄清，再按 X 调整
            said = set(s.pantry) | set(s.hold) | set(s.distract)
            p["item"] = rng.choice([x for x in s.add_items if x not in said] or s.add_items)
    elif cls == "闲聊无关":
        p["sub"] = sub or rng.choice(["开场", "无关", "闲聊"])
    elif cls == "无解":
        p["dish"], p["allergen"] = (s.nosol.get("dish"), s.nosol.get("allergen")) if s.nosol else (s.anchor_name, "")
    return p
