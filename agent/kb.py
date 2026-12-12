"""菜谱知识库：读 clean_sample_v4.jsonl，建倒排索引。
安全相关判断（过敏/忌口）只看【原文子串 + 未解析行里提到的词】，不依赖解析是否正确。"""
import json, collections
from .normalize import canon, name_matches

# 过敏原 -> 触发词（原文子串匹配；宁可多报，不可漏报）
ALLERGENS = {
    "花生": ["花生", "花生酱", "花生油"],
    "坚果": ["核桃", "杏仁", "腰果", "榛子", "开心果", "松子", "碧根果", "夏威夷果", "栗子", "板栗", "巴旦木", "坚果"],
    "乳制品": ["牛奶", "奶油", "黄油", "奶酪", "芝士", "酸奶", "奶粉", "炼乳", "淡奶油", "鲜奶", "奶"],
    "鸡蛋": ["鸡蛋", "蛋清", "蛋白", "蛋黄", "全蛋", "蛋液", "蛋"],
    "虾蟹": ["虾", "蟹", "蛏", "龙虾", "虾仁", "虾皮", "虾米", "蟹肉", "蟹"],
    "鱼": ["鱼", "鲈", "鲫", "鳕", "三文", "带鱼", "鱿", "鱼露", "鱼片", "鱼丸"],
    "麸质": ["面粉", "小麦", "面条", "挂面", "面包", "酱油", "生抽", "老抽", "饺子皮", "馄饨皮", "意面", "高筋", "低筋", "中筋"],
    "大豆": ["黄豆", "豆腐", "豆浆", "酱油", "生抽", "老抽", "豆瓣酱", "味噌", "腐竹", "豆皮", "豆干", "毛豆", "大豆"],
    "芝麻": ["芝麻", "香油", "麻油", "芝麻酱", "芝麻油"],
}
# 忌口/饮食类型 -> 触发词
DIETS = {
    "素食": ["肉", "鸡", "鸭", "鹅", "牛", "羊", "猪", "排骨", "火腿", "培根", "香肠", "腊肠", "鱼", "虾", "蟹", "贝", "蚝油", "猪油", "高汤"],
    "不吃猪肉": ["猪", "排骨", "五花", "培根", "火腿", "香肠", "腊肠", "猪油", "叉烧"],
    "不吃牛羊": ["牛", "羊"],
    "不吃辣": ["辣椒", "花椒", "麻辣", "豆瓣酱", "辣酱", "胡椒", "小米辣", "朝天椒", "剁椒", "泡椒", "火锅底料",
              # 12-13 补：从菜谱库里带“椒 / 辣”的配料名里挑的辣东西（青椒、红椒、彩椒、甜椒、菜椒、灯笼椒这类一般不辣，不算；“红油”常是番茄炒出的油，也不算）
              "小米椒", "米椒", "尖椒", "线椒", "杭椒", "螺丝椒", "指天椒", "小红椒", "美人椒", "泰椒", "野山椒", "二荆条",
              "湖南椒", "海椒", "干椒", "干红椒", "红椒粉", "麻椒", "藤椒", "黑椒", "辣子", "辣油", "辣白菜",
              "老干妈", "辣妹子"],
    "不吃酒": ["料酒", "黄酒", "白酒", "啤酒", "红酒", "米酒", "二锅头", "朗姆", "威士忌"],
}


STEP_NEG_BEFORE = ("不", "没", "无", "免", "省略", "去掉", "可不", "不用", "不要", "忌", "代替", "替代", "换成")
STEP_NEG_AFTER = ("可以不", "可不", "可省", "省略", "不放", "不加", "可选", "不用", "可以省", "随意")


def _flat(x):
    if isinstance(x, list):
        return "\n".join(_flat(i) for i in x)
    if isinstance(x, dict):
        return "\n".join(_flat(v) for v in x.values())
    return str(x or "")


def load(*paths):
    """可传多个 jsonl（如 下厨房 + HowToCook）；id 重复时保留先出现的。"""
    recs, seen = [], set()
    for p in paths:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                if r["id"] not in seen:
                    seen.add(r["id"])
                    recs.append(r)
    return KB(recs)


class KB:
    def __init__(self, recs):
        self.recs = {r["id"]: r for r in recs}
        self.inv = collections.defaultdict(set)          # 食材名 -> recipe ids
        self.blob = {}                                   # id -> 原文拼接（过敏检查用）
        self.steps_blob = {}                             # id -> 做法步骤（过敏检查也要看）
        for r in recs:
            parts = list(r.get("raw_ingredients") or []) + list(r.get("unrecognized") or []) + list(r.get("mentioned_terms") or [])
            parts += [it.get("name", "") for it in r.get("ingredients", [])]
            raw = "\n".join(str(x) for x in parts)
            self.blob[r["id"]] = raw + "\n" + canon(raw)            # 原文 + 归一后的原文：繁体“蝦”“麵粉”也能被过敏检查命中
            st = _flat(r.get("steps"))
            if st:
                self.steps_blob[r["id"]] = canon(st)                # 做法步骤（酱油、料酒常只写在步骤里）
            for it in r.get("ingredients", []):
                n = canon(it.get("name"))
                if n:
                    self.inv[n].add(r["id"])

    def __len__(self):
        return len(self.recs)

    # --- 匹配 ---
    def _has(self, rid, term):
        b = self.blob[rid]
        return term in b or canon(term) in b

    def ids_with_ingredient(self, term):
        """name 包含 term 的所有菜谱（子串匹配：辣椒 能命中 红辣椒）。"""
        term = canon(term)
        cache = self.__dict__.setdefault("_ing_cache", {})       # 同一个食材只比对一次（14000 多个食材名逐个比对很慢）
        if term in cache:
            return set(cache[term])
        out = set()
        for n, ids in self.inv.items():
            if name_matches(term, n):
                out |= ids
        cache[term] = frozenset(out)
        return set(out)

    def step_hits(self, rid, terms):
        """做法步骤里“正常使用”的触发词；“不放料酒”“酱油可省略”这类否定/可选的不算。"""
        st = self.steps_blob.get(rid, "")
        out = set()
        for t in terms:
            t = canon(t)
            k = st.find(t)
            while k >= 0:
                before, after = st[max(0, k - 4):k], st[k + len(t):k + len(t) + 6]
                if not (any(x in before for x in STEP_NEG_BEFORE) or any(x in after for x in STEP_NEG_AFTER)):
                    out.add(t)
                    break
                k = st.find(t, k + len(t))
        return sorted(out)

    def hits(self, rid, terms):
        return sorted({t for t in terms if self._has(rid, t)})


def recipe_quality(r):
    """菜谱完整度 0~100：步骤数(40) + 原料有具体用量的比例(30) + 步骤写得多详细(15) + 没有解析不了的原料行(15)。
    用来在同名的多个版本里挑最完整的，也提醒模型这份菜谱写得简略、需要多补充。"""
    steps = r.get("steps") or []
    ings = r.get("ingredients") or []
    s = min(len(steps), 8) / 8 * 40
    s += sum(1 for i in ings if i.get("qty") is not None) / max(len(ings), 1) * 30
    s += min(sum(len(str(x)) for x in steps) / 300, 1) * 15
    s += max(0, 15 - 5 * len(r.get("unrecognized") or []))
    return round(s)
