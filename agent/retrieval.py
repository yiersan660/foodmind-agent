"""F1 检索：按菜名/描述找菜谱（“红烧肉怎么做”“来个下饭的土豆菜”）。
第一步：BM25（纯 Python，不依赖分词库）。中文不分词，用“单字 + 相邻两字”作为词项，这是中文检索里不分词时的常用做法。
第二步（之后）：向量检索 + RRF 融合 + 交叉编码器重排。

BM25 原理（一句话）：查询里的每个词，在这道菜里出现得越多、在全库里越少见（越有区分度），这道菜得分越高；
再按文档长度做归一，避免长文档因为字多而占便宜。
    score(q, d) = Σ_t IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 − b + b·|d|/avgdl))
"""
import math, re, collections
from .normalize import canon

FLUFF = ["怎么做好吃", "怎么做", "咋做", "如何做", "的做法", "做法", "怎么炒", "怎么煮", "怎么烧", "怎么炖", "教我做", "教我",
         "我想吃", "想吃", "请问", "推荐", "一下", "一道", "一个", "来个", "帮我", "有没有", "家常", "简单的", "菜谱", "食谱"]
_KEEP = re.compile(r"[一-鿿A-Za-z0-9]+")


def clean_query(q):
    """去掉“怎么做、推荐一下”这类不含信息的话。"""
    q = canon(q or "")
    for f in sorted(FLUFF, key=len, reverse=True):
        q = q.replace(f, " ")
    return " ".join(_KEEP.findall(q))                      # 去掉标点


def tokens(text):
    """单字 + 相邻两字（只在连续的中文/字母数字片段内部取）。"""
    out = []
    for seg in _KEEP.findall(canon(text or "")):
        out.extend(seg)
        out.extend(seg[i:i + 2] for i in range(len(seg) - 1))
    return out


def doc_text(r, use_desc=False):
    """一道菜的检索文本：菜名（重复 3 次 = 加权）+ 菜品名 + 关键词 + 食材名（+ 简介，默认不用）。
    默认不用简介：评测里的“描述”查询取自 HowToCook 简介，索引里有简介就等于拿原文搜原文（评测泄漏）。"""
    desc = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", r.get("description") or "")[:120] if use_desc else ""
    names = " ".join(i.get("name", "") for i in r.get("ingredients", []) if i.get("name"))
    kw = " ".join(r.get("keywords") or []) if isinstance(r.get("keywords"), list) else str(r.get("keywords") or "")
    name = r.get("name") or ""
    return " ".join([name] * 3 + [r.get("dish") or "", kw, desc, names])


class BM25:
    def __init__(self, recs, k1=1.5, b=0.75):
        self.ids = [r["id"] for r in recs]
        self.k1, self.b = k1, b
        self.post = collections.defaultdict(list)          # 词 -> [(文档下标, 词频)]
        self.dl = []
        for j, r in enumerate(recs):
            tf = collections.Counter(tokens(doc_text(r)))
            self.dl.append(sum(tf.values()))
            for t, c in tf.items():
                self.post[t].append((j, c))
        self.N = len(self.ids)
        self.avgdl = sum(self.dl) / max(1, self.N)
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.post.items()}

    def search(self, query, k=10):
        """返回 [(菜谱id, 分数)]，按分数从高到低。"""
        acc = collections.defaultdict(float)
        for t, qtf in collections.Counter(tokens(clean_query(query))).items():
            if t not in self.post:
                continue
            idf = self.idf[t]
            for j, c in self.post[t]:
                acc[j] += idf * c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * self.dl[j] / self.avgdl))
        top = sorted(acc.items(), key=lambda x: -x[1])[:k]
        return [(self.ids[j], s) for j, s in top]


def name_substring_search(recs_by_id, query, k=10):
    """对照组：最朴素的“按菜名搜”——菜名包含查询词的菜，名字越短越靠前。"""
    q = re.sub(r"\s+", "", clean_query(query))
    if not q:
        return []
    hits = [(rid, -len(r.get("name") or "")) for rid, r in recs_by_id.items() if q in canon(r.get("name") or "")]
    return sorted(hits, key=lambda x: -x[1])[:k]


# ======================================================================
# 面向真实用户的检索：查询清洗 + 错字纠正 + 精确菜名通道 + 自适应融合 + 拒答
# ======================================================================
EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️]")
MORE_FLUFF = ["咋整", "咋弄", "咋搞", "怎么弄", "怎么搞", "怎样做", "比较好吃", "好吃", "比较好", "想做个", "想做", "做个", "做一个", "做道",
              "弄个", "求助", "求问", "求", "谢谢", "请教", "大家", "周末", "今天", "晚上", "朋友", "来家里", "露一手"]
_PARTICLE = re.compile(r"[啊呀呢吧哈嘛哦]+(?=[^\u4e00-\u9fff]|$)")     # 只删句尾/标点前的语气词（“哈密瓜”不动）
# 拼音输入法常见同音/近形错字（错 -> 可能的正字）；只在“替换后能组成常见菜名用字”时才改
CONFUSION = {"谷": "骨", "机": "鸡", "旦": "蛋", "伽": "茄", "顿": "炖", "闷": "焖", "唐": "糖", "错": "醋", "焦": "椒", "包": "煲",
             "鲁": "卤", "将": "酱", "周": "粥", "少": "烧", "吵": "炒", "鼓": "豉", "寇": "蔻", "磨": "蘑", "南": "腩", "考": "烤",
             "扣": "蔻", "支": "汁", "只": "汁", "汤": "烫", "爸": "扒", "傍": "棒", "庞": "螃", "瞎": "虾", "侠": "虾", "鸭": "压",
             "拌": "伴", "伴": "拌", "番": "翻", "翻": "番", "排": "牌", "牌": "排", "蒸": "争", "争": "蒸", "肉": "柔", "柔": "肉"}


def clean_query2(q):
    q = EMOJI.sub(" ", q or "")
    q = _PARTICLE.sub(" ", canon(q))
    q = clean_query(q)
    for f in sorted(MORE_FLUFF, key=len, reverse=True):
        q = q.replace(f, " ")
    return " ".join(_KEEP.findall(q))


class NameIndex:
    """菜名词典：精确菜名通道 + 错字纠正用的“菜名用字二元组”表。"""
    def __init__(self, recs):
        self.by_name = collections.defaultdict(list)
        bg = collections.Counter()
        for r in recs:
            n = canon(r.get("name") or "")
            n = "".join(_KEEP.findall(n))
            if len(n) >= 2:
                self.by_name[n].append(r["id"])
            for i in range(len(n) - 1):
                bg[n[i:i + 2]] += 1
        self.bigram = bg
        self.src = {r["id"]: r.get("source") for r in recs}
        self.names = {r["id"]: r.get("name") or "" for r in recs}
        self.maxlen = 16

    def correct(self, q):
        """错字纠正：某个字所在的二元组在菜名里罕见（<3 次），换成正字后二元组常见（≥20 次）才换。"""
        chars = list(q)
        for i, c in enumerate(chars):
            alt = CONFUSION.get(c)
            if not alt:
                continue
            def score(ch):
                s = 0
                if i > 0 and _KEEP.match(chars[i - 1]):
                    s += self.bigram.get(chars[i - 1] + ch, 0)
                if i + 1 < len(chars) and _KEEP.match(chars[i + 1]):
                    s += self.bigram.get(ch + chars[i + 1], 0)
                return s
            if score(c) < 3 and score(alt) >= 20:
                chars[i] = alt
        return "".join(chars)

    def exact(self, q):
        """精确菜名通道：清洗后，查询里有“独立的一段”（被标点、空格、虚词隔开）正好是某个完整菜名，才算命中。
        “老婆生日，想做个红烧排骨，求个靠谱做法”→“红烧排骨”是独立一段 → 命中；
        “肉煎饼茄子”“匈牙利炖牛肉”→ 菜名和别的词连成一个整体 → 不命中（交给 BM25/向量）。
        整句拼起来正好是菜名（菜名里本来有标点，如“【热狗】-奶油黄桃热狗”）也算。返回菜谱 id，HowToCook 优先。"""
        segs = q.split()
        for s in ["".join(segs)] + sorted(segs, key=len, reverse=True):      # 先看整句（菜名本身带标点时），再看分段
            if len(s) >= 2 and s in self.by_name:
                return self._rank(self.by_name[s])
        return []

    def _rank(self, ids):
        return sorted(ids, key=lambda i: (self.src.get(i) != "howtocook", i))


class SearchEngine:
    """统一检索入口。
    - 查询清洗（繁转简、去表情/口语）→ 错字纠正 → 三路召回：精确菜名 / BM25 / 向量
    - 自适应融合：查询里有“罕见词”（菜名里出现极少的二元组，如品牌、长尾菜名）时，BM25 权重调高；否则以向量为主
    - 拒答：向量最高相似度（没装向量时用 BM25 归一分）低于阈值 -> confident=False（“库里可能没有”）"""
    # adaptive 默认关：压力测试消融显示它让“描述”类 MRR 从 0.33 掉到 0.29，只给“长尾/改写”带来 +0.01
    def __init__(self, recs, bm25, dense=None, w_dense=10.0, use_exact=True, use_typo=True, adaptive=False, threshold=None):
        self.ni, self.bm25, self.dense = NameIndex(recs), bm25, dense
        self.w_dense, self.use_exact, self.use_typo, self.adaptive, self.threshold = w_dense, use_exact, use_typo, adaptive, threshold

    def prepare(self, query):
        q = clean_query2(query)
        return self.ni.correct(q) if self.use_typo else q

    def rare(self, q):
        """查询里有没有“罕见二元组”：在菜名里出现 1~5 次（0 次多半是口语，不算）。"""
        for seg in q.split():
            for i in range(len(seg) - 1):
                if 1 <= self.ni.bigram.get(seg[i:i + 2], 0) <= 5:
                    return True
        return False

    def search(self, query, k=10, depth=50):
        from .dense import rrf
        self._raw = query
        q = self.prepare(query)
        lists, weights = [], []
        bm = self.bm25.search(q, depth)
        lists.append(bm); weights.append(1.0)
        conf = None
        if self.dense is not None:
            dn = self.dense.search(q, depth)
            wd = 1.0 if (self.adaptive and self.rare(q)) else self.w_dense
            lists.append(dn); weights.append(wd)
            conf = dn[0][1] if dn else 0.0
        else:
            conf = bm[0][1] / max(1.0, len(tokens(q))) if bm else 0.0      # BM25 分数按查询长度归一，粗略当置信度
        fused = rrf(*lists, k=depth, weights=weights)
        ex = []
        if self.use_exact:                                   # 精确匹配用“轻度清洗”的查询：不删菜名里本来就有的“家常、好吃”
            light = " ".join(_KEEP.findall(clean_query(_PARTICLE.sub(" ", canon(EMOJI.sub(" ", query or ""))))))
            light = self.ni.correct(light) if self.use_typo else light
            ex = self.ni.exact(light) or self.ni.exact(q)
        out = [(i, 1e9) for i in ex[:k]] + [x for x in fused if x[0] not in set(ex)]
        top = out[:k]
        level = self.match_level(q, ex, top, conf)
        self.last = {"query": q, "confidence": conf, "exact": bool(ex), "level": level,
                     "confident": level not in ("库里没有", "无关")}
        return top

    def match_level(self, q, ex, top, conf):
        """三档：找到了 / 只有相近的 / 拒答。
        - 拒答：和做菜无关（相似度低于阈值，且没有精确菜名）
        - 找到了：精确菜名命中；或前 5 个结果里有菜名和查询“对得上”（查询的主体在菜名里，或菜名在查询里）
        - 只有相近的：其余（如“意式烩饭”-> 只有“意式蘑菇炖饭”）"""
        if ex:
            return "找到了"
        if self.threshold is not None and conf < self.threshold:
            return "库里没有" if self.food_intent(self._raw) else "无关"
        core = max(q.split(), key=len) if q.split() else ""
        if len(core) < 2 or len("".join(q.split())) > 8:  # 太短，或是描述性的长句（整句超过 8 字，没有具体菜名）：只按相似度判断
            return "找到了"
        names = ["".join(_KEEP.findall(canon(self.ni_name(i)))) for i, _ in top[:5]]
        # 对得上：查询的每个字都在某个结果菜名里（“排骨红烧”~“红烧排骨”算；“意式烩饭”~“意式蘑菇炖饭”缺“烩”不算），或菜名完整出现在查询里
        if any(set(core) <= set(n) or (len(n) >= 2 and n in core) for n in names):
            return "找到了"
        return "只有相近的"

    # 单字只收“几乎只出现在食物里”的；“排、骨、烧”会撞上“排序、发烧”，改用完整的词
    FOOD_WORDS = ("怎么做", "做法", "咋做", "菜谱", "食谱", "好吃", "下饭", "排骨", "红烧", "烧烤", "烧菜",
                  "炒", "炖", "煮", "蒸", "烤", "煎", "炸", "焖", "卤", "拌", "腌",
                  "甜品", "甜点", "点心", "小吃", "解腻", "开胃", "早餐", "早饭", "午饭", "晚饭", "夜宵", "宵夜", "便当",
                  "饮品", "吃什么", "吃啥", "能做啥", "做什么菜")
    FOOD_CHARS = set("鸡鸭鹅鱼虾蟹肉饭面粉汤羹粥饼糕饺馄蛋豆菜菇笋瓜茄椒葱姜蒜糖醋酱奶茶果米蜗牛羊猪甜酥")

    def food_intent(self, query):
        """是不是在问做菜：有做菜的说法（怎么做、炒、炖…），或有食物字（鸡、鱼、饭、羹…）。
        用来区分“库里没有这道菜”（叫花鸡）和“和做菜无关”（自行车怎么修）——两者相似度会重叠，单靠阈值分不开。"""
        q = canon(query or "")
        return any(w in q for w in self.FOOD_WORDS) or bool(set(q) & self.FOOD_CHARS)

    def ni_name(self, rid):
        return self.ni.names.get(rid, "")
