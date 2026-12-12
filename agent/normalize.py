"""食材名归一：繁体 -> 简体（常见食材用字），同物异名 -> 统一名。
检索、过敏检查、打分都走同一个 canon()，保证“查得到的”和“判对的”是一套标准。
沙箱/本机没有 opencc，这里只收录菜谱里常见的繁体字；没收录的字原样保留。"""

_T2S_PAIRS = (
    "雞鸡 鴨鸭 鵝鹅 鴿鸽 鵪鹌 鶉鹑 豬猪 驢驴 馬马 魚鱼 蝦虾 蠔蚝 貝贝 蠣蛎 鱸鲈 鯽鲫 鱈鳕 鰻鳗 鯉鲤 鯛鲷 鮭鲑 鱔鳝 鯧鲳 "
    "鮑鲍 魷鱿 鯊鲨 鱘鲟 鮪鲔 鯖鲭 鱉鳖 龍龙 蟲虫 蠶蚕 麵面 麥麦 麩麸 醬酱 滷卤 鹵卤 湯汤 燉炖 燒烧 蔥葱 薑姜 葉叶 "
    "蘿萝 蔔卜 筍笋 漿浆 鹽盐 飯饭 餅饼 餃饺 餛馄 飩饨 饅馒 頭头 條条 雜杂 糧粮 穀谷 類类 檸柠 蘋苹 棗枣 蓮莲 "
    "黃黄 紅红 綠绿 藍蓝 鳳凤 腸肠 臘腊 燻熏 濕湿 蘆芦 蘭兰 堅坚 醃腌 鮮鲜 鍋锅 盤盘 塊块 顆颗 隻只 個个 兩两 "
    "絲丝 濃浓 蕎荞 鹹咸 澀涩 雲云 銀银 薺荠 莧苋 萵莴 蘇苏 葷荤 餡馅 糰团 團团 圓圆 點点 撈捞 燙烫 燜焖 熗炝 "
    "熱热 涼凉 凍冻 漬渍 鈴铃 藥药 參参 歸归 蔴麻 鬆松 軟软 適适 許许 邊边 長长 蓋盖 錢钱 煙烟 豐丰 勻匀 夠够 "
    "乾干 粵粤 臺台 檯台 髮发 縷缕 塗涂 餘余 鍾钟 灣湾 廣广 東东 門门 開开 關关 這这 們们 裡里 裏里 為为 與与 "
    "來来 會会 當当 對对 時时 種种 樣样 還还 後后 從从 號号 處处 際际 發发 經经 過过 現现 讓让 給给 說说 聽听"
)
T2S = {p[0]: p[1] for p in _T2S_PAIRS.split()}

# 同物异名（先繁转简再替换；长的先替换）
SYNONYMS = {
    "口菇": "口蘑", "红萝卜": "胡萝卜", "红萝蔔": "胡萝卜", "甘笋": "胡萝卜",
    "马铃薯": "土豆", "洋芋": "土豆", "西红柿": "番茄",
    "芫荽": "香菜", "圆白菜": "卷心菜", "洋白菜": "卷心菜", "包菜": "卷心菜", "椰菜": "卷心菜",
    "番薯": "红薯", "地瓜": "红薯", "花椰菜": "花菜", "菜花": "花菜",
    "冬菇": "香菇", "鲜冬菇": "香菇", "圣女果": "小番茄", "鸡蛋黄": "蛋黄", "马斯卡彭芝士": "马斯卡彭", "马斯卡彭奶酪": "马斯卡彭", "马斯卡彭干酪": "马斯卡彭", "鸡蛋清": "蛋清", "鸡蛋白": "蛋清", "樱桃番茄": "小番茄", "樱桃西红柿": "小番茄", "凤爪": "鸡爪", "鸡翼": "鸡翅",
    "生粉": "淀粉", "粟粉": "玉米淀粉",
}
_SYN = sorted(SYNONYMS.items(), key=lambda kv: -len(kv[0]))


def t2s(s):
    return "".join(T2S.get(c, c) for c in s) if s else s


def canon(s):
    """名称归一：繁转简 + 同物异名替换。'口菇烧鸡肉' -> '口蘑烧鸡肉'，'紅蘿蔔' -> '胡萝卜'。"""
    if not s:
        return s
    s = t2s(s)
    for k, v in _SYN:
        if k in s:
            s = s.replace(k, v)
    return s


# 只/个/根/跟/颗/枚：解析残留的量词或错字（“2只基围虾” -> “只基围虾”）
SAFE_PRE = ("东北", "四川", "云南", "湖南", "广东", "潮汕", "北方", "南方", "新鲜", "本地", "有机", "冷冻", "全脂",
            "鲜", "冻", "纯", "嫩", "土", "只", "个", "根", "跟", "颗", "枚")      # 只/个/根/跟/颗/枚：解析残留的量词或错字
RISKY_PRE = ("脱脂", "低脂", "烟熏", "腌", "小", "大", "老", "干", "生", "熟", "野", "红", "青", "白", "黄", "绿", "紫", "黑")   # 可能是另一个品种
MOD_PRE = SAFE_PRE + RISKY_PRE
CUT_SUF = ("葱白", "碎", "末", "丝", "段", "片", "丁", "块", "条", "粒", "泥", "蓉", "茸", "馅", "糜", "叶", "头", "瓣", "仁", "肉", "米")   # 不收“花”“肠”“粥”：南瓜花、火腿肠、小米粥是另一样东西


def _only_mods(longer, shorter):
    """longer 是不是 shorter 加上修饰词（前）/切法（后）得到的：鲜面条=鲜+面条，香菜碎=香菜+碎，小葱花=小+葱+花。"""
    k = longer.find(shorter)
    if k < 0:
        return False
    pre, suf = longer[:k], longer[k + len(shorter):]
    while pre:                                          # 前缀只能由修饰词拼成
        m = next((p for p in MOD_PRE if pre.startswith(p)), None)
        if not m:
            return False
        pre = pre[len(m):]
    while suf:                                          # 后缀只能由切法词拼成
        m = next((x for x in CUT_SUF if suf.startswith(x)), None)
        if not m:
            return False
        suf = suf[len(m):]
    return True


def core(x):
    """去掉前面的修饰词、后面的切法词，但至少留两个字：生花生->花生，花生米->花生，芹菜段->芹菜；小米仍是小米（不变成“米”）。"""
    changed = True
    while changed:
        changed = False
        for p in MOD_PRE:
            if x.startswith(p) and len(x) - len(p) >= 2:
                x, changed = x[len(p):], True
                break
        for q in CUT_SUF:
            if x.endswith(q) and len(x) - len(q) >= 2:
                x, changed = x[:-len(q)], True
                break
    return x


# ---------------- 食材归一表（人工核对过的“用户说的 -> 菜谱写的 能否满足”）。有表就先查表，表里没有才用下面的规则兜底。
from pathlib import Path as _Path
import csv as _csv
CANON_PATH = _Path("data/lexicon/ingredient_canon.csv")
_TABLE = None


def set_canon_table(table):
    """测试用：直接给一张表 {(用户说的, 菜谱写的): "是"/"可替代"/"否"（也接受 True/False）}。传 None 表示重新从文件读。"""
    global _TABLE
    _TABLE = table


def canon_table():
    global _TABLE
    if _TABLE is None:
        _TABLE = {}
        if CANON_PATH.exists():
            for enc in ("utf-8-sig", "gbk"):
                try:
                    with open(CANON_PATH, encoding=enc, newline="") as f:
                        rows = list(_csv.DictReader(f))
                    break
                except UnicodeDecodeError:
                    rows = []
            for r in rows:
                t, n = canon((r.get("用户说的") or "").strip()), canon((r.get("菜谱写的") or "").strip())
                fix = next((r[k] for k in r if k and k.startswith("改为") and (r[k] or "").strip()), "")
                v = (fix or next((r[k] for k in r if k and k.startswith("能满足")), "") or "").strip()
                tier = "可替代" if "替" in v else "是" if v.startswith("是") else "否" if v.startswith("否") else None
                if t and n and tier:
                    _TABLE[(t, n)] = tier
    return _TABLE


def _tier(term, name):
    """归一表里的三档：是（直接能用）/ 可替代（能用但口味口感会变）/ 否；表里没有返回 None。"""
    v = canon_table().get((term, name))
    return {True: "是", False: "否"}.get(v, v) if isinstance(v, bool) else v


def substitutable(term, name):
    """用户的 term 能不能“替代”菜谱里的 name：只有归一表标了“可替代”才算。推荐栏不认它，备选栏用。"""
    return _tier(term, name) == "可替代"


# ---------------- 用户口语里的食材说法 → 菜谱里的写法（只在“食材对食材”比对时用；过敏检查不走这里，安全规则不受影响）
import re as _re
from functools import lru_cache as _lru

# 整词别名（只在整个词完全一样时替换，不做子串替换：避免“白饭鱼”变成“米饭鱼”）
ALIASES = {
    "饭": "米饭", "冷饭": "米饭", "剩饭": "米饭", "隔夜饭": "米饭", "白饭": "米饭", "白米饭": "米饭", "大米饭": "米饭",
    "蒸米饭": "米饭", "熟米饭": "米饭", "剩米饭": "米饭", "冷米饭": "米饭", "隔夜米饭": "米饭",
    "蛋": "鸡蛋", "鸡子": "鸡蛋", "土鸡蛋": "鸡蛋", "柴鸡蛋": "鸡蛋", "笨鸡蛋": "鸡蛋",
    "洋柿子": "番茄", "柿子": "番茄", "山药蛋": "土豆", "地蛋": "土豆",
    "剩馒头": "馒头", "隔夜馒头": "馒头", "冷馒头": "馒头",
}
# 状态 / 来源修饰：去掉后至少还剩两个字才去（“冷面”“凉皮”不动）
STATE_PRE = ("冷冻的", "冰冻的", "冷冻", "冰冻", "速冻", "冷藏", "隔夜", "隔天", "剩下的", "剩下", "吃剩的", "剩的", "剩",
             "冷", "凉", "热", "新鲜的", "新鲜", "现成的", "现成", "昨天的", "昨晚的", "家里的", "冰箱里的", "冰箱里", "超市买的")
_QTY = _re.compile(r"^(?:[0-9]+(?:\.[0-9]+)?|[一二两三四五六七八九十半几]+)\s*"
                   r"(?:个|只|颗|根|片|块|把|斤|两|克|g|kg|千克|勺|碗|杯|盒|包|袋|瓶|罐|条|节|段|朵|粒|小把|大把|点|些)")
_DE = _re.compile(r"^[\u4e00-\u9fa5]{1,6}?(?:过|剩|里|上|好|完)?的(?=[\u4e00-\u9fa5]{2})")


@_lru(maxsize=200000)
def clean_term(x):
    """用户说的食材 → 去掉数量、“冻过的 / 吃剩的 / 冰箱里的”这类修饰，再查整词别名。
    两个鸡蛋 → 鸡蛋；冻过的米饭 → 米饭；隔夜饭 → 米饭；半个洋葱 → 洋葱；冷面 → 冷面（剩一个字就不去）。"""
    if not x:
        return x
    x = canon(str(x).strip())
    prev = None
    while prev != x:
        prev = x
        m = _QTY.match(x)
        if m and len(x) - m.end() >= 1:
            x = x[m.end():].strip()
        m = _DE.match(x)
        if m:
            x = x[m.end():]
        for p in STATE_PRE:
            if x.startswith(p) and len(x) - len(p) >= 2:
                x = x[len(p):]
                break
        x = ALIASES.get(x, x)
    return x


def name_matches(term, name):
    """用户的食材 term 能不能满足菜谱里的食材 name（两边都已归一）。
    1) 先查归一表（人工核对过，有方向：用户有“鲜面条”能做要“面条”的菜，反过来不一定）
    2) 表里没有：只允许一边多了修饰词/切法（辣椒 ~ 红辣椒，鲜面条 ~ 面条，香菜碎 ~ 香菜）
    3) 两边都有修饰时，只认“安全修饰 + 切法”（芹菜段 ~ 芹菜叶）；红辣椒 vs 干辣椒 这种不算"""
    if not term or not name:
        return False
    if term == name:
        return True
    if _match_rules(term, name):
        return True
    t2, n2 = clean_term(term), clean_term(name)         # 用户口语说法清洗后再比一次（冷米饭 ~ 米饭，冻过的鸡胸肉 ~ 鸡胸肉）
    return (t2, n2) != (term, name) and _tier(term, name) is None and _match_rules(t2, n2)


def _match_rules(term, name):
    """name_matches 原来的规则（不含口语清洗）。"""
    if term == name:
        return True
    hit = _tier(term, name)
    if hit is not None:
        return hit == "是"                              # 只有“是”算满足；“可替代”不算
    if len(term) >= 2 and _only_mods(name, term):      # 菜谱写得更具体
        return True
    if len(name) >= 2 and _only_mods(term, name):      # 用户说得更具体
        return True
    return _safe_core(term) == _safe_core(name) and _safe_core(term) != term or \
        (_safe_core(term) == _safe_core(name) and _safe_core(name) != name)


def _safe_core(x):
    """只去掉“安全修饰 + 切法”，至少留两个字。"""
    changed = True
    while changed:
        changed = False
        for p in SAFE_PRE:
            if x.startswith(p) and len(x) - len(p) >= 2:
                x, changed = x[len(p):], True
                break
        for q in CUT_SUF:
            if x.endswith(q) and len(x) - len(q) >= 2:
                x, changed = x[:-len(q)], True
                break
    return x
