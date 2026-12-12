"""食材解析器 v4.7
把下厨房语料里自由文本的一行食材，解析成若干结构化条目。

两个阶段：
  阶段一（纯规则，不需要词表）：拆分一行里的多个食材、识别数量/单位/备注/比例/价格/器具/注释。
  阶段二（需要食材词表，可选）：name 不在词表里时，用词表做切分或抽取“核心食材词”，
        例如 “八角花椒桂皮干辣椒” → 4 个食材；“三肥七瘦的猪肉” → 猪肉（备注：三肥七瘦的）；
        词表里一个词也找不到的，标为 unknown_name，不让它冒充食材。

入口：
    set_lexicon(words)               设置词表（dict 或 iterable）；不设置则只跑阶段一
    parse_ingredient(raw)            -> list[dict]   解析单行，可能返回多个条目
    parse_recipe_ingredients(lines)  -> list[dict]   解析一道菜的全部食材行，并记录分组标题

name 的含义：规范化后的“食材名称”。数量、单位、品牌、做法描述、用途都不在 name 里，
分别放进 qty/unit、flags、note 字段。

name 的取舍（v4）：
    name 是“最小但不丢身份”的食材名：牛肉丸 不能缩成 牛肉，干辣椒 不能缩成 辣椒，低筋面粉 不能缩成 面粉。
    只把不改变食材身份的词拿出去：质量/状态词（速冻 有机 臻选 新鲜…）→ modifiers；
    形态后缀（丝 片 末 段…，仅当去掉后能在词表里找到）→ form；品牌 → brand；其余描述 → note。
    词表里找不到、又不能确定拆法的，一律标 unknown_name，宁可不识别也不拆错。

条目字段：
    raw, name, qty, qty_low, qty_high, unit, qty_type, g_est, optional,
    alternatives, note, modifiers, form, brand, name_full, head, group, flags, status, kcal
    qty_type : none / exact / range / vague / unit_only（只有单位，数字丢失）/ ratio（比例，qty 是份数）
    status   : ok / header / comment / ratio / empty / equipment / suspect / unknown_name
    unit     : 重量统一成 g、体积统一成 ml（qty 会同步换算），其余保留“个、勺、片”等计数单位
"""
import re
import unicodedata
from functools import lru_cache

CN_DIGIT = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
VAGUE_QTY = ("几", "数", "几十", "数十")

# ---------------------------------------------------------------- 数量与单位
ARAB = r"\d+(?:\.\d+)?(?:/\d+)?"
CNUM = r"(?:小半|大半|十几|几十|数十|半|几|数|[一二两三四五六七八九]百(?:[零〇]?[一二三四五六七八九]?十?[一二三四五六七八九]?)|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九]{1,2})"
NUM = rf"(?:{ARAB}|{CNUM})"
SEP = r"[-~—–到至]"

BASE_UNITS = ["tablespoons", "tablespoon", "teaspoons", "teaspoon", "pounds", "pound", "ounces", "ounce", "cups", "cloves", "clove", "毫升", "公斤", "千克", "汤匙", "汤勺", "茶匙", "茶勺", "盎司", "人份", "tbsp", "tsp", "cup", "ml", "kg", "oz", "lb",
              "克", "g", "斤", "两", "升", "磅",
              "勺", "匙", "个", "只", "根", "片", "瓣", "块", "条", "颗", "粒", "袋", "盒", "包",
              "碗", "杯", "瓶", "罐", "把", "束", "棵", "朵", "段", "张", "枚", "头", "滴", "撮",
              "节", "串", "盘", "份", "台", "寸", "辨", "锅", "壶", "捆", "盆"]
UNIT = r"(?:[大小中]?(?:" + "|".join(sorted(map(re.escape, BASE_UNITS), key=len, reverse=True)) + r")(?!头))"

CONV = {"克": ("g", 1), "g": ("g", 1), "kg": ("g", 1000), "公斤": ("g", 1000), "千克": ("g", 1000),
        "斤": ("g", 500), "pounds": ("g", 453.6), "pound": ("g", 453.6), "ounces": ("g", 28.35), "ounce": ("g", 28.35), "两": ("g", 50), "磅": ("g", 453.6), "lb": ("g", 453.6), "盎司": ("g", 28.35), "oz": ("g", 28.35),
        "ml": ("ml", 1), "毫升": ("ml", 1), "升": ("ml", 1000)}
ALIAS = {"tablespoons": "大勺", "tablespoon": "大勺", "teaspoons": "小勺", "teaspoon": "小勺", "cups": "杯", "cloves": "瓣", "clove": "瓣", "汤匙": "大勺", "汤勺": "大勺", "茶匙": "小勺", "茶勺": "小勺", "辨": "瓣", "匙": "勺", "tbsp": "大勺", "tsp": "小勺", "cup": "杯"}

# “个克盐”“克猪肉”这类数字丢失、只剩单位在开头的写法
LEAD_UNITS = ["小勺", "大勺", "汤匙", "茶匙", "茶勺", "汤勺", "毫升", "盎司", "tbsp", "tsp", "cup", "克", "斤", "磅", "ml",
              "勺", "个", "只", "根", "片", "瓣", "块", "条", "颗", "粒", "袋", "盒", "包", "碗", "杯", "瓶", "罐",
              "把", "束", "棵", "朵", "段", "张", "枚", "头", "滴", "撮", "节", "串", "台", "寸", "g"]
LEAD_UNIT_EXCEPT = ("包菜", "包心菜", "包子", "罐头", "节瓜", "串番茄", "片栗粉", "片糖", "块根", "根茎", "根据",
                    "勺子", "根部", "根须", "头菜", "杯子", "碗豆", "条纹", "段木", "把子", "个头", "只能", "只有", "个人", "个别", "台湾", "台式", "头发菜", "段木耳")


def num_val(t):
    t = t.strip()
    if re.fullmatch(r"\d+(?:\.\d+)?", t):
        return float(t)
    m = re.fullmatch(r"(\d+)/(\d+)", t)
    if m:
        b = int(m.group(2))
        return int(m.group(1)) / b if b else None
    if t == "半":
        return 0.5
    if t == "小半":
        return 0.4
    if t == "大半":
        return 0.6
    if t in VAGUE_QTY or t == "十几":
        return None
    if "百" in t:
        a, _, b = t.partition("百")
        b = b.lstrip("零〇")
        if a not in CN_DIGIT:
            return None
        rest = 0.0
        if b:
            rest = num_val(b if "十" in b or len(b) > 1 else b)
            if rest is None:
                return None
            if len(b) == 1 and b != "十":         # 一百五 = 150
                rest *= 10
        return CN_DIGIT[a] * 100 + rest
    if "十" in t:
        a, _, b = t.partition("十")
        if a and a not in CN_DIGIT or b and b not in CN_DIGIT:
            return None
        return float((CN_DIGIT[a] if a else 1) * 10 + (CN_DIGIT[b] if b else 0))
    if len(t) == 1 and t in CN_DIGIT:
        return float(CN_DIGIT[t])
    return None


def num_range(t):
    """'三四' -> (3, 4)；'十几' -> (11, 19)；'3' -> (3, None)。"""
    if t == "十几":
        return 11.0, 19.0
    if len(t) == 2 and all(c in "一二两三四五六七八九" for c in t):
        a, b = CN_DIGIT[t[0]], CN_DIGIT[t[1]]
        return (float(a), float(b)) if b > a else (None, None)
    return num_val(t), None


def canon_unit(unit, qty_low, qty_high):
    """返回 (标准单位, 换算后的 low, high)。重量、体积统一成 g / ml，并同步换算数量。"""
    u = unit.lower()
    if u in CONV:
        base, f = CONV[u]
        return base, (qty_low * f if qty_low is not None else None), (qty_high * f if qty_high is not None else None)
    size = ""
    if len(u) > 1 and u[0] in "大小中" and u not in ALIAS:
        size, u = u[0], u[1:]
    u = ALIAS.get(u, u)
    return size + u, qty_low, qty_high


# ---------------------------------------------------------------- 规则词表（可持续扩充）
SYN = {"西红柿": "番茄", "洋芋": "土豆", "马铃薯": "土豆", "白砂糖": "白糖", "红萝卜": "胡萝卜",
       "耗油": "蚝油", "食盐": "盐", "花甲": "花蛤", "全蛋液": "蛋液", "全蛋": "蛋液", "生姜": "姜", "大蒜": "蒜", "鸡旦": "鸡蛋", "清水": "水", "纯净水": "水"}
COMPOUND = {"葱姜": ["葱", "姜"], "葱姜蒜": ["葱", "姜", "蒜"], "姜蒜": ["姜", "蒜"], "葱蒜": ["葱", "蒜"],
            "油盐": ["油", "盐"], "盐糖": ["盐", "糖"], "糖盐": ["糖", "盐"], "盐油": ["盐", "油"]}
BRANDS = ["王守义", "金像", "金象", "海天", "李锦记", "厨邦", "太太乐", "家乐", "伊利", "蒙牛", "光明", "安佳", "金龙鱼", "鲁花",
          "老干妈", "仲景", "王致和", "千禾", "六月鲜", "恒顺", "雀巢", "丘比", "亨氏", "卡夫", "味好美",
          "德青源", "农夫山泉", "小康", "cook100", "Cook100", "COOK100", "百钻", "焙乐道", "安琪", "饭趣", "领厨",
          "成功烘焙", "陈克明", "小磨坊", "冠利", "九阳", "飞利浦", "美的", "苏泊尔", "松下", "西门子", "长帝", "东菱", "小熊", "摩飞", "格兰仕", "海氏", "北鼎", "爱仕达", "方太", "三能", "学厨"]
DESCRIPTORS = ["袋装", "盒装", "瓶装", "罐装", "散装", "新鲜", "本地", "超市", "自制", "市售",
               "速冻", "有机", "臻选", "精选", "优选", "特级", "冷冻", "即食", "进口", "现磨", "现榨", "初榨", "压榨", "无添加", "原味"]
BRAND_RE = re.compile(r"^(?:" + "|".join(map(re.escape, BRANDS)) + r")")
DESC_RE = re.compile(r"^(?:" + "|".join(map(re.escape, DESCRIPTORS)) + r")")

OPTIONAL_RE = re.compile(r"可[加放]可不[加放]|可有可无|没有可不放|没有可不加|可不放|可不加|可省略|可以不放|可以不加|可二选一|二选一|可选|自选|可无")
FILLER_RE = re.compile(r"^(?:稍少于|稍多于|略少于|略多于|稍微|稍|内容中|随机|我用的是|我用|共计|一共|总共|共|大约是|大约|大概得?|估计得?|约|各自|各(?!种)|每种|每样)\s*")
VAGUE_WORDS = r"(?:适量|适当|少许|少量|若干|酌量|酌情|一小点|一点点|一丢丢|丢丢|一丁点|一丁|一点儿|一点|一些|些许|按需|随意|随便|随心意|随心|任意|足量|足够|份量|分量|就好|就行|都行|均可|也行|也可以)"
PREF_PHRASE = r"(?:根据|按照|按|依|看|随|凭)(?:个人|自己的|自己|你的|大家的|各自)?(?:口味|喜好|喜欢|需要|情况|爱好)(?:来|适量)?(?:加|放|添加)?"
VAGUE_PREFIX = re.compile(rf"^(?:{PREF_PHRASE}|{VAGUE_WORDS})\s*")
VAGUE_TAIL = re.compile(rf"^(?P<name>.+?)\s*{VAGUE_WORDS}$")
LABEL_RE = re.compile(r"^(?:主料|辅料|配料|调料|调味料|材料|食材|用料|原料|腌料|馅料|面糊|面团|酱汁|其他|其它)\s*:\s*(?P<rest>.+)$")
HEADER_RE = re.compile(r"^(?:.{0,8}?(?:材料|食材|配料|原料|用料|辅料|主料))(?:如下)?$|^(?:调料|调味料|腌料|酱汁|面糊|面团|馅料)$")
PREP_SEG = re.compile(r"^(?:连皮|去皮|去籽|去核|去骨|去壳|洗净|切|剁|焯|泡|拍|掰|撕|剥|打散|搅)[^,，]{0,8}$")
HEADER_WORDS = {"主料", "辅料", "配料", "调料", "调味料", "调味", "材料", "食材", "原料", "用料", "配菜", "蘸料", "腌料", "酱汁", "料汁", "馅料", "面糊", "面团", "装饰", "表面装饰", "其他", "其它"}
COMMENT_HINT = re.compile(r"想吃|可以|如果|因为|所以|建议|喜欢|自己|我们|我是|口味|的话|没有|有卖|如下|注意|根据|差不多|看你|"
                          r"尽量|不要|不用|不放|怎么|什么|多放|常用调味料|其他调料|各种|任意|选择|写在|图下|略少于|少一半|多一半|"
                          r"看心情|只能|参考|觉得|为了|防止|详见|丰俭|拿不出|多了|放多|味道|而已|可有可无|我只放|其实|自行|随意搭配|分钟|小时|烘烤时间|需要|勺子是|准备多少|吃多少|预计|此配方|成品数量|数量为|不可少|不可代替|不可替代|不能少|代替")
SIZE_DESC = re.compile(r"^[^\d,]{0,8}?(?:拳头|鸡蛋|核桃|乒乓球|鸭蛋|手掌|拇指|食指|手指|硬币|巴掌|玻璃球|火柴盒)"
                       r"[^\d,]{0,10}?(?:大小|那么大|般大|粗细|大|粗)(?:的)?")
NOTE_RE = re.compile(r"[(\[【「][^)\]】」]*[)\]】」]|<[^<>]*>|《[^《》]*》")
EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍⃣]")

EN_SYN = {"chia seed": "奇亚籽", "chia seeds": "奇亚籽", "olive oil": "橄榄油", "butter": "黄油", "salt": "盐", "sugar": "糖",
         "milk": "牛奶", "egg": "鸡蛋", "eggs": "鸡蛋", "flour": "面粉", "water": "水", "honey": "蜂蜜", "garlic": "蒜",
         "ginger": "姜", "onion": "洋葱", "tomato": "番茄", "potato": "土豆", "lemon": "柠檬", "lemon juice": "柠檬汁",
         "soy sauce": "酱油", "black pepper": "黑胡椒", "pepper": "胡椒粉", "baking powder": "泡打粉", "baking soda": "小苏打",
         "yeast": "酵母", "cream": "奶油", "heavy cream": "淡奶油", "whipping cream": "淡奶油", "cheese": "芝士",
         "parmesan": "帕尔马干酪", "mozzarella": "马苏里拉芝士", "cocoa powder": "可可粉", "vanilla extract": "香草精",
         "cinnamon": "肉桂", "oregano": "牛至", "basil": "罗勒", "parsley": "欧芹", "thyme": "百里香", "rosemary": "迷迭香",
         "avocado": "牛油果", "bacon": "培根", "chicken breast": "鸡胸肉", "beef": "牛肉", "pork": "猪肉", "shrimp": "虾",
         "spaghetti": "意大利面", "pasta": "意大利面", "oat": "燕麦", "oats": "燕麦", "sesame": "芝麻", "sesame oil": "香油",
         "vinegar": "醋", "wine": "料酒", "white sugar": "白糖", "brown sugar": "红糖", "icing sugar": "糖粉",
         "mayonnaise": "蛋黄酱", "ketchup": "番茄酱", "mustard": "芥末", "raisin": "葡萄干", "raisins": "葡萄干",
         "almond": "杏仁", "walnut": "核桃", "peanut": "花生", "corn starch": "玉米淀粉", "cornstarch": "玉米淀粉", "cream cheese": "奶油奶酪", "enoki": "金针菇", "shiitake": "香菇", "tofu": "豆腐", "scallion": "小葱",
         "cilantro": "香菜", "coriander": "香菜", "paprika": "红椒粉", "cumin": "孜然", "chili": "辣椒", "chilli": "辣椒"}

TRAD_PAIRS = ("適适 綜综 蝦虾 雞鸡 鴨鸭 魚鱼 豬猪 鹽盐 醬酱 麵面 麪面 麥麦 乾干 薑姜 蔥葱 檸柠 蘋苹 腸肠 臘腊 鮮鲜 蘿萝 紅红 綠绿 黃黄 醃腌 燉炖 燜焖 "
              "滷卤 鍋锅 筍笋 蓮莲 澱淀 糰团 團团 絲丝 塊块 釀酿 貝贝 蠔蚝 鮑鲍 鰻鳗 鯉鲤 鯽鲫 鱈鳕 鮭鲑 鯖鲭 鱸鲈 鱔鳝 魷鱿 鯛鲷 蜆蚬 鵝鹅 鴿鸽 鶉鹑 "
              "兩两 個个 隻只 條条 顆颗 湯汤 盞盏 後后 與与 無无 點点 許许 調调 劑剂 種种 類类 開开 溫温 熱热 凍冻 滾滚 攪搅 擠挤 壓压 絞绞 剝剥 帶带 殼壳 "
              "裡里 裏里 鹹咸 澀涩 麴曲 餅饼 餃饺 餛馄 飩饨 餡馅 鬆松 軟软 濕湿 細细 濃浓 純纯 陳陈 葉叶 莖茎 頭头 蕎荞 麩麸 秈籼 豐丰 備备 選选 優优 級级 進进 "
              "國国 產产 機机 農农 標标 準准 傳传 統统 經经 實实 價价 錢钱 圓圆 長长 號号 數数 還还 這这 邊边 對对 時时 間间 鐘钟 於于 為为 會会 說说 話话 愛爱 "
              "隨随 憑凭 據据 見见 覺觉 應应 該该 當当 線线 組组 結结 構构 變变 圖图 專专 業业 廣广 東东 華华 藝艺 術术 樂乐 雜杂 鐵铁 銅铜 鋼钢 鋁铝 錫锡 紙纸 "
              "膠胶 電电 氣气 爐炉 發发 漿浆 澆浇 燒烧 燙烫 燴烩 熗炝 並并 內内 層层 張张 櫻樱 糧粮 穀谷 腦脑 臟脏 腎肾 髮发 塗涂 蓋盖 勻匀 捲卷 撈捞 過过 "
              "蘇苏 馬马 蘭兰 蘆芦 藥药 蠶蚕 莧苋 萵莴 薺荠 鹼碱 燻熏 煙烟 鮪鲔 蒔莳 蕪芜 糉粽 熘溜 幾几 麵面 臺台 檯台 鬍胡 椒椒")
TRAD = {p[0]: p[1] for p in TRAD_PAIRS.split()}
try:                                    # 装了 opencc 就用它（更全）；没装就用上面的内置表
    from opencc import OpenCC           # pip install opencc-python-reimplemented
    _OCC = OpenCC("t2s")
except Exception:
    _OCC = None

# 通用词：不是食材，永远不进词表、不当食材名
STOP_NAMES = set("""添加 份量 分量 部分 切片 切丝 切丁 切块 切碎 切粒 切末 切条 切段 点缀 装饰 随便 随心 随意 就好 就行 都行 均可 大小
原味 液体 其他 其它 调味 调味用 一丁点 一点点 室温 红色 黑色 白色 黄色 绿色 制作 备用 记录 左右 少许 适量 可选 材料 食材 配料 主料 辅料
汤匙 茶匙 汤勺 勺子 大概 每个 带壳 或者 看着放 随喜 准备 干的 至少 去核 面团料 油酥料 酥皮料 面糊料 表面装饰 用量 数量 步骤 做法 方法 配方 见步骤 另外 以上 以下 其余 剩余 全部 所有 各种 各类 一些 一点 少量 若干 大的 小的 中的 的量 个人 自己 喜欢""".split())
PREPW = (r"(?:(?:切|剁|拍|捣|磨|撕)(?:片|丝|丁|块|碎|末|粒|段|条|开|好|成[^的]{1,3})|去(?:皮|籽|核|骨|壳|蒂|筋|头|尾|心|内脏|脂)"
         r"|洗净|洗好|焯水|泡发|沥干|带皮|带骨|带衣|带壳|碎末|[大小中]块)")

# 不改变食材身份的“形态后缀”：词表里能找到去掉后缀的词时，才拆出去
FORMS = set("丝片末碎块段丁粒泥蓉屑条花")
PREP_VERBS = set("烤炒煮蒸炸煎焯泡切剁拍磨捣压撕掰剥去改拌腌熟烘煨炖煸卤焗晒")   # 以做法开头的残余 → 备注，不是身份词
AMBIG_MODS = "鲜熟"                       # 鲜香茅 → 香茅；但 鲜奶 / 熟地 等不在词表时不拆

# 器具、模具等非食材
EQUIP_RE = re.compile(r"(?:模具|模子|烤盘|烤架|烤网|烤箱|容器|盘子|蒸笼|竹签|牙签|锡纸|油纸|吸油纸|烘焙纸|保鲜膜|"
                      r"裱花袋|裱花嘴|筛子|搅拌机|料理机|电饭[煲锅]|砂锅|炒锅|平底锅|不粘锅|高压锅|剪刀|刷子|擀面杖|"
                      r"蒸锅|汤锅|奶锅|炖锅|煎锅|炸锅|铁锅|电饼铛|微波炉|电磁炉|面包机|破壁机|榨汁机|打蛋器|刮刀|量杯|量勺|电子秤|厨房秤|温度计|"
                      r"手套|纱布|砧板|案板|滤网|筛网|蒸屉|蒸架|毛巾|漏勺|铁勺|咖喱勺|木勺|饭勺|长柄勺|纸杯|纸托|油刷|喷壶|保鲜盒|密封罐|玻璃罐|玻璃瓶)[A-Za-z0-9\-]{0,8}$")
PRICE_RE = re.compile(r"(?:(?:大概|约|大约)\s*)?\d+(?:\.\d+)?\s*(?:元(?![宵旦气素贝])|块钱)(?:左右)?(?:的)?"
                      r"|\d+(?:\.\d+)?\s*一(?:斤|公斤)|每斤\s*\d+(?:\.\d+)?(?:元)?")

PREFIX = re.compile(rf"^\s*(?P<q1>{NUM})(?:\s*{SEP}\s*(?P<q2>{NUM}))?\s*(?P<unit>{UNIT})?\s*(?P<rest>.*)$", re.I | re.S)
FRAC_CN = re.compile(r"^(?P<den>[一二两三四五六七八九十]+)分之(?P<num>[一二两三四五六七八九十]+|\d+)\s*(?P<unit>" + UNIT + r")?\s*(?P<rest>.*)$", re.I)
SECOND = re.compile(rf"^[\s/,:]*(?:约|大约|大概)?\s*(?P<q1>{NUM})(?:\s*{SEP}\s*(?P<q2>{NUM}))?\s*(?P<unit>{UNIT})(?P<rest>.+)$", re.I)
LEAD_UNIT = re.compile(r"^(?P<unit>" + "|".join(sorted(map(re.escape, LEAD_UNITS), key=len, reverse=True)) + rf")\s*(?P<q>{ARAB})?\s*(?P<rest>.+)$", re.I)
ZHENG = re.compile(r"^整(?P<unit>个|颗|只|根|块|条|头|棵|瓣|朵|片)\s*(?P<rest>.+)$")
TRAIL = re.compile(rf"^(?P<name>[^\d\s].*?)\s*(?P<q1>{NUM})(?:\s*{SEP}\s*(?P<q2>{NUM}))?\s*(?P<unit>{UNIT})(?P<tail>[^\d]{{0,12}})$", re.I)
MIDDLE = re.compile(r"^(?P<pre>[^\d,，、]{2,6}?)(?P<q>[一二两三四五六七八九半]|\d+(?:\.\d+)?)(?P<unit>个|只|根|片|瓣|块|包|袋|盒|勺|把|条|锅)(?P<rest>[^\d,，、]{2,})$")
CONCAT = re.compile(rf"([^\d,;，；、]+?)\s*({ARAB})\s*({UNIT})", re.I)
CONCAT_N = re.compile(rf"([^\d,;，；、]+?)\s*({NUM})\s*({UNIT})", re.I)       # 青椒2个茭白半根：数量也可以是中文数字（整行不能以数量开头）
KV1 = re.compile(rf"^(?P<n>[^\d:：]{{1,10}})[:：]\s*(?P<q>(?:{VAGUE_WORDS}|(?:约|大约)?{NUM}\s*{UNIT}?半?))$", re.I)
KV2 = re.compile(rf"^(?P<n1>[^\d:：，,、]{{1,8}})[:：]\s*(?P<q1>{VAGUE_WORDS}|{NUM}\s*{UNIT}?半?)\s*(?P<n2>[^\d:：，,、]{{1,8}})[:：]\s*(?P<q2>.+)$", re.I)
RATIO_AB = re.compile(r"^(?P<names>[一-鿿]{1,8}(?:[与和及跟][一-鿿]{1,8})+)\s*(?P<a>\d+)\s*[:比]\s*(?P<b>\d+)(?:\s*[:比]\s*(?P<c>\d+))?$")
NUTRI = re.compile(r"^#?\s*(?P<n>[一-鿿]{1,8})\s*每(?:份|100g|100克)?\s*(?P<k>\d+(?:\.\d+)?)\s*(?:大卡|千卡|kcal)$", re.I)
USE_PREFIX = re.compile(r"^(?P<u>[^的\d]{0,8}?(?:装饰|点缀|装盘|撒|刷|蘸|淋|最后|表面|腌|拌|炒|煎|炸|煮|炖)[^的\d]{0,4}?(?:用|使用))(?P<n>[一-鿿]{2,})$")


# ---------------------------------------------------------------- 阶段二：食材词表
_LEX = None
_LEXC = {}
SINGLE_OK = set("葱姜蒜盐糖油醋酒椒")                 # 可单字出现在切分结果里的食材
SEASONING = set("""盐 糖 白糖 红糖 冰糖 细砂糖 糖粉 蜂蜜 生抽 老抽 酱油 蚝油 料酒 黄酒 白酒 米酒 醋 米醋 陈醋 白醋 香醋 香油 麻油 芝麻油 花椒油 辣椒油
橄榄油 食用油 植物油 鸡精 味精 胡椒粉 白胡椒粉 黑胡椒 黑胡椒粉 花椒 花椒粉 八角 大料 桂皮 香叶 小茴香 茴香 孜然 孜然粉 五香粉 十三香 咖喱粉
辣椒粉 辣椒面 干辣椒 辣椒 淀粉 豆瓣酱 葱 姜 蒜 葱花 姜片 蒜末 油 水 酒 椒 豆豉 腐乳 郫县豆瓣 番茄酱""".split())
SINGLE_FOODS = set("梨藕桃枣瓜蟹虾蛋笋菇菜韭芹豆茄椒薯芋栗杏李橘橙柚柿莓蕉梅蒜葱姜盐糖油醋酒水米面肉鱼鸡鸭鹅牛羊猪奶饭粥茶蜜酱糕粉参菌耳芝麦芥蚝贝蛏蚌蛤")   # 单字也是正经食材：1个梨、1节藕
JUNK_CHARS = set("克勺个只根片瓣块条颗粒袋盒包碗杯瓶罐把束棵朵段张枚头滴撮节串台寸约各等量少多大小心二的了")           # 单字碎片：单位、数量残渣
SINGLE_HEAD = set("葱姜蒜盐糖油醋酒水蛋米面肉虾鱼奶椒鸭鸡蟹")  # 名称末尾可作为核心食材词的单字

SEED_FOODS = """
二锅头 红酒 啤酒 威士忌 朗姆酒 伏特加 白兰地 清酒 米酒 盐 糖 白糖 红糖 冰糖 细砂糖 糖粉 绵白糖 黄糖 蜂蜜 枫糖浆 麦芽糖 生抽 老抽 酱油 蚝油 料酒 黄酒 白酒 米酒 醋 米醋 陈醋 白醋 香醋
香油 麻油 芝麻油 花椒油 辣椒油 橄榄油 玉米油 花生油 菜籽油 菜油 食用油 植物油 色拉油 黄油 猪油 鸡精 味精 胡椒粉 白胡椒粉
黑胡椒 黑胡椒粉 黑胡椒碎 花椒 花椒粉 八角 大料 桂皮 香叶 肉桂 肉桂粉 小茴香 茴香 孜然 孜然粉 孜然烤肉料 五香粉 十三香 咖喱 咖喱粉
咖喱块 辣椒 辣椒粉 辣椒面 辣椒酱 干辣椒 朝天椒 小米辣 豆瓣酱 郫县豆瓣酱 豆豉 黄豆酱 甜面酱 番茄酱 沙拉酱 芝麻酱 花生酱 辣酱 蒜蓉辣酱
豆腐乳 腐乳 鱼露 蒸鱼豉油 豉油 伍斯特酱油 白芝麻 黑芝麻 芝麻 肉蔻 豆蔻 草果 丁香 陈皮 枸杞 红枣 桂圆 莲子 百合 党参 当归 黄芪
米饭 大米 糯米 糙米 小米 面粉 低筋面粉 中筋面粉 高筋面粉 普通面粉 糯米粉 玉米淀粉 淀粉 红薯淀粉 土豆淀粉 泡打粉 小苏打 酵母 干酵母 酵母粉
面条 挂面 意大利面 米粉 粉丝 粉条 年糕 馒头 吐司 面包 面包糠 饺子皮 馄饨皮 春卷皮 燕麦 燕麦片 奶粉 淡奶油 奶油 鲜奶油 牛奶 酸奶 酸奶油
奶油奶酪 奶酪 芝士 马苏里拉芝士 芝士片 芝士碎 炼乳 可可粉 抹茶粉 巧克力 黑巧克力 杏仁粉 椰蓉 吉利丁片 鱼胶粉 蛋黄 蛋清 蛋白 鸡蛋 鸭蛋 鹌鹑蛋 蛋液
猪肉 五花肉 猪肉馅 肉馅 牛肉馅 排骨 猪排骨 肋排 里脊肉 猪里脊 牛肉 肥牛 牛腩 牛排 羊肉 羊排 鸡肉 鸡胸肉 鸡腿 鸡翅 鸡翅中 鸡爪 鸭肉 鸭子 鸭腿
腊肉 腊肠 火腿 培根 香肠 鱼 鲈鱼 草鱼 鲫鱼 带鱼 三文鱼 金枪鱼 鱼腩 鱼片 虾 虾仁 基围虾 对虾 大虾 蟹 螃蟹 扇贝 蛤蜊 鱿鱼 海参
葱 小葱 大葱 香葱 葱花 葱段 姜 姜片 姜丝 姜末 老姜 蒜 蒜末 蒜瓣 蒜蓉 洋葱 红葱头 土豆 红薯 紫薯 山药 芋头 香芋 莲藕 萝卜 白萝卜 胡萝卜
番茄 黄瓜 茄子 青椒 红椒 彩椒 杭椒 尖椒 西兰花 花菜 菜花 白菜 大白菜 小白菜 青菜 生菜 菠菜 油菜 油菜花 空心菜 韭菜 芹菜 香菜 西芹 莴笋
冬瓜 南瓜 丝瓜 苦瓜 玉米 玉米粒 豌豆 毛豆 四季豆 豆角 豆腐 豆皮 腐竹 豆芽 黄豆芽 香菇 蘑菇 口蘑 杏鲍菇 金针菇 平菇 木耳 银耳 海带 紫菜
牛肝菌 圣女果 柠檬 柠檬汁 橙子 苹果 香蕉 草莓 蓝莓 蔓越莓 葡萄干 芒果 火龙果 菠萝 西瓜 哈密瓜 香瓜 椰子 椰浆 椰奶 核桃 杏仁 花生 腰果
开心果 坚果碎 调味料 调料 水淀粉 纯净水 郫县豆瓣 大白萝卜 塔塔粉 帕尔马干酪 干酪 蒜头 山核桃 曲奇 牛至 牛至叶 干牛至 头抽 八角茴香 椰子面粉 吐司面包 牛奶巧克力 泡椒 泡菜 剁椒 泡姜 泡面 切面 剁辣椒 泡辣椒 泡萝卜 泡豇豆 泡菜汁 泡椒水 蒜蓉辣椒酱 剁椒酱 椰子糖 芝士年糕 芝士奶酪 宽意面 奶油芝士 红菜头 过桥米线 米线 美人椒 花蛤 可乐 雪碧 干红辣椒 全麦粉 全麦面粉 牛肉丸 米酒糟 醪糟 酒酿 糕点粉 香茅 柠檬叶 综合香草 蛋液 奇亚籽 青豆 面酱 鸡皮 水 高汤 鸡汤 肉汤 开水 温水 热水 冰块 蔬菜汁 速溶咖啡 咖啡 茶叶 红茶 绿茶
""".split()


def set_lexicon(words):
    """words: dict(名称->频次) 或名称的可迭代对象；传 None 关闭阶段二。"""
    global _LEX, _LEXC
    _segment.cache_clear()
    if words is None:
        _LEX, _LEXC = None, {}
        return
    _LEX = set(w for w in (words.keys() if isinstance(words, dict) else words) if w not in STOP_NAMES) | SINGLE_OK   # 葱姜蒜盐糖油醋酒椒 永远可用
    _LEXC = dict(words) if isinstance(words, dict) else {}


_EXTRA_EQUIP = ()


def add_stopwords(words):
    """补充“不是食材、也不是器具”的碎片词（大致、见下图…），这些词会被判为 comment。须在 set_lexicon 之前调用。"""
    STOP_NAMES.update(w for w in words if w)


def add_equipment(words):
    """补充器具词（以这些词结尾的名称判为 equipment）。words 来自 lexicon_equipment.txt。"""
    global _EXTRA_EQUIP
    _EXTRA_EQUIP = tuple(sorted({w for w in words if w}, key=len, reverse=True))


def load_lexicon(path, min_count=0):
    """读取“名称<TAB>频次”的文本文件；返回 dict。"""
    d = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if parts and parts[0].strip() and not parts[0].startswith("#"):
                c = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 10 ** 9
                if c >= min_count:
                    d[parts[0].strip()] = c
    return d


@lru_cache(maxsize=200000)
def _segment(n):
    """用词表把 n 完整切成多个食材；失败返回 None。"""
    L = len(n)
    if L < 3 or L > 20 or _LEX is None:
        return None
    best = [None] * (L + 1)
    best[0] = []
    for i in range(L):
        if best[i] is None:
            continue
        for j in range(i + 1, min(L, i + 8) + 1):
            w = n[i:j]
            if w in _LEX and (len(w) >= 2 or w in SINGLE_OK):
                cand = best[i] + [w]
                if best[j] is None or len(cand) < len(best[j]):
                    best[j] = cand
    r = best[L]
    return tuple(r) if r and 2 <= len(r) <= 8 else None


def _head(n):
    """从 n 里找核心食材词。返回 (词, 剩余文字)；并列候选无法取舍返回 (None, "")；没有返回 None。"""
    if _LEX is None:
        return None
    L = len(n)
    cands = []
    for i in range(L):
        for j in range(i + 2, min(L, i + 10) + 1):
            w = n[i:j]
            if w in _LEX and w not in STOP_NAMES and re.search(r"[一-鿿]", w):
                cands.append((len(w), j == L, i == 0, w, i, j))
    if not cands and L >= 4 and n[-1] in SINGLE_HEAD and n[-1] in _LEX:
        cands.append((1, True, False, n[-1], L - 1, L))
    if not cands:
        return None
    cands.sort(reverse=True)
    ln, _, _, w, i, j = cands[0]
    ties = [c for c in cands if c[0] == ln and (c[5] <= i or c[4] >= j) and ln >= 2]      # 同样长、互不重叠的另一个候选
    if ties:
        return None, ""
    return w, (n[:i] + " " + n[j:]).strip()


# ---------------------------------------------------------------- 工具函数
def _item(raw):
    return {"raw": raw, "name": "", "qty": None, "qty_low": None, "qty_high": None, "unit": None,
            "qty_type": "none", "g_est": None, "optional": False, "alternatives": [], "note": "",
            "modifiers": [], "form": "", "brand": "", "name_full": "", "head": "",
            "group": "", "flags": [], "status": "ok", "kcal": None}


def to_simplified(s):
    if _OCC is not None:
        try:
            return _OCC.convert(s)
        except Exception:
            pass
    return "".join(TRAD.get(c, c) for c in s)


def _collapse_spaced(s):
    """“少 许 全 蛋 液” → “少许全蛋液”：多数 token 是单个汉字时去掉空格；“葱 姜 蒜 盐”这类真·多食材不动。"""
    toks = s.split(" ")
    if len(toks) < 3:
        return s
    single = [bool(re.fullmatch(r"[一-鿿\d]", t)) for t in toks]
    n_cjk = sum(1 for t in toks if re.fullmatch(r"[一-鿿]", t))
    if sum(single) / len(toks) < 0.8 or all(t in SINGLE_OK for t in toks):
        return s
    joined = "".join(toks)
    vague = re.match(VAGUE_WORDS, joined) or re.search(VAGUE_WORDS + "$", joined) or re.match(rf"^{NUM}\s*{UNIT}", joined)
    if n_cjk >= (3 if vague else 4):
        return joined
    return s


def normalize(s):
    s = unicodedata.normalize("NFKC", s).replace("⁄", "/")
    s = to_simplified(s.replace("　", " "))
    return _collapse_spaced(re.sub(r"[ \t]+", " ", s).strip())


def _add_note(it, text):
    text = (text or "").strip(" ;")
    if text:
        it["note"] = (it["note"] + ";" + text).strip(";")


def _set_qty(it, q1, q2, unit, rest):
    """把数量写入条目。中文数字必须带单位，避免把“三文鱼”“五花肉”“八角”误切。"""
    if unit is None and (not re.fullmatch(ARAB, q1) or (rest[:1] != "" and rest[:1] in "%号度种层")):
        return False
    low, high = num_range(q1)
    if q2:
        high = num_val(q2)
    if low is None and high is None and q1 not in VAGUE_QTY:
        return False
    it["qty_low"], it["qty_high"] = low, high
    if low is None:
        it["qty_type"] = "vague"
    else:
        it["qty_type"] = "range" if high is not None else "exact"
        it["qty"] = (low + high) / 2 if high is not None else low
    if unit:
        u, lo, hi = canon_unit(unit, low, high)
        it["unit"] = u
        it["qty_low"], it["qty_high"] = (round(lo, 6) if lo is not None else None), (round(hi, 6) if hi is not None else None)
        if lo is not None:
            it["qty"] = round((lo + hi) / 2 if hi is not None else lo, 6)
    else:
        it["flags"].append("unit_missing")
    return True


def _is_comment(name):
    """名称本身像一句话而不是食材。"""
    if not name or not re.search(r"[一-鿿A-Za-z]", name):
        return True
    if name[0] in "#》*":
        return True
    if len(name) > 20 or COMMENT_HINT.search(name) or re.search(r"[!?]", name):
        return True
    return False


def _has_leading_qty(x):
    x = x.strip()
    return bool(re.match(ARAB, x) or re.match(rf"^{CNUM}\s*{UNIT}", x) or re.match(VAGUE_WORDS, x))


def _split_segments(s):
    s = re.sub(r"(?<=[^\s#])#(?=[^\s#])", "、", s)                      # 糖#醋#料酒
    s = re.sub(r"(?<!\d)\+|\+(?!\d)", "、", s)                          # 1个蛋黄+1/3个蛋清
    s = s.replace("・", "、")
    ms = list((CONCAT if re.match(rf"^(?:{ARAB}|{CNUM}\s*{UNIT}|{VAGUE_WORDS})", s) else CONCAT_N).finditer(s))
    if len(ms) >= 2:                                                   # 胡萝卜15克火腿30克 / 酱油40克蚝油20克水（最后一个没写数量）
        joined = "".join(m.group(0) for m in ms)
        if joined == s:
            return [m.group(0) for m in ms]
        if s.startswith(joined) and re.fullmatch(r"[一-鿿]{1,6}", s[len(joined):].strip()):
            return [m.group(0) for m in ms] + [s[len(joined):].strip()]
    if re.match(rf"^(?:{ARAB}|{CNUM}\s*{UNIT})", s):                    # 一小勺盐一小勺糖：数量在前的连写
        QF = re.compile(rf"((?:约|大约)?(?:{ARAB}|{CNUM})\s*{UNIT}半?)((?!约|大约)[^\d,;，；、]+?)(?=(?:约|大约)?(?:{ARAB}|{CNUM})\s*{UNIT}|$)", re.I)
        qs = list(QF.finditer(s))
        if len(qs) >= 2 and "".join(m.group(0) for m in qs) == s:
            return [m.group(0) for m in qs]
    parts = [p.strip() for p in re.split(r"[,;，；、。&]", s) if p.strip()]
    merged_parts, i = [], 0
    while i < len(parts):                                              # “一小勺”“#”“抹茶粉”：只有数量的段并给下一段
        p = parts[i]
        if i + 1 < len(parts) and re.fullmatch(rf"(?:约|大约)?{NUM}\s*{UNIT}半?|{VAGUE_WORDS}", p, re.I) \
                and not _has_leading_qty(parts[i + 1]):
            merged_parts.append(p + parts[i + 1])
            i += 2
        else:
            merged_parts.append(p)
            i += 1
    out = []
    NF = re.compile(rf"\s*([^\d\s,;，；、。&]{{1,10}}?)\s*((?:约|大约)?{NUM}(?:\s*{SEP}\s*{NUM})?\s*{UNIT}半?)(?=\s|$)", re.I)
    for p in merged_parts:
        toks = re.findall(r"[^\d\s,;，；、。&]+\s*\d+(?:\.\d+)?(?=\s|$)", p)
        if len(toks) >= 2 and re.fullmatch(r"(?:[^\d\s,;，；、。&]+\s*\d+(?:\.\d+)?\s*)+", p):   # 橄榄油25 山药粉20 高粉250：名称后面跟没单位的数字
            out.extend(t.strip() for t in toks)
            continue
        pos, pairs = 0, []                                              # “鸡蛋 2个”“花甲 1斤 八角 1个”：名称在前、数量在后，整段都是这种写法才改写
        while pos < len(p):
            mm = NF.match(p, pos)
            if not mm:
                break
            pairs.append(mm.group(2).strip() + mm.group(1).strip())
            pos = mm.end()
        if pairs and pos >= len(p) and (len(pairs) >= 2 or re.search(r"\s", p.strip())):
            out.extend(pairs)
            continue
        sub = re.split(rf"\s{{2,}}|(?<=[^\d\s])\s+(?={NUM}\s*{UNIT})", p)
        merged = []
        for x in sub:                                                   # 末尾孤立数字并回前一段
            if merged and re.fullmatch(r"\d+(?:\.\d+)?", x.strip()):
                merged[-1] += " " + x.strip()
            else:
                merged.append(x)
        for x in merged:
            if not re.search(r"\d", x) and len(x) > 3 and re.search(r"[及和与]", x):   # 蒜及xx
                out.extend(y for y in re.split(r"[及和与]", x) if y.strip())
            else:
                out.append(x)
    return out


# ---------------------------------------------------------------- 单段解析
def _parse_segment(seg, base):
    it = dict(_item(seg), **{k: (list(v) if isinstance(v, list) else v) for k, v in base.items()})
    it["flags"] = list(base.get("flags", []))
    s = seg.strip()

    m = KV1.match(s)                                                    # 盐：5克
    if m:
        s = m.group("q") + m.group("n")

    if OPTIONAL_RE.search(s):
        it["optional"] = True
        s = OPTIONAL_RE.sub("", s).strip()
    s = FILLER_RE.sub("", s)
    s = re.sub(r"^(?:或者|或|及|和|与)\s*", "", s)

    prices = [m.group(0).strip("的 ") for m in PRICE_RE.finditer(s)]    # 大概6元左右鱼腩 / 25块钱的牛肉53一斤
    if prices:
        _add_note(it, "价格:" + "/".join(prices))
        it["flags"].append("price")
        s = PRICE_RE.sub("", s).strip()

    while True:
        m = VAGUE_PREFIX.match(s)
        if not m or m.end() == 0:
            break
        it["qty_type"] = "vague"
        s = s[m.end():]
    if it["qty_type"] == "vague" and s:                                   # 适量克盐 / 若干个鸡蛋：数量词后面残留的单位
        m = LEAD_UNIT.match(s)
        if m and not any(s.startswith(e) for e in LEAD_UNIT_EXCEPT) and not m.group("q"):
            it["unit"] = canon_unit(m.group("unit"), None, None)[0]
            it["flags"].append("unit_stray")
            s = m.group("rest")

    m = SIZE_DESC.match(s)
    if m:
        _add_note(it, m.group(0))
        s = s[m.end():]

    rest = s
    if it["qty_type"] == "none":
        z = ZHENG.match(s)
        m = FRAC_CN.match(s)
        if z:                                                           # 整个蒜
            it["qty"], it["qty_low"], it["qty_type"] = 1.0, 1.0, "exact"
            it["unit"] = z.group("unit")
            rest = z.group("rest")
        elif m and num_val(m.group("den")) and num_val(m.group("num")) is not None:
            v = num_val(m.group("num")) / num_val(m.group("den"))
            it["qty_low"], it["qty"], it["qty_type"] = None, v, "exact"
            if m.group("unit"):
                it["unit"], it["qty"], _ = canon_unit(m.group("unit"), v, None)
            rest = m.group("rest")
        else:
            m = PREFIX.match(s)
            if m and _set_qty(it, m.group("q1"), m.group("q2"), m.group("unit"), m.group("rest")):
                rest = m.group("rest")
                if m.group("unit"):
                    ub = m.group("unit")[-1]                            # 一勺勺郫县豆瓣 / 10克克盐 / 3片片姜
                    if rest[:1] == ub.lower() or rest[:1] == ub:
                        if len(rest) > 1 and rest[:2] != "个头":
                            rest = rest[1:]
                    if rest.startswith("半") and it["qty"] is not None and it["unit"] not in ("g", "ml"):   # 一勺半
                        it["qty"] += 0.5
                        rest = rest[1:]
                        if len(rest) > 1 and rest[:1] == ub:                # 2片半片鸭
                            rest = rest[1:]
                    if it["unit"] == "g" and rest[:1] == "克" and len(rest) > 1:   # 300g克淡奶油
                        rest = rest[1:]
                    if rest[:1] == "儿" and len(rest) > 2 and not rest.startswith("儿菜"):   # 一小块儿火锅底料
                        rest = rest[1:]
            else:
                m = LEAD_UNIT.match(s)
                if m and not any(s.startswith(e) for e in LEAD_UNIT_EXCEPT):
                    rest = m.group("rest")                              # 克猪肉 / 根小葱 / 个鸡蛋3 / 克低筋面粉 77
                    q = m.group("q")
                    if not q:
                        t = re.search(r"\s*(\d+(?:\.\d+)?)\s*$", rest)
                        if t and rest[:t.start()].strip():
                            q, rest = t.group(1), rest[:t.start()]
                    if q:
                        q1, q2 = (q.split("/") if re.fullmatch(r"\d+/\d+", q) else (q, None))
                        _set_qty(it, q1, q2, m.group("unit"), rest)
                    else:
                        u, _, _ = canon_unit(m.group("unit"), None, None)
                        it["unit"], it["qty_type"] = u, "unit_only"
                        it["flags"].append("qty_missing")
                elif re.match(r"^(?:根部|茎部|叶子|头部|尾部|顶部|底部|上部|下部)\d", s) and MIDDLE.match(s) \
                        and _set_qty(it, MIDDLE.match(s).group("q"), None, MIDDLE.match(s).group("unit"), MIDDLE.match(s).group("rest")):
                    mid = MIDDLE.match(s)                                # 根部2根青蒜：前面的部位词是备注
                    _add_note(it, mid.group("pre"))
                    rest = mid.group("rest")
                else:
                    t = TRAIL.match(s)                                   # 琵琶鸡腿一个 / 大料2粒 / 糖粉15g奶油装饰
                    if t and _set_qty(it, t.group("q1"), t.group("q2"), t.group("unit"), ""):
                        tail = t.group("tail").strip()
                        if tail and not tail.endswith("的") and not re.match(ARAB, t.group("q1")) and re.search(r"[\u4e00-\u9fff]{2}", tail):
                            _add_note(it, t.group("name"))              # 母鸡味一个家乐浓汤宝：中文数字后面跟的才是食材
                            rest = tail
                        else:
                            rest = t.group("name")
                            _add_note(it, tail)
                    else:
                        v = VAGUE_TAIL.match(s)
                        if v:
                            it["qty_type"] = "vague"
                            rest = v.group("name")
                        else:                                             # 兜底：数量夹在中间，如“母鸡味一个家乐浓汤宝”
                            mid = MIDDLE.match(s)
                            if mid and _set_qty(it, mid.group("q"), None, mid.group("unit"), mid.group("rest")):
                                _add_note(it, mid.group("pre"))
                                rest = mid.group("rest")

    # 次级规格：60g一块哈密瓜 / 1条约500克鲈鱼 / 5ml/5ml酱油
    for _ in range(2):
        m = SECOND.match(rest)
        if not m:
            break
        u, lo, hi = canon_unit(m.group("unit"), num_val(m.group("q1")), None)
        if lo is not None and u == "g" and it["unit"] != "g":
            it["g_est"] = lo
        elif lo is not None:
            _add_note(it, f"{m.group('q1')}{m.group('unit')}")
        rest = m.group("rest")

    name = rest
    m = USE_PREFIX.match(name)                                          # 最后装盘用番茄酱 / 点缀使用黑芝麻
    if m and not name.startswith("食用"):
        _add_note(it, m.group("u"))
        name = m.group("n")
    m = re.match(r"^((?:刷|撒|淋|蘸|裹|装饰|点缀|表面)[^的]{0,5}的)(.+)$", name)
    if m:
        _add_note(it, m.group(1)[:-1])
        name = m.group(2)
    name = re.sub(r"^(?:的量)", "", name)
    mp_ = re.match(r"^(\d+(?:\.\d+)?)\s*%\s*(?=.{2,})", name)                # 10%无盐黄油 / 100%可可液块：浓度进备注
    if mp_:
        _add_note(it, mp_.group(1) + "%")
        name = name[mp_.end():]
    mv = re.match(rf"^(.+?)({VAGUE_WORDS})$", name)                  # 面粉随便 / 牛奶就好
    if mv:
        name = mv.group(1)
        if it["qty_type"] == "none":
            it["qty_type"] = "vague"
    name = re.sub(r"^(?:或者|或|及|和|与|各(?![种类])|每(?![种样]))(?=.{2,})", "", name)
    if len(name) > 2:
        name = re.sub(r"(?:大约|大概|约|各|共)$", "", name)
    m = re.match(r"^([大中小])的(?=.{2,})", name)                            # 大的土豆
    if m:
        it["modifiers"].append(m.group(1))
        name = name[2:]
    for _ in range(2):                                                    # 切片葱 / 干辣椒切粒 / 去皮去骨鸡腿：做法词拿出去
        mp = re.match(rf"^({PREPW}+)(.+)$", name)
        if mp and (len(mp.group(2)) >= 2 or mp.group(2) in SINGLE_OK):
            it["form"] = it["form"] or mp.group(1)
            name = mp.group(2)
            continue
        ms_ = re.match(rf"^(.{{2,}}?)({PREPW}+)$", name)
        if ms_:
            it["form"] = it["form"] or ms_.group(2)
            name = ms_.group(1)
            continue
        break
    if len(name) > 2:
        name = re.sub(r"(?:大约|大概|约|各|共)$", "", name)
    if re.match(r"^(?:左右|上下)(?=.)", name):                          # 200克左右鸡皮
        name = name[2:]
        it["flags"].append("approx")
    name = re.sub(r"(?:以上|左右|上下|的量|即可)$", "", name)
    name = re.sub(r"^[\s,.:;/\-—~·*、。!！?？&+]+|[\s,.:;/\-—~·*、。!！?？]+$", "", name)
    m = re.match(r"^(.+?)[—–-]+\s*(.*(?:用|做|调|裹|刷|腌|撒|拌|装饰|表面).*)$", name)   # 白糖—蛋黄中用
    if m:
        name = m.group(1)
        _add_note(it, m.group(2))
    name = re.sub(r"^(?:可选|可不放|可不加|没有可不放)", "", name).strip()

    # 英文标签 / 英文修饰 / 英文释义：A鸡精、Baby西兰花、葡萄干Raisins、酸奶油 sour cream
    name = re.sub(r"^[A-Z]\s*[.、:]?\s*(?=[一-鿿]{2,})", "", name)
    m = re.match(r"^([A-Za-z][A-Za-z\s'\-]*?)\s*(?=[一-鿿]{2,})", name)
    if m:
        _add_note(it, m.group(1))
        name = name[m.end():]
    m = re.search(r"(?<=[一-鿿])\s*([A-Za-z][A-Za-z\s'\-]{2,})$", name)
    if m:
        _add_note(it, m.group(1))
        name = name[:m.start()].strip()

    m = re.fullmatch(r"([一-鿿]{2,}?)\s*([A-Z])", name)                  # 酥皮B：末尾的单个大写字母是分组标签
    if m:
        _add_note(it, "标签" + m.group(2))
        name = m.group(1)
    m = re.search(r"\s*(\d+(?:\.\d+)?)\s*人份$", name)                    # 100g意大利面1人份
    if m and len(name) > len(m.group(0)):
        _add_note(it, m.group(1) + "人份")
        name = name[:m.start()].strip()
    m = re.search(r"(?<![A-Za-z\d.])(\d{1,4}(?:\.\d+)?)$", name)           # 烤熟核桃200：数量在末尾、单位丢了
    if m and len(re.findall(r"[\u4e00-\u9fff]", name[:m.start()])) >= 2:
        if it["qty_type"] == "none":
            _set_qty(it, m.group(1), None, None, "")
        else:
            _add_note(it, m.group(1))
        name = name[:m.start()].strip()

    while True:                                                           # 品牌与修饰词
        mb = BRAND_RE.match(name)
        m = mb or DESC_RE.match(name)
        if m and len(name) > len(m.group(0)):
            it["flags"].append("brand_or_desc:" + m.group(0))
            if mb:
                it["brand"] = m.group(0)
            else:
                it["modifiers"].append(m.group(0))
            name = name[m.end():]
        else:
            break
    name = re.sub(r"^(.{1,6})\1$", r"\1", name)                         # 鸡蛋鸡蛋

    m = re.match(r"^(?P<l>[一-鿿]{1,12})等(?P<r>.*)$", name)      # 葱姜等调味料 / 花椒大料桂皮等香料
    if m:
        name = m.group("l")
        _add_note(it, "等" + m.group("r"))
        it["flags"].append("etc")
    m = re.match(r"^(?P<d>[^的]{2,10})的(?P<n>[一-鿿]{1,8})$", name)   # 三肥七瘦的猪肉 / 蒸熟捣成泥的南瓜
    if m and not (_LEX and name in _LEX) and not COMMENT_HINT.search(m.group("d")):
        _add_note(it, m.group("d") + "的")
        name = m.group("n")
    if re.search(r"[:]", name):                                          # 雪媚娘皮:糯米粉
        a, _, b = name.rpartition(":")
        if b.strip():
            _add_note(it, a)
            name = b.strip()

    alts = [x for x in re.split(r"或者|或", name) if x.strip()]         # 细砂糖或绵白糖
    if len(alts) > 1:
        name, it["alternatives"] = alts[0].strip(), [x.strip() for x in alts[1:]]

    if it["note"] and OPTIONAL_RE.search(it["note"]):
        it["optional"] = True
    for a, b in re.findall(r"(\d+(?:\.\d+)?)\s*(?:[~-]\s*(\d+(?:\.\d+)?))?\s*(?:克|g)\b", it["note"]):   # 备注里的克数：(60g) (70~80克)
        if it["g_est"] is None and it["unit"] != "g":
            it["g_est"] = (float(a) + float(b)) / 2 if b else float(a)

    # 名称层面的多条目：葱姜 / 葱/姜 / 白糖 盐 / 海南辣椒酱 郫县豆瓣酱
    names = [name]
    if name in COMPOUND:
        names = COMPOUND[name]
    elif re.fullmatch(r"[葱姜蒜]{2,3}[末花丝片碎]?", name) and len(set(name.rstrip("末花丝片碎"))) == len(name.rstrip("末花丝片碎")):
        core = name.rstrip("末花丝片碎")                                  # 葱姜蒜末 / 姜葱蒜
        names = list(core)
        if len(core) < len(name):
            it["form"] = name[len(core):]
    elif re.fullmatch(r"[一-鿿]{1,10}(?:[/\s][一-鿿]{1,10})+", name):
        names = re.split(r"[/\s]", name)

    out = []
    for n in names:
        n = n.strip()
        if len(names) > 1 and COMMENT_HINT.search(n):                    # 猪油 不可少 不可代替：后面的是说明
            _add_note(it, n)
            continue
        if re.fullmatch(r"[A-Za-z][A-Za-z\s'\-]*", n):                    # 纯英文名：查英中表，查不到就按未知处理
            key = re.sub(r"\s+", " ", n.lower())
            if key in EN_SYN:
                n = EN_SYN[key]
            it["flags"].append("english")
        n = SYN.get(n, n)
        x = dict(it, name=n, flags=list(it["flags"]), alternatives=list(it["alternatives"]),
                 modifiers=list(it["modifiers"]))
        if len(names) > 1:
            x["flags"].append("shared_qty")
        out.extend(_finalize(x))
    return out


def _finalize(x):
    """给单个条目定状态；有词表时做阶段二（切分 / 抽核心词 / 标未知）。"""
    n = x["name"]
    me = EQUIP_RE.search(n)
    if (me or (_EXTRA_EQUIP and n.endswith(_EXTRA_EQUIP))) and not COMMENT_HINT.search(n):   # 带“需要/可以…”的是说明句，不是器具
        x["status"] = "equipment"
        x["flags"].append("equip:" + (me.group(0) if me else next(w for w in _EXTRA_EQUIP if n.endswith(w))))
        return [x]
    if len(n) <= 8 and n.endswith(("部分", "装饰", "主体")) and n not in (_LEX or ()):     # 馅料部分 / 表面装饰：分组说明，不是食材
        x["status"] = "comment"
        x["flags"].append("fragment")
        return [x]
    if n in STOP_NAMES or (len(n) == 1 and n in JUNK_CHARS and n not in SINGLE_FOODS and n not in SINGLE_OK):
        if n.strip():                                                    # 部分 / 其他 / 克：不是食材名，只是切剩下的碎片
            x["status"] = "comment"
            x["flags"].append("fragment")
            return [x]
    if len(n) == 1 and n in SINGLE_FOODS:                                # 梨、藕、桃：单字食材
        return [x]
    if len(n) == 1 and n not in SINGLE_OK and not (_LEX and n in _LEX) or re.fullmatch(r"[A-Za-z]", n):   # 或 / 到 / B：单字碎片或分组标签
        x["status"] = "comment"
        x["flags"].append("fragment")
        return [x]
    hinted = bool(COMMENT_HINT.search(n)) and len(n) <= 20 and not re.search(r"[!?#》]", n)
    if not n.strip() and x["qty_type"] in ("exact", "range", "unit_only"):    # 只有数量没有名字（1根，2片…）：不是注释，是没解析完
        x["status"] = "orphan_qty"
        x["flags"].append("qty_without_name")
        return [x]
    if _is_comment(n):
        if _LEX is not None and hinted and re.search(r"\d|[一二两三四五六七八九十]个", n):   # 3个其实我只放了2个鸡蛋：数量矛盾，不替它做主
            x["status"] = "suspect"
            x["flags"].append("sentence_with_qty")
            return [x]
        if _LEX is not None and hinted:                                  # 爱吃可以多放香菜：把食材捞出来
            h = _head(n)
            if h and h[0]:
                x["name"] = SYN.get(h[0], h[0])
                _add_note(x, h[1])
                x["flags"].append("comment_rescued")
                if x["qty_type"] == "none":
                    x["qty_type"] = "vague"
                return [x]
        x["status"] = "comment"
        if x["qty_type"] in ("exact", "range", "unit_only"):             # 判为注释却带数量：宁可标存疑，让人看一眼
            x["status"] = "suspect"
            x["flags"].append("comment_with_qty")
        return [x]
    if re.search(r"\d", n):
        x["flags"].append("digit_in_name")
        if len(n) > 6:
            x["status"] = "suspect"
        return [x]
    if _LEX is None:
        return [x]
    if "english" in x["flags"] and n not in _LEX:
        x["status"] = "unknown_name"
        return [x]
    if n in _LEX or SYN.get(n) in _LEX:
        return [x]
    mod, form, base = "", "", n                                           # 鲜香茅段 → 香茅 + modifiers[鲜] + form 段
    if n[0] in AMBIG_MODS and len(n) >= 3 and (n[1:] in _LEX or (n[-1] in FORMS and n[1:-1] in _LEX)):
        mod, base = n[0], n[1:]
    if base[-1:] in FORMS and len(base) >= 3 and base[:-1] in _LEX and base not in _LEX:
        form, base = base[-1], base[:-1]
    if mod or form:
        x["name"] = SYN.get(base, base)
        if mod:
            x["modifiers"].append(mod)
        x["form"] = form
        x["flags"].append("lexicon_form")
        return [x]
    seg = _segment(n)
    if seg:                                                              # 先看这个拆分靠不靠谱，不靠谱就不拆，交给下面“整词+核心词”
        drop = False
        if len(seg) == 2:
            bnd = len(seg[0])                                            # 干辣椒油：跨边界还有个更大的词（辣椒油），说明不是两个食材
            drop = any(n[a_:e_] in _LEX for a_ in range(bnd) for e_ in range(bnd + 1, len(n) + 1) if (a_, e_) != (0, len(n)) and e_ - a_ >= 2)
            drop = drop or len(seg[0]) == 1                              # 油豆腐：开头单字多半是修饰，不是单独的食材
            drop = drop or not (all(w in SEASONING for w in seg) or seg[-1] in ("盐", "糖"))   # 两个词没写分隔符：只有“调料+调料”或“…+盐/糖”才当并列，其余（巧克力曲奇）当整词
            drop = drop or (len(seg[1]) == 1 and seg[1] in "油醋椒酒")           # 椰子油 / 苹果醋 / 小米椒：这是整词，不是“椰子+油”
            drop = drop or bool(_LEXC and not all(_LEXC.get(w, 0) >= 2000 or w in SINGLE_OK for w in seg))   # 两个词里有不常见的
        if x["qty_type"] in ("exact", "range") and not all(len(w) == 1 and w in SINGLE_OK for w in seg[1:]):
            drop = True                                                  # 带具体数量的一行，只允许把末尾的单字调料（盐、糖）拆出去
        if x["qty_type"] == "exact" and x["unit"] and len(x["unit"]) <= 2 and seg[-1].endswith(x["unit"][-1]):
            drop = True                                                  # 1块蜂蜜苹果咖喱块：单位正好是最后一个词的结尾，是一个整体商品
        if drop:
            x["flags"].append("split_declined")
            seg = None
    if seg:                                                              # 八角花椒桂皮干辣椒
        outs = []
        for k, w in enumerate(seg):
            y = dict(x, name=SYN.get(w, w), flags=list(x["flags"]) + ["lexicon_split"],
                     alternatives=list(x["alternatives"]))
            if k > 0 and x["qty_type"] in ("exact", "range", "unit_only"):   # 十几只基围虾盐：数量只属于第一个
                y.update(qty=None, qty_low=None, qty_high=None, unit=None, qty_type="none", g_est=None)
                y["flags"].append("qty_not_shared")
            elif len(seg) > 1:
                y["flags"].append("shared_qty")
            outs.append(y)
        return outs
    h = _head(n)
    why = ""
    if h and h[0]:                                                       # 高筋面粉金像牌 / 丹丹豆瓣酱：前后缀是品牌/做法，取核心词，原样留在备注
        word, remain = h
        i = n.find(word)
        pre, suf = n[:i].strip(), n[i + len(word):].strip()

        def has_food(t):                                                 # 这段文字里还藏着别的食材吗
            return any(ch in SINGLE_OK for ch in t) or any(t[a_:b_] in _LEX for a_ in range(len(t)) for b_ in range(a_ + 2, len(t) + 1))
        pre_prep = bool(pre) and ((pre[0] in PREP_VERBS and len(pre) <= 2) or bool(re.fullmatch(rf"{PREPW}+", pre)))
        suf_ok = (not suf) or suf in FORMS or suf[0] in PREP_VERBS or bool(re.fullmatch(rf"{PREPW}+", suf)) or \
            (len(suf) >= 3 and not has_food(suf))                         # 后面还藏着别的食材（米大小盐）就不拆
        if len(word) == 1:                                               # 单字核心词（水、蒜…）：只有前面是做法词才拆，枣水≠水
            pre_ok = (not pre) or pre_prep
        else:
            pre_ok = (not pre) or pre_prep or pre.endswith("味") or (len(pre) >= 2 and not has_food(pre))   # 奶油芝士≠芝士
        if suf_ok and pre_ok:
            x["flags"].append("lexicon_head")
            x["name_full"] = n
            x["name"] = SYN.get(word, word)
            _add_note(x, remain)
            if len(remain) > 2 * len(word) + 2:
                x["status"] = "suspect"
            return [x]
        why = "head_candidate:" + word
    elif h:
        why = "head_ambiguous"
    we = _end_head(n)                                                    # 椰子油 / 巧克力曲奇 / 红彩椒：词尾是已知食材词，整个短语当食材，name 不截断，核心词记在 head
    if we and len(we) < len(n) <= 7 and not re.search(r"[的了]|\d", n) and not COMMENT_HINT.search(n):
        pre = n[:-len(we)]
        if len(we) >= 2 or pre in _LEX or (len(pre) >= 3 and _segment(pre)):
            x["head"] = we
            x["flags"].append("compound_head")
            return [x]
    if why:
        x["flags"].append(why)
    x["status"] = "unknown_name"
    return [x]


def _end_head(n):
    """n 的末尾是不是一个已知食材词（至少 2 字，或单字核心词）。"""
    L = len(n)
    for k in range(min(L - 1, 8), 0, -1):
        w = n[L - k:]
        if k >= 2 and w in _LEX and w not in STOP_NAMES:
            return w
        if k == 1 and w in SINGLE_HEAD and w in _LEX:
            return w
    return None


# ---------------------------------------------------------------- 入口
def parse_ingredient(raw):
    it0 = _item(raw)
    if not isinstance(raw, str) or not raw.strip():
        it0["status"] = "empty"
        return [it0]
    lines = [x.strip() for x in re.split(r"[\r\n]+", raw) if x.strip()]
    if len(lines) > 1:                                                   # 一个字符串里塞了多行：逐行解析
        qonly = re.compile(rf"^(?:约|大约)?\s*(?:{NUM}(?:\s*{SEP}\s*{NUM})?\s*(?:{UNIT})?半?|{VAGUE_WORDS})$", re.I)
        pieces, pend = [], None                                          # “水\n150g\n酵母\n3g”：名称和数量分行写，两行并一条
        for ln in lines:
            isq = bool(qonly.match(normalize(ln)))
            if pend is None:
                pend = (isq, ln)
            elif not pend[0] and isq:
                pieces.append(pend[1] + " " + ln)
                pend = None
            elif pend[0] and not isq:
                pieces.append(ln + " " + pend[1])
                pend = None
            else:
                pieces.append(pend[1])
                pend = (isq, ln)
        if pend is not None:
            pieces.append(pend[1])
        return [y for x in pieces for y in parse_ingredient(x)]
    had_emoji = bool(EMOJI_RE.search(raw))
    s = EMOJI_RE.sub("", re.sub("(\\d)\ufe0f?\u20e3", r"\1", normalize(raw))).strip()      # 1️⃣片姜：键帽数字还原成普通数字
    marks = list(re.finditer(r"(?<![\d.])(\d{1,2})\s*[。．、](?=[^\d\s])", s))
    if len(marks) >= 2 and marks[0].start() == 0:                         # 1。高筋面粉300克2。奶粉15克：行内编号，按编号切开
        cuts = [m.start() for m in marks] + [len(s)]
        return [y for a_, b_ in zip(cuts, cuts[1:]) for y in parse_ingredient(s[a_:b_])]
    s = re.sub(r"^\d{1,2}\s*[、.．。)）]\s*(?=[^\d\s])", "", s)
    s = re.sub(r"([一二两三四五六七八九十]+|\d+)分之([一二两三四五六七八九十]+|\d+)",            # 三分之一 → 1/3
               lambda m: (f"{num_val(m.group(2)):g}/{num_val(m.group(1)):g}" if num_val(m.group(1)) and num_val(m.group(2)) is not None else m.group(0)), s)
    s = re.sub(r"(?<![A-Za-z])[Oo][Rr](?![A-Za-z])", "或", s) if re.search(r"[一-鿿]\s*[Oo][Rr]\s*[一-鿿]", s) else s   # 粽叶or芦苇叶               # “1、排骨：约1斤。”去掉序号
    s = re.sub(r"(\d+)\s*又\s*(\d+)/(\d+)", lambda m: str(int(m.group(1)) + int(m.group(2)) / int(m.group(3))) if int(m.group(3)) else m.group(0), s)   # 1又1/2磅
    s = re.sub(rf"(\d+)\s+(\d+)/(\d+)(?=\s*{UNIT})", lambda m: str(int(m.group(1)) + int(m.group(2)) / int(m.group(3))) if int(m.group(3)) else m.group(0), s)   # 1 1/2杯
    s = re.sub(r"^[一1]个人[量份]?", "1人份", s)                               # 一个人量挂面
    s = re.sub(r"^1点点?(?=[^\d])", "一点点", s)                                # 1点点味精
    notes = [n[1:-1].strip() for n in NOTE_RE.findall(s)]
    s = NOTE_RE.sub("", s).strip()
    m = re.search(r"[(\[【「]([^)\]】」]*)$", s)                           # 干红辣椒（小朝天：括号没闭合
    if m:
        if m.group(1).strip():
            notes.append(m.group(1).strip())
        s = s[:m.start()].strip()
    base = {"note": ";".join(n for n in notes if n)}

    if not s:
        it0.update(status="header" if notes else "empty", name=notes[0] if notes else "")
        return [it0]
    m = NUTRI.match(s)                                                   # #米饭 每份108大卡
    if m:
        it0.update(name=SYN.get(m.group("n"), m.group("n")), kcal=float(m.group("k")), note=s.lstrip("#").strip(),
                   flags=["nutrition_note"])
        return [it0]
    if re.match(r"^\d+\s*:\s*\d+", s):
        it0.update(status="ratio", name=s)
        return [it0]
    s_bare = re.sub(r"^[#＃■□●◆◇★☆▶▷◎○・*\-—=\s]+|[#■□●◆◇★☆▶▷◎○*=\s:：]+$", "", s)       # “#主料”“★调味料★”：去掉装饰符再判标题
    if s_bare and s_bare != s and len(s_bare) <= 10 and (HEADER_RE.match(s_bare) or s_bare in HEADER_WORDS):
        it0.update(status="header", name=s_bare)
        return [it0]
    if s.endswith(":") or HEADER_RE.match(s) or (had_emoji and not re.search(r"\d", s) and not re.search(rf"{NUM}\s*{UNIT}", s)):
        it0.update(status="header", name=s.rstrip(":"))
        return [it0]
    m = LABEL_RE.match(s)
    if m:
        s = m.group("rest")
    s = s.rstrip("。.；;").strip()
    if not s:                                  # 只有标点，如 "。" "." ";"
        it0["status"] = "empty"
        return [it0]
    m = re.match(r"^#\s*([^#\d]{1,8}?)\s*#\s*(.+)$", s)                 # #酱汁#油酥 → 标题；#面团#高筋面粉100克 → 去掉标签
    if m:
        if _has_leading_qty(m.group(2)) or re.search(rf"{NUM}\s*{UNIT}", m.group(2)):
            s = m.group(2).strip()
        else:
            it0.update(status="header", name=m.group(1) + "·" + m.group(2).strip())
            return [it0]
    m = re.fullmatch(r"#\s*([一-鿿]{1,8})", s)                              # #麻薯 / #巧克力奶油：短标签当标题（词表里有这个词则当食材）
    if m and not COMMENT_HINT.search(m.group(1)) and not re.search(r"[的了吗么吧啊呢很超太真]", m.group(1)) and not (_LEX and m.group(1) in _LEX):
        it0.update(status="header", name=m.group(1))
        return [it0]
    m = re.fullmatch(r"#\s*([一-鿿]{1,6}[-—–][一-鿿]{1,6})", s)               # #海盐奶盖-芝士酱：分组标题
    if m and not COMMENT_HINT.search(m.group(1)):
        it0.update(status="header", name=m.group(1))
        return [it0]
    m = re.fullmatch(r"#\s*([^#\d]{1,12}?)\s*#", s)                      # #面酱# → 面酱
    if m:
        s = m.group(1).strip()
    multi = False
    if "。" in s:
        first, _, tail = s.partition("。")                                # 砂糖1/3勺。把砂糖放在料酒里融化：前半句是食材，后半句是备注
        if tail.strip() and len(first) <= 20 and re.search(rf"{NUM}\s*{UNIT}|{VAGUE_WORDS}", first) \
                and not re.search(rf"{NUM}\s*{UNIT}", tail.split("。")[0]):
            s = first.strip()
            base["note"] = (base["note"] + ";" + tail.strip()).strip(";")
            base["flags"] = ["trailing_comment"]
    if "。" in s:                                                        # 全麦粉二百克。普通面粉四百克：每段都带数量才是多食材
        ps = [x for x in s.split("。") if x.strip()]
        multi = len(ps) >= 2 and all(re.search(rf"{NUM}\s*{UNIT}|{VAGUE_WORDS}", x) for x in ps)
    if not s.strip():
        it0["status"] = "empty"
        return [it0]
    if s[0] in "#》" or re.search(r"[!?]", s) or (len(s) > 12 and re.search(r"[。！？]", s) and not multi):
        it0.update(status="comment", name=s[:30])
        return [it0]

    if "※" in s:                                                         # 味噌1勺※此处需要…：※ 后面是注释
        s, _, tail = s.partition("※")
        s = s.strip()
        base["note"] = (base["note"] + ";" + tail.strip()).strip(";")
        if not s:
            it0.update(status="comment", name=tail.strip()[:30])
            return [it0]
    equiv = None
    m = re.match(r"^(.+?)\s*[≒≈=]\s*(.+)$", s)                          # 味淋1勺≒白料酒1勺：右边是等价替代
    if m and len(m.group(1)) > 1:
        s, equiv = m.group(1).strip(), m.group(2).strip()
    s = re.sub(rf"(?<![\d一二两三四五六七八九十])([\d一二两三四五六七八九]{{1,2}})\s*[、,，]\s*([\d一二两三四五六七八九]{{1,2}})(?=\s*{UNIT})",
               r"\1-\2", s)                                                # 3、4片姜 → 3-4片姜
    m = RATIO_AB.match(s)                                                # 花米与长粒米1:1
    if m:
        parts = [int(m.group(g)) for g in ("a", "b", "c") if m.group(g)]
        names = re.split(r"[与和及跟]", m.group("names"))
        if len(names) == len(parts):
            outs = []
            for n, p in zip(names, parts):
                x = _item(raw)
                x.update(name=SYN.get(n, n), qty=float(p), qty_type="ratio", unit="份", note=base["note"],
                         flags=["ratio:" + ":".join(map(str, parts))])
                outs.extend(_finalize(x))
            return outs

    m = KV2.match(s)                                                     # 葱:适量老抽:一勺半
    if m:
        segs = [m.group("q1") + m.group("n1"), m.group("q2") + m.group("n2")]
    else:
        segs = _split_segments(s)
    results = []
    for k, seg in enumerate(segs):
        if k > 0 and results and results[-1]["status"] == "ok" and not re.search(r"\d", seg) and PREP_SEG.match(seg) \
                and not seg.startswith("切达") and not (_LEX and seg in _LEX):   # 冬瓜：2-3斤，连皮切大块 → 做法进备注
            _add_note(results[-1], seg)
            continue
        results.extend(_parse_segment(seg, base))
        base = {"note": ""}                    # 括号备注只挂在第一段
    if equiv and results:
        alts = [y["name"] for y in parse_ingredient(equiv) if y["status"] == "ok" and y["name"]]
        results[0]["alternatives"] = list(results[0]["alternatives"]) + alts
        _add_note(results[0], "≒" + equiv)
        results[0]["flags"].append("equivalent")
    return results or [it0]


def scan_terms(text, min_len=2):
    """在一段原文里，按词表从左到右取最长匹配，返回里面出现的食材词（不要求结构化）。
    用在没解析出来的行上：整行解析失败，也能知道这道菜“提到了”哪些食材。"""
    if _LEX is None or not isinstance(text, str):
        return []
    out, i, L = [], 0, len(text)
    while i < L:
        hit = None
        for j in range(min(L, i + 10), i + min_len - 1, -1):
            w = text[i:j]
            if w in _LEX and w not in STOP_NAMES and re.search(r"[一-鿿]", w):
                hit = w
                break
        if hit:
            out.append(hit)
            i += len(hit)
        else:
            i += 1
    return out


def parse_recipe_ingredients(lines):
    """解析一道菜的全部食材行；标题行（如“蛋白糖：”）作为后续条目的 group。"""
    group, out = "", []
    for line in lines or []:
        items = parse_ingredient(line)
        whole = " | ".join(f"{y['name']}{'' if y['qty'] is None else ('%g' % y['qty'])}{y['unit'] or ''}" for y in items if y["status"] != "header")
        for it in items:
            it["line_out"] = whole                                       # 同一原文行的整体解析结果，复核时能看到“拆成了什么”
            if it["status"] == "header":
                group = it["name"]
                continue
            it["group"] = group
            out.append(it)
    return out
