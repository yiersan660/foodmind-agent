"""检索压力测试：模拟真实用户的“脏”查询。全部自动生成、固定随机种子，正确答案现成，不需要人工标注。
可检索的（有正确答案）：
  打错字   “红烧排谷怎么做”      拼音输入法同音错字（只替换 1 个字）
  口语噪声 “紅燒肉咋整啊😂”     繁体 + 口语 + 表情
  长句     “周末朋友来家里，想做个红烧排骨，怎么弄比较好吃？”
  简称     “烧排骨怎么做”        菜名去掉第一个字
  长尾菜名 “铸铁锅一锅鲜怎么做”  知识库里只出现一次的菜名（品牌、怪名字）
应拒答的（库里没有 / 和做菜无关）：
  库外菜   “开水白菜怎么做”      知识库里确认没有的名菜
  无关问题 “自行车链条掉了怎么修”"""
import random, collections, re
from .normalize import canon, T2S

S2T = {v: k for k, v in T2S.items()}
TYPO = {"骨": "谷", "鸡": "机", "蛋": "旦", "茄": "伽", "炖": "顿", "焖": "闷", "糖": "唐", "醋": "错", "椒": "焦", "煲": "包",
        "卤": "鲁", "酱": "将", "粥": "周", "烧": "少", "炒": "吵", "豉": "鼓", "蘑": "磨", "腩": "南", "烤": "考", "汁": "支",
        "扒": "爸", "棒": "傍", "螃": "庞", "虾": "瞎"}
SCENES = ["周末朋友来家里", "今天晚上一个人吃", "老婆生日", "第一次下厨", "孩子嘴挑", "家里来客人了", "减肥期间"]
FILLERS = ["怎么弄比较好吃？", "求个靠谱做法", "有什么诀窍吗", "步骤详细点", "新手能做吗？"]
# 库里确认没有的名菜。第一版里的“墨西哥塔可、匈牙利炖牛肉、金陵盐水鸭、德国猪肘、扒羊肉条”在库里其实有近似写法
# （墨西哥肉酱塔可、匈牙利红酒炖牛肉、盐水鸭、德式烤猪肘、扒羊脸（羊肉条）），是标注错误，已移除。
OUT_DISHES = ["开水白菜", "叫花鸡", "鱼翅羹", "法式蜗牛", "意式烩饭", "土耳其烤肉", "英式炸鱼薯条",
              "秘鲁柠檬鱼", "松露意面", "龙虾刺身", "燕窝炖雪蛤", "将军过桥"]
OFF_TOPIC = ["自行车链条掉了怎么修", "明天悉尼天气怎么样", "怎么写一封求职信", "Python 列表怎么排序", "电脑开不了机怎么办",
             "推荐一部好看的电影", "怎么学好英语口语", "信用卡账单怎么分期", "猫咪不吃饭怎么办", "怎么给手机贴膜",
             "附近有什么好玩的地方", "如何提高睡眠质量", "租房合同要注意什么", "怎么学会游泳", "股票怎么开户",
             "护照过期了怎么续", "怎么去除衣服上的油渍", "孩子发烧怎么办", "汽车保养多久一次", "如何练习书法"]


def to_trad(s):
    return "".join(S2T.get(c, c) for c in s)


def build_stress(recs, seed=0):
    rnd = random.Random(seed)
    by_name = collections.defaultdict(set)
    for r in recs:
        by_name[canon(r.get("name") or "")].add(r["id"])
    names = list(by_name)
    Q = []

    def rel_for(n, rid):
        return {rid} | {i for nm in names if n in nm for i in by_name[nm]}

    for r in recs:
        if r.get("source") != "howtocook":
            continue
        n = canon(r.get("name") or "")
        if len(n) < 2:
            continue
        rel = rel_for(n, r["id"])
        pos = [i for i, c in enumerate(n) if c in TYPO]
        if pos:
            i = rnd.choice(pos)
            Q.append(("打错字", f"{n[:i]}{TYPO[n[i]]}{n[i + 1:]}怎么做", rel))
        Q.append(("口语噪声", f"{to_trad(n)}{rnd.choice(['咋整啊😂', '咋做呀🤔', '怎么搞哦～', '求教程🙏'])}", rel))
        Q.append(("长句", f"{rnd.choice(SCENES)}，想做个{n}，{rnd.choice(FILLERS)}", rel))
        if len(n) >= 4:
            Q.append(("简称", f"{n[1:]}怎么做", rel_for(n[1:], r["id"]) | rel))
    # 长尾：知识库里只出现一次、5~12 个字的菜名
    uniq = sorted(nm for nm, ids in by_name.items() if len(ids) == 1 and 5 <= len(nm) <= 12 and re.search(r"[一-鿿]{3}", nm))
    for nm in rnd.sample(uniq, min(300, len(uniq))):
        Q.append(("长尾菜名", f"{nm}怎么做", set(by_name[nm])))
    for d in OUT_DISHES:
        Q.append(("库外菜", f"{d}怎么做", set()))
    for x in OFF_TOPIC:
        Q.append(("无关问题", x, set()))
    return Q
