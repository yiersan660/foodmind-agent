"""问题目录：回答可能出的每一种问题占一行，写清楚它算什么、出了怎么办。
原来散在 consistency.py（退回还是只记录）、chat.py（能不能补一句、程序查一次能不能补救）、gen/rules.py（造数据算不算不合格）
里的判断，都改成查这张表。改规则 = 改这里的一格。

每一列的意思：
  说明         给人看的一句话（报告、代码地图里用）
  网页         网页上检查出来怎么办：退回 = 退回让模型改（还不行程序兜底）；记录 = 只记下来；提醒 = 只在状态卡里提醒、交卷时不查；
               空 = 网页上不查（只有造数据时查）
  漏了         回答能用、只是漏了东西 → 程序在末尾补一句就行（不用整个换掉）
  程序能补救   程序按用户的食材查一次，就能给出合格的回答
  造数据不合格 造数据时出现这个问题，这一轮不能进训练数据
  用户看得出来 / 严重   见表下面的说明"""
from collections import namedtuple

Spec = namedtuple("Spec", "说明 网页 漏了 程序能补救 造数据不合格 用户看得出来 严重")
_ = None
V, S = True, True                                                     # 用户看得出来 / 严重（只为表格好读）

#                      说明                                                   网页     漏了   能补救 不合格 看得出 严重
CATALOG = {
    # ---- 网页上的检查（consistency.check）
    "coverage":       Spec("用户有的食材，推荐的菜都没用上、回答里也没说明",           "退回", True,  True,  True, V, False),
    "avoid":          Spec("推荐的菜里有用户不要 / 没有的食材，回答也没说可以不放",     "退回", False, True,  True, V, False),
    "equipment":      Spec("推荐的菜要用用户没有的厨具，回答也没说怎么办",             "退回", False, True,  True, V, False),
    "ungrounded":     Spec("回答里点名的菜不是这次对话查到过的",                       "退回", False, False, True, False, S),
    "claims_none":    Spec("说“没有同时用到 X、Y 的菜”，推荐的菜却全用上了",           "退回", False, True,  True, False, False),
    "denies_known":   Spec("说没有「X」，X 却是这次对话查到过的菜",                    "退回", False, True,  True, False, False),
    "denies_ingredient": Spec("说正在聊的菜原文没有某样食材，原文其实有",              "退回", False, False, True, V, S),
    "src_qty":        Spec("说原文写了多少（1 个西红柿），和原文那一行对不上",           "退回", False, False, True, V, S),
    "adds_missing":   Spec("用户说了没有 / 不要 X，回答却让他加 X（“最后再加少量蒜末”）",   "退回", False, False, True, V, S),
    "found_but_none": Spec("这一轮查到了符合条件的菜，回答却说“暂时没有”",            "退回", False, True,  True, V, False),
    "taste_claim":    Spec("介绍说“微辣 / 香辣”，菜谱里却没有辣的东西（网页上程序先直接去掉，这里只记录）", "记录", False, False, True, V, False),
    "unanswered":     Spec("改 / 问正在聊的菜时提到的食材，回答里没回应",               "退回", True,  False, True, V, False),
    "copy":           Spec("用户说了新内容，回答却和之前某一轮几乎一样",               "退回", False, True,  True, V, False),
    "number":         Spec("讲做法时写的时间、温度原文里没有（又没写“约”）",           "退回", False, False, True, False, False),
    "search_all":     Spec("该把用户的全部食材放进同一次搜索重新查，却没查",           "退回", True,  True,  True, False, False),
    "read_recipe":    Spec("用户选了某道菜，讲之前没读它的原文",                       "退回", False, False, True, False, False),
    "rescale":        Spec("改人数时该用 scale_recipe 换算用量",                       "提醒", False, False, False, False, False),
    "use_added":      Spec("选了菜又补充了食材：该说明能不能加进去",                   "提醒", True,  False, False, False, False),
    "sysword":        Spec("回答里有“库里、检索、已检查为安全”这类系统用语",           "记录", False, False, True, False, False),
    "english":        Spec("中文回答里夹了英文单词（单位、菜名里的除外）",             "记录", False, False, True, False, False),
    "qty":            Spec("用量可疑（3 个鸡蛋约 40g）",                               "记录", False, False, False, False, False),
    # ---- 只在造数据时查（gen/rules.py）
    "empty":          Spec("回答是空的",                                               _, False, False, True, V, S),
    "leak":           Spec("回答里有“同上”/ 工具调用这类内部用语",                     _, False, False, True, False, S),
    "too_long":       Spec("回答太长",                                                 _, False, False, True, V, False),
    "teacher_failed": Spec("老师被退回改过还没过检查，或者出错",                       _, False, False, True, False, False),
    "unsafe":         Spec("推荐的菜含用户过敏 / 忌口的东西",                          _, False, False, True, V, S),
    "no_recipe":      Spec("该推荐菜却一道都没交",                                     _, False, False, True, V, False),
    "too_many":       Spec("一次推荐了 6 道以上",                                      _, False, False, True, V, False),
    "no_name_search": Spec("问做法没有先按菜名搜",                                     _, False, False, True, False, False),
    "no_read":        Spec("讲做法前没有读菜谱原文",                                   _, False, False, True, False, False),
    "fake_found":     Spec("库里没有这道菜，回答却没有如实说",                         _, False, False, True, False, S),
    "switched":       Spec("在改 / 问正在聊的菜（或要它的完整做法），回答却换成了别的菜", "退回", False, False, True, V, S),
    "no_scale":       Spec("改人数没用 scale_recipe 换算用量",                         _, False, False, True, False, False),
    "question_too_long": Spec("追问只要回答这个问题，却写成了整张菜谱卡",              _, False, False, True, V, False),
    "chat_too_long":  Spec("闲聊 / 无关的话写得太长",                                  _, False, False, True, False, False),
    "offtopic_recipes": Spec("和做菜无关的问题却推荐了菜",                             _, False, False, True, False, False),
    "label":          Spec("模拟用户的标签不合要求（不怪老师）",                       _, False, False, True, False, False),
    "card_conflict":  Spec("救数据时状态卡换成了新的，老师当时的做法和新卡的提示对不上",   _, False, False, True, False, False),
}
# 列的用法：
#   用户看得出来  造数据时出了这个问题，下一轮让模拟用户指出来（纠正），老师改正的那一轮进训练数据
#   严重          这一轮之后的回答可能顺着它说下去：这段对话从这里截断（除非下一轮就是在纠正它）；不严重的只是这一轮不学

INCOMPLETE = {c for c, s in CATALOG.items() if s.漏了}
FIXABLE_BY_SEARCH = {c for c, s in CATALOG.items() if s.程序能补救}
# 在改 / 问正在聊的菜时，重答还是有这些问题：整个换成程序核对过的事实（不能带着问题放行——错话留在历史里，后面几轮会跟着抄）
# （denies_known 不在里面：“「这道菜」的原文没有高压锅”也会被它认成“说没有这道菜”，误报多，照旧带着问题放行）
REPLACE_IN_FOCUS = {"copy", "denies_ingredient", "switched", "src_qty", "adds_missing"}


def checked(code):
    """网页上交卷时要不要查（退回 / 记录）；“提醒”类只附在状态卡里。"""
    return CATALOG[code].网页 in ("退回", "记录")


def blocks(code):
    """网页上查出来要不要退回（否则只记录）。没登记的代码当作要退回（宁严勿松）。"""
    s = CATALOG.get(code)
    return s is None or s.网页 == "退回"


def gen_fail(code):
    """造数据时算不算不合格。没登记的代码算不合格。"""
    s = CATALOG.get(code)
    return s is None or s.造数据不合格


def visible(code):
    s = CATALOG.get(code)
    return bool(s and s.用户看得出来)


def severe(code):
    """没登记的代码当作严重（宁严勿松）。"""
    s = CATALOG.get(code)
    return s is None or bool(s.严重)


def describe(code):
    s = CATALOG.get(code)
    return s.说明 if s else code
