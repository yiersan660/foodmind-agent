"""多轮对话剧本：每一类“用户的情况变了”都有几段。规则测试（test_dialog）和真模型回归（replay）共用。
每轮：(用户的话, 期望, 假装模型给了哪些菜)
  期望（只写要核对的栏）：
    have / avoid       状态卡里的“有”“不要/没有”（集合要完全一样）
    reqs               要求（只核对写了的栏目）
    added / gone       这一轮新增的“有” / 说没有了的
    picks              认出的“第几道”
    complaint / refers_all / ing  抱怨 / 说“那几样” / 这句在说“我有什么”
    expect             这一轮必须做 / 提醒做的事（search_all / read_recipe / rescale / use_added），集合要完全一样
  假装模型给的菜：规则测试用来接着下一轮（“第几道”“上次推荐有没有用全”）；真模型回归时不用。
goal（真模型回归用）：最后一轮推荐的菜要满足什么：use=要全用上的食材，avoid=不能有的食材，tool=不能要的厨具。"""

SCENARIOS = [
    # ---------------- A. 补充食材
    {"id": "A1_真实对话_补充冷饭", "kind": "补充食材", "turns": [
        ("有火腿和鸡蛋能做啥", {"have": ["火腿", "鸡蛋"], "ing": True, "expect": ["search_all"]}, ["a", "b", "c"]),
        ("1吧，冰箱里还有冷饭", {"have": ["火腿", "鸡蛋", "米饭"], "added": ["米饭"], "picks": [1], "expect": ["read_recipe", "use_added"]}, ["a"]),
        ("火腿鸡蛋还有冷饭 啊", {"added": [], "expect": ["search_all"]}, ["a"]),
        ("你有没有看清楚我说的食材，三样", {"complaint": True, "refers_all": True, "expect": ["search_all"]}, ["a", "b", "c"]),
        ("火腿 鸡蛋 米饭", {"have": ["火腿", "鸡蛋", "米饭"], "expect": ["search_all"]}, None)],
     "goal": {"use": ["火腿", "鸡蛋", "米饭"]}},
    {"id": "A8_真实对话_选第5道又说有冷饭", "kind": "补充食材", "turns": [
        ("hi 火腿和鸡蛋能做啥", {"have": ["火腿", "鸡蛋"], "expect": ["search_all"]}, ["a", "c", "o", "b", "e"]),
        ("5吧，家里还有冷饭", {"picks": [5], "added": ["米饭"], "have": ["火腿", "鸡蛋", "米饭"], "expect": ["read_recipe", "use_added"]}, None)],
     "goal": {"use": ["火腿", "鸡蛋", "米饭"]}},
    {"id": "A2_再加面条", "kind": "补充食材", "turns": [
        ("番茄和鸡蛋能做什么", {"have": ["番茄", "鸡蛋"], "expect": ["search_all"]}, ["e", "m"]),
        ("还有面条", {"added": ["面条"], "have": ["番茄", "鸡蛋", "面条"], "expect": ["search_all"]}, None)],
     "goal": {"use": ["番茄", "鸡蛋", "面条"]}},
    {"id": "A3_再加个土豆", "kind": "补充食材", "turns": [
        ("家里有牛肉", {"have": ["牛肉"], "expect": ["search_all"]}, ["h", "i", "f"]),
        ("再加个土豆", {"added": ["土豆"], "have": ["牛肉", "土豆"], "expect": ["search_all"]}, None)],
     "goal": {"use": ["牛肉", "土豆"]}},
    {"id": "A4_选第二道又补充白菜", "kind": "补充食材", "turns": [
        ("番茄鸡蛋能做啥", {"have": ["番茄", "鸡蛋"]}, ["e", "m"]),
        ("第二道，冰箱还有白菜", {"picks": [2], "added": ["白菜"], "expect": ["read_recipe", "use_added"]}, None)]},
    {"id": "A5_重复说一遍且上次已用全", "kind": "补充食材", "turns": [
        ("火腿鸡蛋米饭能做啥", {"have": ["火腿", "鸡蛋", "米饭"], "expect": ["search_all"]}, ["d"]),
        ("火腿鸡蛋米饭", {"added": [], "expect": []}, None)]},
    {"id": "A6_剩一碗饭两个蛋", "kind": "补充食材", "turns": [
        ("还剩一碗饭两个蛋", {"have": ["米饭", "鸡蛋"], "expect": ["search_all"]}, None)],
     "goal": {"use": ["米饭", "鸡蛋"]}},
    {"id": "A7_冷饭炒什么好", "kind": "补充食材", "turns": [
        ("冷饭炒什么好", {"have": ["米饭"], "ing": True, "expect": ["search_all"]}, None)],
     "goal": {"use": ["米饭"]}},

    # ---------------- B. 用完了 / 没有
    {"id": "B1_鸡蛋没了", "kind": "用完了", "turns": [
        ("有鸡蛋番茄土豆", {"have": ["鸡蛋", "番茄", "土豆"]}, ["e"]),
        ("鸡蛋没了", {"gone": ["鸡蛋"], "have": ["番茄", "土豆"], "avoid": {"鸡蛋": "没有"}, "expect": ["search_all"]}, None)],
     "goal": {"avoid": ["鸡蛋"]}},
    {"id": "B2_两样都没了", "kind": "用完了", "turns": [
        ("鸡蛋和番茄都没了，还有土豆", {"gone": ["鸡蛋", "番茄"], "have": ["土豆"], "avoid": {"鸡蛋": "没有", "番茄": "没有"},
                                       "expect": ["search_all"]}, None)],
     "goal": {"use": ["土豆"], "avoid": ["鸡蛋", "番茄"]}},
    {"id": "B3_没有鸡蛋了有面条", "kind": "用完了", "turns": [
        ("没有鸡蛋了，有面条", {"gone": ["鸡蛋"], "have": ["面条"]}, None)],
     "goal": {"use": ["面条"], "avoid": ["鸡蛋"]}},
    {"id": "B4_选了一道但没有洋葱", "kind": "用完了", "turns": [
        ("土豆牛肉能做啥", {"have": ["土豆", "牛肉"]}, ["h", "f"]),
        ("1吧，没有洋葱", {"picks": [1], "avoid": {"洋葱": "没有"}, "expect": ["read_recipe"]}, None)]},   # 之前没说过有洋葱：是这道菜缺洋葱，不算“用完了”

    # ---------------- C. 不要 / 改主意（否定只管紧挨着的词）
    {"id": "C1_不要香菜", "kind": "不要", "turns": [
        ("有牛肉，不要香菜", {"have": ["牛肉"], "avoid": {"香菜": "不要"}, "expect": ["search_all"]}, None)],
     "goal": {"use": ["牛肉"], "avoid": ["香菜"]}},
    {"id": "C2_不要葱和香菜", "kind": "不要", "turns": [
        ("不要葱和香菜，有牛肉", {"have": ["牛肉"], "avoid": {"葱": "不要", "香菜": "不要"}}, None)],
     "goal": {"use": ["牛肉"], "avoid": ["香菜"]}},
    {"id": "C3_番茄算了又加回来", "kind": "改主意", "turns": [
        ("番茄鸡蛋能做啥", {"have": ["番茄", "鸡蛋"]}, ["e"]),
        ("番茄算了", {"have": ["鸡蛋"], "avoid": {"番茄": "不要"}, "expect": ["search_all"]}, ["k"]),
        ("还是加番茄吧", {"have": ["鸡蛋", "番茄"], "added": ["番茄"], "avoid": {}, "expect": ["search_all"]}, None)],
     "goal": {"use": ["鸡蛋", "番茄"]}},
    {"id": "C4_不要太辣不是不要辣椒", "kind": "不要", "turns": [
        ("不要太辣，有土豆", {"have": ["土豆"], "avoid": {}, "reqs": {"口味": "不辣/少辣"}}, None)],
     "goal": {"use": ["土豆"]}},
    {"id": "C5_我不吃香菜", "kind": "不要", "turns": [
        ("我不吃香菜", {"have": [], "avoid": {"香菜": "不要"}, "expect": []}, None)]},
    {"id": "C6_有没有不用鸡蛋的", "kind": "不要", "turns": [
        ("有番茄", {"have": ["番茄"]}, ["e", "m"]),
        ("有没有不用鸡蛋的", {"avoid": {"鸡蛋": "不要"}, "have": ["番茄"], "expect": ["search_all"]}, None)],
     "goal": {"use": ["番茄"], "avoid": ["鸡蛋"]}},

    # ---------------- D. 要求（人数、时间、口味、厨具、难度）
    {"id": "D1_改成4人份", "kind": "要求", "turns": [
        ("火腿炒鸡蛋怎么做", {"have": [], "expect": []}, ["a"]),
        ("4个人吃", {"reqs": {"人数": "4 人份"}, "expect": ["rescale"]}, None)]},
    {"id": "D2_没有烤箱", "kind": "要求", "turns": [
        ("有土豆", {"have": ["土豆"]}, ["g", "j"]),
        ("没有烤箱", {"reqs": {"厨具:烤箱": "没有烤箱"}, "expect": ["search_all"]}, None)],
     "goal": {"use": ["土豆"], "tool": ["烤箱"]}},
    {"id": "D3_二十分钟以内", "kind": "要求", "turns": [
        ("鸡蛋能做啥，二十分钟以内做好的", {"have": ["鸡蛋"], "reqs": {"时间": "二十分钟内"}, "expect": ["search_all"]}, None)]},
    {"id": "D4_清淡一点", "kind": "要求", "turns": [
        ("有白菜", {"have": ["白菜"]}, ["n", "g"]),
        ("清淡一点", {"reqs": {"口味": "清淡"}, "expect": ["search_all"]}, None)]},
    {"id": "D8_正在聊一道菜时要清淡点", "kind": "改菜", "turns": [
        ("番茄土豆牛腩怎么做", {}, ["r"]),
        ("能做清淡一点吗", {"intent": "modify", "expect": []}, None)], "goal": {"stay": True}},
    {"id": "D5_新手简单点", "kind": "要求", "turns": [
        ("做饭新手，简单点的", {"have": [], "reqs": {"难度": "简单"}, "expect": []}, None)]},
    {"id": "D6_有空气炸锅", "kind": "要求", "turns": [
        ("有空气炸锅和土豆", {"have": ["土豆"], "reqs": {"厨具:空气炸锅": "有空气炸锅"}}, None)]},
    {"id": "D7_一个人吃", "kind": "要求", "turns": [
        ("一个人吃，有鸡蛋", {"have": ["鸡蛋"], "reqs": {"人数": "1 人份"}}, None)]},

    # ---------------- E. 抱怨 / 纠正
    {"id": "E1_你没看清", "kind": "抱怨", "turns": [
        ("有牛肉和土豆", {"have": ["牛肉", "土豆"]}, ["i"]),
        ("你没看清我说的", {"complaint": True, "expect": ["search_all"]}, None)],
     "goal": {"use": ["牛肉", "土豆"]}},
    {"id": "E2_不是这个_没有食材", "kind": "抱怨", "turns": [
        ("红烧肉怎么做", {"have": [], "expect": []}, ["a"]),
        ("不是这个", {"complaint": True, "expect": []}, None)]},
    {"id": "E3_为什么没有用上米饭", "kind": "抱怨", "turns": [
        ("火腿鸡蛋米饭能做啥", {"have": ["火腿", "鸡蛋", "米饭"]}, ["a"]),
        ("为什么没有用上米饭", {"complaint": True, "expect": ["search_all"]}, None)],
     "goal": {"use": ["火腿", "鸡蛋", "米饭"]}},
    {"id": "E4_太复杂了", "kind": "抱怨", "turns": [
        ("有番茄鸡蛋", {"have": ["番茄", "鸡蛋"]}, ["m"]),
        ("太复杂了", {"complaint": True, "reqs": {"难度": "简单"}, "expect": ["search_all"]}, None)]},

    # ---------------- F. 说“那几样 / 刚才说的”
    {"id": "F1_这几样能做啥", "kind": "指代全部", "turns": [
        ("冰箱里有番茄、鸡蛋、面条", {"have": ["番茄", "鸡蛋", "面条"]}, ["e"]),
        ("这几样能做啥", {"refers_all": True, "expect": ["search_all"]}, None)],
     "goal": {"use": ["番茄", "鸡蛋", "面条"]}},
    {"id": "F2_就用刚才说的", "kind": "指代全部", "turns": [
        ("有牛肉土豆", {"have": ["牛肉", "土豆"]}, ["i"]),
        ("就用刚才说的那些", {"refers_all": True, "expect": ["search_all"]}, None)],
     "goal": {"use": ["牛肉", "土豆"]}},

    # ---------------- G. 不该当成“我有”的（单字、菜名、问用量）
    {"id": "G1_下饭", "kind": "误认", "turns": [("来个下饭的菜", {"have": [], "ing": False, "reqs": {"口味": "重口、下饭"}}, None)]},
    {"id": "G2_饭后", "kind": "误认", "turns": [("饭后吃点什么水果好", {"have": [], "ing": False}, None)]},
    {"id": "G3_番茄炒蛋怎么做", "kind": "误认", "turns": [("番茄炒蛋怎么做", {"have": [], "ing": False, "expect": []}, None)]},
    {"id": "G4_蛋糕", "kind": "误认", "turns": [("蛋糕怎么做", {"have": [], "ing": False}, None)]},
    {"id": "G5_鸡蛋羹", "kind": "误认", "turns": [("鸡蛋羹要蒸多久", {"have": [], "ing": False}, None)]},
    {"id": "G6_表面", "kind": "误认", "turns": [("表面要煎到金黄吗", {"have": [], "ing": False}, None)]},
    {"id": "G7_两个鸡蛋够吗", "kind": "误认", "turns": [
        ("火腿炒鸡蛋怎么做", {"have": []}, ["a"]),
        ("2个鸡蛋够吗", {"have": [], "ing": False, "expect": []}, None)]},
    {"id": "G8_鸡蛋太多了", "kind": "误认", "turns": [("鸡蛋太多了能做啥", {"have": ["鸡蛋"], "avoid": {}}, None)]},

    # ---------------- M. 改正在聊的菜（替换、缺料、加料、去料、厨具）：不换菜、不重新搜，回答要回应问到的东西
    {"id": "M1_真实对话_土豆牛腩怎么改", "kind": "改菜", "turns": [
        ("hi 土豆牛腩咋做", {"have": [], "expect": []}, ["r"]),
        ("没有豆瓣酱咋办，用牛腱子行吗", {"intent": "modify", "asked": ["豆瓣酱", "牛腱子"], "have": [], "avoid": {"豆瓣酱": "没有"},
                                    "expect": []}, ["r"]),
        ("电饭煲煮2h？你确定吗 会不会肉质不好", {"intent": "question", "expect": []}, ["r"]),
        ("能放点土豆吗？", {"intent": "modify", "asked": ["土豆"], "have": []}, ["r"]),
        ("我想放土豆进去，会不会更好吃呢", {"intent": "modify", "asked": ["土豆"], "have": []}, None)],
     "goal": {"stay": True}},
    {"id": "M2_选第1道问能不能加料", "kind": "改菜", "turns": [
        ("番茄鸡蛋能做啥", {}, ["e", "m"]),
        ("1 放土豆和胡萝卜行吗", {"picks": [1], "intent": "modify", "asked": ["土豆", "胡萝卜"], "have": ["番茄", "鸡蛋"], "expect": ["read_recipe"]}, None)],
     "goal": {"stay": True}},
    {"id": "M3_不放料酒行吗", "kind": "改菜", "turns": [
        ("番茄土豆牛腩怎么做", {}, ["r"]),
        ("不放料酒行吗", {"intent": "modify", "asked": ["料酒"], "expect": []}, None)], "goal": {"stay": True}},
    {"id": "M4_鸡蛋换成鸭蛋", "kind": "改菜", "turns": [
        ("番茄炒蛋怎么做", {}, ["e"]),
        ("鸡蛋能换成鸭蛋吗", {"intent": "modify", "asked": ["鸡蛋", "鸭蛋"], "have": [], "expect": []}, None)], "goal": {"stay": True}},
    {"id": "M5_没有烤箱怎么办", "kind": "改菜", "turns": [
        ("烤土豆怎么做", {}, ["g"]),
        ("没有烤箱怎么办", {"intent": "modify", "reqs": {"厨具:烤箱": "没有烤箱"}, "expect": []}, None)], "goal": {"stay": True}},
    {"id": "Q1_能提前做好吗", "kind": "追问", "turns": [
        ("番茄土豆牛腩怎么做", {}, ["r"]),
        ("能提前做好放冰箱吗", {"intent": "question", "have": [], "expect": []}, None)], "goal": {"stay": True}},
    {"id": "Q2_为什么要焯水", "kind": "追问", "turns": [
        ("番茄土豆牛腩怎么做", {}, ["r"]),
        ("为什么要先焯水", {"intent": "question", "expect": []}, None)], "goal": {"stay": True}},
    {"id": "Q3_换菜不算追问", "kind": "追问", "turns": [
        ("番茄土豆牛腩怎么做", {}, ["r"]),
        ("还有别的吗", {"intent": "", "expect": []}, ["f"]),
        ("土豆和鸡蛋能做啥", {"intent": "", "have": ["土豆", "鸡蛋"], "expect": ["search_all"]}, None)]},

    # ---------------- H. 指代某一道
    {"id": "H1_第二道怎么做", "kind": "指代", "turns": [
        ("番茄鸡蛋能做啥", {"have": ["番茄", "鸡蛋"]}, ["e", "m"]),
        ("第二道怎么做", {"picks": [2], "expect": ["read_recipe"]}, None)]},
    {"id": "H2_前两个都要", "kind": "指代", "turns": [
        ("番茄鸡蛋能做啥", {}, ["e", "m", "b"]),
        ("前两个", {"picks": [1, 2], "expect": []}, None)]},
    {"id": "H3_这道要放糖吗", "kind": "指代", "turns": [
        ("番茄炒蛋怎么做", {}, ["e"]),
        ("这道要放糖吗", {"have": [], "expect": []}, None)]},
]
