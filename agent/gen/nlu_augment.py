"""输入理解小模型的扩充数据：让 Haiku 按真人口吻写用户的话 + 标好答案（定稿方案第 3 步，在你电脑上跑，要 ANTHROPIC_API_KEY）。
  python -m agent.gen.nlu_augment --dry            只打印计划和费用估算，不调用
  python -m agent.gen.nlu_augment --calls 3        试跑 3 次调用（约 60 句），看实际 token 和费用
  python -m agent.gen.nlu_augment                  全部（约 100 次调用、2000 句；按试跑实测约 $0.2～0.5，上限 $2 到了就停）
产出：data/nlu_train/aug_v1.jsonl（和考题同一种格式；续跑：做过的调用跳过）。
答案的定义和考题一样（data/nlu_test/README.md）。为了不“抄考题”：
  - 用的菜和考题里的 10 道不重叠；提示里的例句是另写的，不是考题里的
  - 写出来的句子和考题里任何一句太像（相似度 ≥ 0.8）的丢掉
  - 食材必须是程序词表认得出的（认不出的那一项丢掉：模型只学“态度”，认词靠词表）"""
import argparse, hashlib, json, random, threading
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

OUT = Path("data/nlu_train/aug_v1.jsonl")
CAP = 2.0
POL = ["有", "没有", "不要", "问到", "菜名"]
TASTE = ["喜欢辣", "少辣", "不辣", "没说"]
ALLERGENS = ["花生", "坚果", "乳制品", "鸡蛋", "虾蟹", "鱼", "麸质", "大豆", "芝麻"]
DIETS = ["素食", "不吃猪肉", "不吃牛羊", "不吃酒"]
TEST_FOCUS = {"xcfs_27757", "xcfs_6215", "htc_meat_dish_可乐鸡翅", "htc_meat_dish_宫保鸡丁", "htc_meat_dish_麻婆豆腐", "xcfs_4468",
              "htc_vegetable_dish_酸辣土豆丝", "xcfs_8918", "htc_soup_皮蛋瘦肉粥", "htc_meat_dish_鱼香肉丝", "xcfs_13293"}

SUBMIT = {"name": "submit", "description": "提交写好的用户原话和答案。", "input_schema": {"type": "object", "properties": {
    "items": {"type": "array", "items": {"type": "object", "properties": {
        "text": {"type": "string", "description": "用户的一句话（真人口吻，可以口语、方言、错别字、一句两件事）"},
        "intent": {"type": "string", "enum": ["改菜", "追问", "其它"], "description": "只在“正在聊某道菜”时有意义；没在聊菜填“其它”"},
        "full": {"type": "boolean", "description": "是不是要正在聊的这道菜的完整做法"},
        "foods": {"type": "array", "items": {"type": "object", "properties": {
            "word": {"type": "string", "description": "句子里出现的食材词，照原话写（西红柿就写西红柿）"},
            "attitude": {"type": "string", "enum": POL}}, "required": ["word", "attitude"]}},
        "taste": {"type": "string", "enum": TASTE},
        "allergens": {"type": "array", "items": {"type": "string", "enum": ALLERGENS}},
        "diets": {"type": "array", "items": {"type": "string", "enum": DIETS}}},
        "required": ["text", "intent", "full", "foods", "taste", "allergens", "diets"]}}}, "required": ["items"]}}

SYSTEM = """你在给一个做饭助手造“用户会怎么说”的训练数据：按要求写用户的话，并且按下面的定义标好答案。
【意图】（只在“正在聊某道菜”时看）改菜：想改这道菜（加 / 去 / 换食材、缺东西怎么办、改口味 / 人数 / 时间 / 厨具）；
追问：问这道菜本身（用量、火候、时间、为什么、怎么判断、能不能提前做）；其它：只要完整做法、换别的菜、问别的菜、闲聊、抱怨。没在聊菜一律填“其它”。
【完整做法】要正在聊的这道菜的完整做法（“完整版”“详细步骤”“从头说一遍”）；点名的是别的菜不算。
【食材的态度】有：用户有、要用（“冰箱有”“可以多放”“还是加上吧”）；没有：缺、用完了；不要：不想要（“别放”“讨厌”“不太爱吃”“不放 X 行吗”）；
问到：在聊某道菜时问到它、态度没定（“能加点 X 吗”“X 用多少”“用 X 代替行吗”）；菜名：只是菜名的一部分（“酸辣土豆丝怎么做”的土豆）。
句子里每个食材词都要列出来；不是食材的（锅、火、时间）不列。
【口味】喜欢辣（爱吃辣、无辣不欢、不辣不好吃）；少辣（微辣、不要太辣、不太能吃辣、辣椒少放）；不辣（不吃辣、一点辣都不要、怕辣）；没说。
【过敏】只能是这 9 类：花生、坚果、乳制品、鸡蛋、虾蟹、鱼、麸质、大豆、芝麻。用户说对它过敏、吃了会难受（起疹子、拉肚子、喘），或说“不吃 X”（X 属于这 9 类），都算；
“我不过敏”“不爱吃”不算过敏（不爱吃记成食材“不要”）；9 类以外的过敏（芒果）不填这里，记成食材“不要”。
【忌口】素食、不吃猪肉、不吃牛羊、不吃酒（做菜别放酒）。“不吃辣”看口味，不填这里。
例子（不要照抄）：
- 没在聊菜：“冰箱里还剩半颗西兰花，鸡腿肉也有” → 西兰花:有、鸡腿:有；“不想要洋葱哈” → 洋葱:不要；“家里一点香菜都没了” → 香菜:没有
- 正在聊「红烧鱼」：“鱼要先煎吗” → 追问，鱼:问到；“料酒不放会腥吗” → 改菜，料酒:不要；“没有姜咋整” → 改菜，姜:没有；“把完整步骤发我” → 其它，完整做法
- “我们家孩子吃虾会起红疹” → 过敏 虾蟹；“爱吃辣，越辣越好” → 喜欢辣；“稍微来点辣就行” → 少辣
写的时候：每句都不一样，长短、语气、说法尽量多样（口语、方言、错别字、语气词、一句两件事都要有）；答案严格按定义标，拿不准的句子就不要写。"""

PLAN = [  # (类别, 调用次数, 要求)
    ("口味", 15, "用户说口味（主要是辣）：喜欢辣 / 少辣 / 不辣 各占约三分之一，再夹几句没说辣的（清淡、甜、带“辣”字的菜名）。一半没在聊菜、一半正在聊下面这道菜。"),
    ("开场", 20, "没在聊菜，用户说家里有什么、缺什么、不要什么（一句里常有两三样、态度不同），多用同义词和口语（西红柿、马铃薯、洋芋、红萝卜、包菜、青瓜、地瓜、冷饭等）。"),
    ("变化", 10, "没在聊菜，用户在改之前说过的：用完了、又想加回来、改主意不要了、补充还有某样。"),
    ("聊菜", 35, "正在聊下面这道菜：追问（用量、火候、时间、怎么判断熟、要不要焯水 / 去皮 / 提前做）、改菜（加 / 去 / 换食材、缺料、改口味 / 人数 / 厨具）、"
                "要完整做法、要换别的菜或问别的菜、抱怨上一条回答。各种都要有，句里提到的食材多用这道菜的用料。"),
    ("过敏", 15, "过敏和忌口：直接说过敏的、只说症状的（起疹子、拉肚子、喘不上气）、说“不吃 X”的、说“不过敏只是不爱吃”的、9 类以外的过敏、素食 / 回民 / 不吃牛羊 / 别放酒。"
                "一半没在聊菜、一半正在聊下面这道菜（“我花生过敏，这个能做吗”）。"),
    ("闲聊", 5, "闲聊、和做菜无关的话、客套话，夹一两句和做菜沾边但不是在问这道菜的。一半没在聊菜、一半正在聊下面这道菜。"),
]


def focus_pool(kb, n=200, seed=7):
    ids = [r for r in kb.recs if r not in TEST_FOCUS and len(kb.recs[r].get("ingredients") or []) >= 5 and len(kb.recs[r].get("steps") or []) >= 3
           and len(kb.recs[r].get("name") or "") <= 10]
    random.Random(seed).shuffle(ids)
    return ids[:n]


def jobs(kb):
    pool = focus_pool(kb)
    out, k = [], 0
    for cat, n, ask in PLAN:
        for i in range(n):
            rid = pool[k % len(pool)]
            k += 1
            use_focus = cat in ("聊菜",) or (cat in ("口味", "过敏", "闲聊") and i % 2 == 1)
            out.append({"key": f"{cat}{i:02d}", "cat": cat, "ask": ask, "focus": rid if use_focus else None})
    return out


def user_prompt(j, kb):
    if j["focus"]:
        r = kb.recs[j["focus"]]
        ctx = f"正在聊的菜：「{r['name']}」，用料：{'、'.join(i.get('raw') or i.get('name') for i in r['ingredients'][:12])}"
    else:
        ctx = "没在聊菜（对话刚开始，或者上一条助手回答是一个菜单）"
    return f"{ctx}\n要求：{j['ask']}\n写 20 句，调用 submit 提交。"


def validate(item, j, kb, tests):
    """检查一条：返回整理好的记录或 None。"""
    from ..state import find_terms
    from ..normalize import canon, clean_term
    t = (item.get("text") or "").strip()
    if not t or len(t) > 60:
        return None
    if any(SequenceMatcher(None, t, x).ratio() >= 0.8 for x in tests):
        return None
    seen = {m.name: m.surface for m in find_terms(t, kb, syn=True)}
    m = {}
    for f in item.get("foods") or []:
        name = clean_term(canon(f.get("word") or ""))
        if name in seen and f.get("attitude") in POL and f.get("word") in t:
            m[name] = f["attitude"]
    focus = j["focus"]
    it = {"改菜": "modify", "追问": "question", "其它": ""}.get(item.get("intent"), None)
    if it is None or item.get("taste") not in TASTE:
        return None
    return {"id": f"aug_{j['key']}_{hashlib.md5(t.encode()).hexdigest()[:6]}", "cat": j["cat"], "text": t,
            "ctx": {"focus": focus, "have": [], "avoid": {}},
            "gold": {"intent": it if focus else None, "full": bool(item.get("full")) if focus else None, "m": m, "taste": item["taste"],
                     "allergens": sorted(set(x for x in item.get("allergens") or [] if x in ALLERGENS)),
                     "diets": sorted(set(x for x in item.get("diets") or [] if x in DIETS))}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--calls", type=int, default=0, help="只跑前 N 次调用（试跑）")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    from .common import load_kb, HAIKU, cost
    kb = load_kb()
    js = jobs(kb)
    if a.calls:
        js = js[:a.calls]
    done = set()
    if OUT.exists():
        done = {json.loads(l)["job"] for l in open(OUT, encoding="utf-8") if l.strip()}
    todo = [j for j in js if j["key"] not in done]
    est_in, est_out = 1400, 2600                                       # 每次调用的 token 估计（试跑后看实测）
    est = len(todo) * cost(HAIKU, {"input_tokens": est_in, "output_tokens": est_out})
    print(f"计划 {len(js)} 次调用（已做 {len(js) - len(todo)}），每次 20 句；估计 ${est:.2f}（每次约 {est_in} 输入 + {est_out} 输出 token），上限 ${CAP}")
    if a.dry or not todo:
        return
    from .common import anthropic_client
    tests = [json.loads(l)["text"] for l in open("data/nlu_test/test_v1.jsonl", encoding="utf-8")]
    client, lock, spent, stats = anthropic_client(), threading.Lock(), [0.0], {"ok": 0, "drop": 0, "in": 0, "out": 0, "fail": 0}
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def job(j):
        with lock:
            if spent[0] >= CAP:
                return
        try:
            r = client.messages.create(model=HAIKU, max_tokens=4000, system=SYSTEM, tools=[SUBMIT],
                                       tool_choice={"type": "tool", "name": "submit"},
                                       messages=[{"role": "user", "content": user_prompt(j, kb)}])
        except Exception as e:                                         # 网络 / 限流：这次调用记成失败，重跑会补
            with lock:
                stats["fail"] += 1
            print(f"  {j['key']} 调用失败：{type(e).__name__}: {str(e)[:120]}")
            return
        items = next((b.input.get("items") for b in r.content if getattr(b, "type", "") == "tool_use"), None) or []
        recs = [x for x in (validate(i, j, kb, tests) for i in items) if x]
        with lock:
            spent[0] += cost(HAIKU, r.usage)
            stats["ok"] += len(recs)
            stats["drop"] += len(items) - len(recs)
            stats["in"] += r.usage.input_tokens
            stats["out"] += r.usage.output_tokens
            with open(OUT, "a", encoding="utf-8") as f:
                for x in recs:
                    f.write(json.dumps(dict(x, job=j["key"]), ensure_ascii=False) + "\n")
                if not recs:                                           # 这次一句都没留下：也记一笔，免得重跑反复调用
                    f.write(json.dumps({"job": j["key"], "empty": True}, ensure_ascii=False) + "\n")
            print(f"  {j['key']}：留下 {len(recs)}/{len(items)} 句，累计 ${spent[0]:.3f}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(job, todo))
    n = max(1, len(todo) - stats["fail"])
    print(f"\n完成：留下 {stats['ok']} 句，丢掉 {stats['drop']} 句（太像考题 / 不合格），失败调用 {stats['fail']} 次；花费 ${spent[0]:.3f}；"
          f"每次调用实测约 {stats['in'] // n} 输入 + {stats['out'] // n} 输出 token")


if __name__ == "__main__":
    main()
