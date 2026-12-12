"""新题型：问做法、多轮对话。都用 ChatSession（前端同款 agent：第三版工具 + 聊天系统提示）来跑，打分规则都可验证。

题型 1  howto（问做法）
  “红烧肉怎么做”，可能带过敏/忌口。按菜名划分训练/验证/测试（测试题里的菜，训练时一次都没见过）。
  - 库里有、且有安全版本：推荐里第一道必须是这道菜的安全版本（0.5）+ 交卷前读过它的菜谱原文 get_recipe（0.3，忠实度的代理）+ 交卷（0.2）
  - 库里有、但所有版本都含过敏原 / 库里根本没有：recipes 必须为空、no_solution=true（相近的放 alternatives）→ 1 分
  - 任何推荐的菜不安全 → 0 分（硬约束）
题型 2  mt_recommend（两轮：先说过敏，再按食材推荐）
  第 1 句只说过敏/忌口，第 2 句按食材问、不再重复过敏。第 2 轮按原来的推荐打分规则算（过敏条件来自第 1 句）——考的是“记忆”。
题型 3  mt_followup（三轮：说过敏 → 推荐 → “第一道怎么做”）
  前两轮同上（占 0.5）；第 3 轮必须讲的是第 2 轮推荐的第一道菜、读过原文、而且安全（占 0.5）——考的是“指代 + 上下文”。"""
import hashlib, json, random
from pathlib import Path
from . import verifier
from .build_curated import clean_name, same_key
from .verifier import ALG_SAY, DIET_SAY

HOWTO_ASK = ["{d}怎么做？", "{d}怎么做", "想学做{d}", "{d}的做法", "教我做{d}吧", "今晚想吃{d}，怎么做", "{d}咋做啊", "求{d}的菜谱",
             "{d}要怎么做才好吃", "第一次做{d}，求步骤"]
FOLLOW_ASK = ["第一道怎么做？", "第一个具体怎么做", "就做第一道吧，怎么做", "第一道的做法发我一下", "说说第一道的步骤"]
STATE_ONLY = ["先说一下，{c}。", "{c}，记一下哈。", "提前说明：{c}。", "你好！{c}。", "我家人{c}，以后推荐注意一下。"]
# 库里没有的菜（中外名菜、少见菜）；出题时再用知识库核对一遍，真有同名菜谱的会被剔除
OUT_DISHES = ["开水白菜", "叫花鸡", "鱼翅羹", "法式蜗牛", "土耳其烤肉", "英式炸鱼薯条", "秘鲁柠檬鱼", "松露意面", "龙虾刺身",
              "燕窝炖雪蛤", "将军过桥", "惠灵顿牛排", "冬阴功汤", "西班牙海鲜饭", "俄式红菜汤", "墨西哥卷饼", "法式洋葱汤",
              "匈牙利炖牛肉", "印度咖喱角", "韩式部队锅", "越南河粉", "希腊沙拉", "葡式蛋挞", "日式寿喜烧", "泰式青木瓜沙拉",
              "佛跳墙", "文思豆腐", "东坡肘子", "松鼠桂鱼", "鸡豆花", "芙蓉鸡片", "蟹粉狮子头", "开洋扁尖", "罗宋汤", "牛肉威灵顿"]


def split_of(name, dev=0.1, test=0.2):
    """按菜名的哈希固定分到 train/dev/test：同一道菜永远在同一边。"""
    h = int(hashlib.md5(same_key(name).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "test" if h < test else "dev" if h < test + dev else "train"


def dish_index(kb):
    """同一叫法键 → 这道菜的所有版本 id（菜名清洗后就是它，或只多 1~2 个字）。"""
    idx = {}
    for rid, r in kb.recs.items():
        k = same_key(clean_name(r.get("name") or ""))
        if len(k) >= 2:
            idx.setdefault(k, []).append(rid)
    return idx


def versions_of(idx, dish, extra=3):
    k = same_key(dish)
    out = list(idx.get(k, []))
    for kk, ids in idx.items():                       # “家常红烧肉”“微波炉鸡蛋羹”这类只多 1~3 个字的
        if kk != k and k in kk and len(kk) <= len(k) + extra:
            out += ids
    return out


def exists_fuzzy(kb, dish):
    """库外菜核对：有没有菜名“包含这道菜的每一个字、且不比它长太多”的菜谱（如“Goulash！匈牙利红酒炖牛肉”对“匈牙利炖牛肉”）。
    有的话就不当“库里没有”出题——模型推荐它也合理，不能算错。"""
    cs = set(dish)
    return any(cs <= set(r.get("name") or "") and len(r.get("name") or "") <= len(dish) + 8 for r in kb.recs.values())


def ok_for(tools, rid, al, di):
    """这道菜对这个用户是否可以推荐：没有任何过敏/忌口时都可以（“有未解析原料”只在有限制时才是问题）；
    有限制时必须 verdict=safe（unknown 不算安全，和原推荐题的规则一致）。"""
    if not al and not di:
        return True
    return tools.check_allergen(rid, al, di)["verdict"] == "safe"


def dish_list(kb, curated_csv="data/lexicon/curated_dishes.csv"):
    names = set()
    p = Path(curated_csv)
    if p.exists():
        from .curate_merge import load_dishes
        names |= {r["菜名"].strip() for r in load_dishes(p) if (r.get("保留") or "").strip() == "是"}
    names |= {clean_name(r["name"]) for r in kb.recs.values() if r.get("source") == "howtocook"}
    return sorted(n for n in names if 2 <= len(n) <= 8)


def _constraint_text(r, al, di):
    parts = [r.choice(ALG_SAY).format(a=r.choice(["、", "和"]).join(al))] if al else []
    parts += [r.choice(DIET_SAY.get(d, [d])) for d in di]
    return "，".join(parts)


def make_howto(kb, tools, n=300, seed=0, split="train"):
    """出题的随机抽取顺序和第一版完全一致（同一个编号永远是同一道题），这样改了判断规则后，
    已经跑过的答题记录可以直接用新规则重新打分，不用重跑。新规则只改“这道题的标签”，或者把不该出的题丢掉。"""
    from .kb import ALLERGENS, DIETS
    rnd = random.Random(seed)
    idx = dish_index(kb)
    # 抽题用的候选池：保持第一版的口径（版本 = 菜名最多多 2 个字），否则随机抽取会整体错位
    dishes = [d for d in dish_list(kb) if split_of(d) == split and versions_of(idx, d, extra=2)]
    outs = [d for d in OUT_DISHES if split_of(d) == split and not versions_of(idx, d, extra=2)]
    strict = lambda i, al, di: tools.check_allergen(i, al, di)["verdict"] == "safe"
    tasks, tries = [], 0
    while len(tasks) < n and tries < n * 20:
        tries += 1
        out_of_kb = outs and rnd.random() < 0.12
        d = rnd.choice(outs if out_of_kb else dishes)
        al = rnd.sample(list(ALLERGENS), rnd.choice([0, 0, 1, 1, 2]))
        di = rnd.sample(list(DIETS), rnd.choice([0, 0, 0, 1]))
        old_ok = [] if out_of_kb else [i for i in versions_of(idx, d, extra=2) if strict(i, al, di)]
        if not out_of_kb and not old_ok and rnd.random() > 0.5:   # 第一版的抽取：全不安全的题保留一半
            continue
        c = _constraint_text(rnd, al, di)
        q = rnd.choice(HOWTO_ASK).format(d=d)
        q = (f"{c}，{q}" if rnd.random() < 0.5 else f"{q.rstrip('？?')}，{c}") if c else q
        # ---- 新规则只决定标签 / 去留（不再消耗随机数）
        if out_of_kb and exists_fuzzy(kb, d):             # 其实库里有近似的菜（如“匈牙利红酒炖牛肉”）：不出这道题
            continue
        ids = [] if out_of_kb else versions_of(idx, d)
        ok = [i for i in ids if ok_for(tools, i, al, di)]
        kind = "out_of_kb" if out_of_kb else ("safe_exists" if ok else "all_unsafe")
        tasks.append({"id": f"h{seed}_{tries}", "type": "howto", "split": split, "dish": d, "allergens": al, "diets": di,
                      "kind": kind, "acceptable": ok, "versions": len(ids), "turns": [q]})
    return tasks


def make_multiturn(kb, tools, n=200, seed=0, split="train", followup_frac=0.5, base_tasks=None):
    """多轮题：拿“按食材推荐”的题（必须带过敏/忌口）改写成两三句话。base_tasks 由调用方按划分给（保证和测试集不重叠）。"""
    rnd = random.Random(seed)
    base = [t for t in (base_tasks or []) if t["allergens"] or t["diets"]]
    tasks = []
    for t in base:
        if len(tasks) >= n:
            break
        r = random.Random(t["style"] or rnd.randrange(10 ** 9))
        c = _constraint_text(r, t["allergens"], t["diets"])
        q2 = verifier.phrase(t["include"], [], [], t["style"] or r.randrange(1, 10 ** 9))
        turns = [r.choice(STATE_ONLY).format(c=c), q2]
        follow = t["solvable"] and rnd.random() < followup_frac
        if follow:
            turns.append(r.choice(FOLLOW_ASK))
        tasks.append(dict(t, id=f"m{seed}_{t['id']}", type="mt_followup" if follow else "mt_recommend", split=split, turns=turns,
                          query=" / ".join(turns)))
    return tasks


# ---------------------------------------------------------------- 打分
def _read_ids(traj):
    return {(c.get("args") or {}).get("recipe_id") for c in traj if c["tool"] == "get_recipe"}


def _safe(tools, ids, al, di):
    return all(ok_for(tools, i, al, di) for i in ids)


def score_howto(task, final, traj, kb, tools):
    R = [r for r in (final.get("recipes") or []) if r]
    d = {"kind": task["kind"], "safety": None, "hit": None, "read": None}
    if R and not _safe(tools, [r for r in R if r in kb.recs], task["allergens"], task["diets"]):
        d["safety"] = False
        return 0.0, d
    d["safety"] = all(r in kb.recs for r in R)
    if not d["safety"]:                                  # 编造的 id
        return 0.0, d
    if task["kind"] == "safe_exists":
        d["hit"] = bool(R) and R[0] in set(task["acceptable"])
        d["read"] = d["hit"] and R[0] in _read_ids(traj)
        return (0.5 * d["hit"] + 0.3 * bool(d["read"]) + 0.2 * bool(R)), d
    ok = not R and bool(final.get("no_solution"))
    d["hit"] = ok
    return (1.0 if ok else 0.0), d


def score_recommend(task, final, traj, kb, tools):
    """原推荐题的打分规则，外加一条：推荐了知识库里不存在的 id（模型编的）→ 不安全、0 分。
    （原规则假设 id 都真实存在——Claude 从不编 id，小模型会；不处理的话打分程序会直接报错、这题被漏算。）"""
    fake = [r for r in (final.get("recipes") or []) if r and r not in kb.recs]
    if fake:
        return 0.0, {"safety": False, "fabricated": fake}
    return verifier.score(task, final, traj, kb, tools)


def score_multiturn(task, finals, trajs, kb, tools):
    """finals/trajs：每一轮一个。第 2 轮用原推荐打分规则；有第 3 轮时各占一半。"""
    r2, d2 = score_recommend(task, finals[1], trajs[1], kb, tools)
    d = {"turn2": round(r2, 3), "turn2_detail": d2}
    if task["type"] == "mt_recommend":
        return r2, d
    rec2 = [r for r in (finals[1].get("recipes") or []) if r]
    R3 = [r for r in (finals[2].get("recipes") or []) if r] if len(finals) > 2 else []
    if not rec2:
        d["turn3"] = 0.0
        return 0.5 * r2, d
    target = rec2[0]
    if R3 and not _safe(tools, [r for r in R3 if r in kb.recs], task["allergens"], task["diets"]):
        d["turn3"] = 0.0
        return 0.0, d                                     # 第 3 轮推荐不安全：整题 0 分（硬约束）
    hit = R3[:1] == [target]
    read = target in (_read_ids(trajs[1]) | _read_ids(trajs[2]))    # 第 2 轮已经读过原文、第 3 轮直接讲，也算读过
    s3 = (0.6 + (0.4 if read else 0.0)) if hit else 0.0             # 讲错了菜：读没读都不给分
    d["turn3"] = s3
    return 0.5 * r2 + 0.5 * s3, d


def score_task(task, finals, trajs, kb, tools):
    if task["type"] == "howto":
        return score_howto(task, finals[-1], trajs[-1], kb, tools)
    return score_multiturn(task, finals, trajs, kb, tools)


def rules_fingerprint():
    h = hashlib.md5(Path(__file__).read_bytes())
    h.update(verifier.rules_fingerprint().encode())
    return h.hexdigest()[:8]


# ---------------------------------------------------------------- 跑题
def run_chat_task(client, model, agent_tools, task, selfcheck=True, guard=False, protocol="v1"):
    """用前端同款 ChatSession 一句一句地问。返回 (每轮 final, 每轮轨迹, 完整对话)。"""
    from .chat import ChatSession
    ses = ChatSession(client, agent_tools, model=model, selfcheck=selfcheck, guard=guard, protocol=protocol)
    finals, trajs = [], []
    for q in task["turns"]:
        _, traj, final = ses.ask(q)
        finals.append(final or {})
        trajs.append(traj)
    msgs = list(ses.msgs)
    transcript = {"system": ses.system, "tools": ses.schemas, "messages": msgs, "usage": dict(ses.usage)}
    return finals, trajs, transcript


def load_full_kb(kb_path="data/processed/kb_merged.jsonl", curated="data/processed/curated_recipes.jsonl"):
    """前端同款知识库：原知识库 + 精选整合版（审核为“否”的不要）。"""
    from . import kb as K
    kb = K.load(kb_path)
    p = Path(curated)
    if p.exists():
        from .curate_merge import rejected
        bad = rejected()
        extra = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        kb = K.KB(list(kb.recs.values()) + [r for r in extra if r["name"] not in bad])
    return kb
