"""精选菜谱 第 3 步：没有 HowToCook 版本的常见菜，从下厨房的多个版本整合出一份标准菜谱，导出给人工审核。
做法：
1. 候选：下厨房里属于这道菜的所有版本（同一道菜的不同叫法也算，如 番茄炒蛋/西红柿炒鸡蛋），按完整度分取最高的 3 个。
2. 整合：让模型照 HowToCook 的标准写一份（用量到克、步骤写清火候时间），每样用料、每个步骤都标明来自哪个版本；
   三个版本都没写的用量标“建议”，经验提示单独放 tip。模型必须通过 submit_recipe 工具交结构化结果（不会解析失败）。
3. 输出：data/processed/curated_recipes.jsonl（知识库格式，source=curated）+ data/lexicon/curated_review.csv（人工审核表）。
用法（项目根目录）：
  python -m agent.curate_merge --dry-run          只打印第一道菜的提示词，不花钱
  python -m agent.curate_merge --n 10             先整合 10 道看效果
  python -m agent.curate_merge                    整合剩下的全部（已做过的自动跳过）"""
import argparse, csv, json, re, time, collections
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .build_curated import clean_name, same_key
from .kb import recipe_quality

KB_PATH = Path("data/processed/kb_merged.jsonl")
DISHES = Path("data/lexicon/curated_dishes.csv")
OUT = Path("data/processed/curated_recipes.jsonl")
REVIEW = Path("data/lexicon/curated_review.csv")
PRICE = {"claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.10, 0.50)}

SUBMIT = {"name": "submit_recipe", "description": "提交整合好的标准菜谱。",
          "input_schema": {"type": "object", "required": ["servings", "time_min", "difficulty", "ingredients", "steps"], "properties": {
              "servings": {"type": "integer", "description": "几人份（统一到 2~3 人份）"},
              "time_min": {"type": "array", "items": {"type": "integer"}, "description": "总耗时范围（分钟），含腌制/发酵等等待时间，如 [30, 40]"},
              "difficulty": {"type": "integer", "description": "难度 1~5"},
              "ingredients": {"type": "array", "items": {"type": "object", "required": ["name", "amount", "group", "from"], "properties": {
                  "name": {"type": "string", "description": "食材名（通用叫法，不带品牌）"},
                  "amount": {"type": "string", "description": "用量，尽量到克/毫升，如 300g、15ml、2 个"},
                  "group": {"type": "string", "enum": ["主料", "配料", "调味"]},
                  "from": {"type": "array", "items": {"type": "string"}, "description": "来自哪些版本，如 [\"1\",\"3\"]；三个版本都没写用量、是你建议的，写 [\"建议\"]"}}}},
              "steps": {"type": "array", "items": {"type": "object", "required": ["title", "text", "from"], "properties": {
                  "title": {"type": "string", "description": "动词开头的短标题，如“腌鸡丁”"},
                  "text": {"type": "string", "description": "具体做法：用量、火候、时间、怎么判断到位"},
                  "tip": {"type": "string", "description": "可选：版本里没有、你根据常识补的经验提示"},
                  "from": {"type": "array", "items": {"type": "string"}}}}},
              "pitfalls": {"type": "array", "items": {"type": "string"}, "description": "最多 2 条易错点"},
              "differences": {"type": "string", "description": "几个版本主要差在哪、你怎么取舍的（一两句）"},
              "check": {"type": "array", "items": {"type": "string"}, "description": "需要人工重点核对的地方（如“三个版本的糖量差很多，取了中间值”）"}}}}

PROMPT = """你是严谨的中餐菜谱编辑。下面是「{dish}」的 {k} 个用户上传版本，质量参差不齐。请整合成一份标准菜谱，标准参照 HowToCook：
- 目标是这道菜最基本、最常见的做法。某个版本是明显的变种（加了特殊配料、换了做法）时，以其它版本为主，不要把变种的特色揉进来。
- 只用这几个版本里出现过的食材和做法；版本之间冲突时，取多数或最合理的，并在 differences 里说明。
- 用量尽量到克/毫升，统一到 2~3 人份；版本里写“适量/少许/一丢丢”或没写的，给出合理建议用量，from 写 ["建议"]。
- 不是食材的词（如“爱心”“吃货的欲望”）不要。版本步骤里用到、但原料表漏写的食材要补进用料。
- 步骤按实际操作顺序，每步写清火候、时间范围、怎么判断到位；版本里只是提醒的话并进相关步骤或易错点。
- 版本里都没有、你根据常识补的提示只能写在 tip 里，不能混进 text。
- 每样用料、每个步骤的 from 都要如实标明来源版本编号。
最后调用 submit_recipe 提交。

{versions}"""


def fmt_version(i, r):
    ings = "；".join(r.get("raw_ingredients") or [i.get("name", "") for i in r.get("ingredients", [])])
    steps = "\n".join(f"  {j}. {s}" for j, s in enumerate(r.get("steps") or [], 1))
    extra = (r.get("extra") or "").strip()
    return f"【版本 {i}】{r.get('name')}（id {r['id']}）\n原料：{ings}\n步骤：\n{steps}" + (f"\n小贴士：{extra[:300]}" if extra else "")


def load_dishes(path=DISHES):
    for enc in ("utf-8-sig", "gbk"):
        try:
            return list(csv.DictReader(open(path, encoding=enc)))
        except UnicodeDecodeError:
            pass
    return []


def closeness(d, r):
    """菜名有多“正宗”：0 = 清洗后就是这道菜；1 = 只多 1~2 个字（如“家常土豆泥”）；2 = 变种（“奶油芝士焗土豆泥”）。
    先挑名字最正的，再在同一档里挑完整度高的——避免把三个不同变种揉成一道菜。"""
    c = same_key(clean_name(r.get("name") or ""))
    k = same_key(d)
    if c == k:
        return 0
    return 1 if k in c and len(c) <= len(k) + 2 else 2


def candidates(kb_recs, dishes):
    """每道菜的候选版本：dish 分组或清洗后的菜名属于这道菜（同一叫法键），按完整度分取前 3。"""
    by_key = collections.defaultdict(list)
    for r in kb_recs:
        if r.get("source") in ("howtocook", "curated"):
            continue
        keys = {same_key(r.get("dish") or ""), same_key(clean_name(r.get("name") or ""))}
        for k in keys:
            if k:
                by_key[k].append(r)
    out = {}
    for d in dishes:
        k = same_key(d)
        pool = {r["id"]: r for r in by_key.get(k, [])}
        ranked = sorted(pool.values(), key=lambda r: (closeness(d, r), -recipe_quality(r)))
        out[d] = ranked[:3]
    return out


def to_record(dish, src, a):
    """模型结果 → 知识库记录（和 kb.py 兼容：过敏检查看 raw_ingredients + mentioned_terms + steps，所以 tip 也放进 mentioned_terms）。"""
    ings = a.get("ingredients") or []
    rec = {"id": f"cur_{dish}", "name": dish, "dish": dish, "source": "curated",
           "servings": a.get("servings"), "time_min": a.get("time_min"), "difficulty": a.get("difficulty"),
           "ingredients": [], "raw_ingredients": [], "unrecognized": [], "mentioned_terms": [],
           "steps": [], "tips": [], "pitfalls": a.get("pitfalls") or [], "from_ids": [r["id"] for r in src],
           "differences": a.get("differences", ""), "check": a.get("check") or [], "ing_groups": []}
    for x in ings:
        m = re.match(r"\s*([\d.]+)\s*([a-zA-Z一-龥]*)", x.get("amount") or "")
        rec["ingredients"].append({"name": x.get("name"), "qty": float(m.group(1)) if m else None, "unit": m.group(2) if m else None,
                                   "group": x.get("group"), "suggested": "建议" in (x.get("from") or [])})
        rec["raw_ingredients"].append(f"{x.get('name')} {x.get('amount', '')}".strip())
    for s in a.get("steps") or []:
        rec["steps"].append(f"{s.get('title')}：{s.get('text')}")
        rec["tips"].append(s.get("tip") or "")
        if s.get("tip"):
            rec["mentioned_terms"].append(s["tip"])
    return rec


def review_row(rec, a):
    ings = "\n".join(f"[{x.get('group')}] {x.get('name')} {x.get('amount')}" + ("（建议）" if "建议" in (x.get("from") or []) else "")
                     for x in a.get("ingredients") or [])
    steps = "\n".join(f"{i}. {s.get('title')}：{s.get('text')}" + (f"\n   💡 {s['tip']}" if s.get("tip") else "")
                      for i, s in enumerate(a.get("steps") or [], 1))
    t = rec.get("time_min") or []
    return {"菜名": rec["name"], "审核": "", "修改意见": "", "需重点核对": "\n".join(rec["check"]),
            "份量": rec.get("servings"), "耗时(分钟)": "~".join(map(str, t)), "难度": rec.get("difficulty"),
            "用料": ings, "做法": steps, "易错点": "\n".join(rec["pitfalls"]), "版本差异": rec["differences"],
            "来源版本": " / ".join(rec["from_ids"])}


def merge_one(client, model, dish, src):
    """这个模型不支持强制调用工具（tool_choice=tool），改为自动模式 + 提示词要求调用；没调用就追加提醒再要一次（最多 2 次）。"""
    versions = "\n\n".join(fmt_version(i, r) for i, r in enumerate(src, 1))
    msgs = [{"role": "user", "content": PROMPT.format(dish=dish, k=len(src), versions=versions)}]
    tok_in = tok_out = 0
    for _ in range(3):
        resp = client.messages.create(model=model, max_tokens=8192, tools=[SUBMIT], messages=msgs)
        tok_in += resp.usage.input_tokens
        tok_out += resp.usage.output_tokens
        use = next((b for b in resp.content if getattr(b, "type", "") == "tool_use" and b.name == "submit_recipe"), None)
        if use is not None:
            return use.input, type("U", (), {"input_tokens": tok_in, "output_tokens": tok_out})()
        msgs += [{"role": "assistant", "content": resp.content},
                 {"role": "user", "content": "请直接调用 submit_recipe 工具提交结果，不要用文字回答。"}]
    raise RuntimeError("模型 3 次都没有调用 submit_recipe")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--n", type=int, default=0, help="这次最多整合几道（0 = 全部）")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    from . import kb as K
    kb = K.load(KB_PATH)
    todo = [r["菜名"].strip() for r in load_dishes() if (r.get("保留") or "").strip() == "是" and not (r.get("HowToCook_id") or "").strip()]
    done = {json.loads(l)["name"] for l in open(OUT, encoding="utf-8")} if OUT.exists() else set()
    cands = candidates(kb.recs.values(), todo)
    few = [d for d in todo if len(cands[d]) < 2]
    todo = [d for d in todo if d not in done and len(cands[d]) >= 2]
    if args.n:
        todo = todo[:args.n]
    print(f"待整合 {len(todo)} 道（已完成 {len(done)}；候选版本不足 2 个、跳过 {len(few)} 道：{'、'.join(few[:10])}）")
    if args.dry_run:
        d = todo[0]
        print(PROMPT.format(dish=d, k=len(cands[d]), versions="\n\n".join(fmt_version(i, r) for i, r in enumerate(cands[d], 1))))
        return
    import anthropic
    client = anthropic.Anthropic(max_retries=5)
    t0, cost, ok = time.time(), 0.0, 0
    p_in, p_out = PRICE.get(args.model, (2, 10))
    OUT.parent.mkdir(parents=True, exist_ok=True)

    def job(d):
        try:
            return d, *merge_one(client, args.model, d, cands[d]), None
        except Exception as e:                                       # 一道失败不影响其它
            return d, None, None, e
    with ThreadPoolExecutor(args.workers) as ex, open(OUT, "a", encoding="utf-8") as f:
        for d, a, u, err in ex.map(job, todo):
            if err:
                print(f"  ✗ {d}：{type(err).__name__}: {err}")
                continue
            rec = to_record(d, cands[d], a)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cost += (u.input_tokens * p_in + u.output_tokens * p_out) / 1e6
            ok += 1
            print(f"  ✓ {d}（{len(rec['ingredients'])} 样用料，{len(rec['steps'])} 步）")
    write_review()
    print(f"完成 {ok}/{len(todo)} 道，用时 {time.time() - t0:.0f} 秒，花费约 ${cost:.2f}")
    print(f"审核表：{REVIEW}（“审核”列填 通过 / 改 / 否；填“否”的不会进入精选）")


def write_review():
    """把所有整合结果写成审核表；已经填过的“审核/修改意见”保留。"""
    if not OUT.exists():
        return
    old = {}
    if REVIEW.exists():
        for r in load_dishes(REVIEW):
            old[r["菜名"]] = r
    rows = []
    for l in open(OUT, encoding="utf-8"):
        rec = json.loads(l)
        a = {"ingredients": [{"group": i.get("group"), "name": i["name"], "amount": raw.split(" ", 1)[-1] if " " in raw else "",
                              "from": ["建议"] if i.get("suggested") else []} for i, raw in zip(rec["ingredients"], rec["raw_ingredients"])],
             "steps": [{"title": s.split("：", 1)[0], "text": s.split("：", 1)[-1], "tip": t} for s, t in zip(rec["steps"], rec["tips"])]}
        row = review_row(rec, a)
        if rec["name"] in old:
            row["审核"], row["修改意见"] = old[rec["name"]].get("审核", ""), old[rec["name"]].get("修改意见", "")
        rows.append(row)
    if not rows:
        return
    with open(REVIEW, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rejected(path=REVIEW):
    """审核表里填了“否”的菜名。"""
    return {r["菜名"] for r in load_dishes(path) if (r.get("审核") or "").strip() == "否"} if Path(path).exists() else set()


if __name__ == "__main__":
    main()
