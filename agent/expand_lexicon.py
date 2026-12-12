"""扩充食材说法表：让 Haiku 给菜谱库里最常见的食材列出“老百姓的别的叫法”和“能顶替的东西”，生成待核对表。
  第 1 步（约 $0.1~0.5）：python -m agent.expand_lexicon --top 400
          → data/lexicon/alias_suggest.csv（和 ingredient_canon.csv 同样的列，你用 Excel 打开核对）
  第 2 步（你核对）：错的在“改为”一栏填 是 / 可替代 / 否；不确定的整行删掉；对的不用动
  第 3 步：python -m agent.expand_lexicon --merge
          → 追加进 data/lexicon/ingredient_canon.csv（已有的不重复加），以后检索、自检、评测打分都按新表

规则（和现有归一表一致，有方向：“用户说的”能不能满足“菜谱写的”）：
  是     = 同一样东西的不同叫法（洋芋 → 土豆）
  可替代 = 不是同一样，但做菜时一般能顶替，口味会变（火腿肠 → 火腿）；推荐时只放“备选”
注意：这张表只影响“食材对食材”的匹配；过敏 / 忌口检查用的是另一套规则，不受影响。"""
import argparse, collections, csv, json, time
from pathlib import Path
from .normalize import canon, clean_term, CANON_PATH

OUT = Path("data/lexicon/alias_suggest.csv")
COLS = ["用户说的", "菜谱写的", "能满足(是/可替代/否)", "把握", "用户说的·出现菜谱数", "菜谱写的·出现菜谱数", "改为(错才填：是/可替代/否)", "备注"]
SUBMIT = {"name": "submit_aliases", "description": "提交这一批食材的别名和可替代品。",
          "input_schema": {"type": "object", "properties": {"items": {"type": "array", "items": {"type": "object", "properties": {
              "name": {"type": "string", "description": "菜谱里的写法（原样抄题目里的）"},
              "aliases": {"type": "array", "items": {"type": "string"}, "description": "同一样东西的其它叫法：地方叫法、俗称、常见错别字；没有就空"},
              "substitutes": {"type": "array", "items": {"type": "string"}, "description": "不是同一样、但家常做菜一般能顶替它的食材（最多 3 个）；没有就空"},
              "confidence": {"type": "string", "enum": ["高", "中", "低"]}},
              "required": ["name", "aliases", "substitutes", "confidence"]}}}, "required": ["items"]}}
PROMPT = """下面是中文菜谱里常见的食材写法。对每一个，列出：
1. aliases：普通人在家说话时对**同一样东西**的其它叫法（地方叫法、俗称、常见错别字）。必须是同一样东西，比如“洋芋”=“土豆”；
   不要列品种不同的（“红薯”≠“紫薯”），不要列加工后变成别的东西的（“火腿肠”≠“火腿”）。
2. substitutes：家常做菜时一般**能顶替**它、但不是同一样的东西（最多 3 个）。
没有就给空列表，宁缺毋滥。只调用一次 submit_aliases 提交全部结果。
食材：{names}"""


def kb_freq(path):
    cnt = collections.Counter()
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        cnt.update({canon(i["name"]) for i in r.get("ingredients", []) if i.get("name")})
    return cnt


def ask(client, model, names):
    msgs = [{"role": "user", "content": PROMPT.format(names="、".join(names))}]
    for _ in range(3):                                           # 不支持强制调用工具：没调用就提醒一次再要
        resp = client.messages.create(model=model, max_tokens=8000, tools=[SUBMIT], messages=msgs)
        for b in resp.content:
            if b.type == "tool_use" and b.name == "submit_aliases":
                return b.input.get("items", []), resp.usage
        msgs += [{"role": "assistant", "content": resp.content}, {"role": "user", "content": "请调用 submit_aliases 提交。"}]
    return [], resp.usage


def suggest(a):
    import anthropic
    client = anthropic.Anthropic(max_retries=5)
    cnt = kb_freq(a.kb)
    top = [n for n, _ in cnt.most_common(a.top) if len(n) >= 1]
    rows, cost, t0 = [], 0.0, time.time()
    for i in range(0, len(top), a.batch):
        batch = top[i:i + a.batch]
        items, u = ask(client, a.model, batch)
        cost += (u.input_tokens * 0.10 + u.output_tokens * 0.50) / 1e6        # Haiku 5.5 价格（和 app.py 的 PRICE 一致，美元 / 百万 token）
        for it in items:
            name = canon(it.get("name", ""))
            if name not in cnt:
                continue
            for kind, vals in (("是", it.get("aliases") or []), ("可替代", it.get("substitutes") or [])):
                for v in vals:
                    v = canon(str(v).strip())
                    if not v or v == name or clean_term(v) == name:          # 已经能对上的不用加
                        continue
                    rows.append({"用户说的": v, "菜谱写的": name, "能满足(是/可替代/否)": kind, "把握": it.get("confidence", ""),
                                 "用户说的·出现菜谱数": cnt.get(v, 0), "菜谱写的·出现菜谱数": cnt[name], "改为(错才填：是/可替代/否)": "", "备注": ""})
        print(f"  {min(i + a.batch, len(top))}/{len(top)} 个食材，已生成 {len(rows)} 条，约 ${cost:.3f}，{time.time() - t0:.0f} 秒")
    have = existing()
    rows = [r for r in rows if (r["用户说的"], r["菜谱写的"]) not in have]
    rows.sort(key=lambda r: (r["能满足(是/可替代/否)"] != "是", -r["菜谱写的·出现菜谱数"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8-sig", newline="") as f:                 # utf-8-sig：Excel 打开不乱码
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    print(f"\n共 {len(rows)} 条待核对（“是” {sum(r['能满足(是/可替代/否)'] == '是' for r in rows)} 条），约 ${cost:.3f} → {OUT}")
    print("用 Excel 打开核对：错的在“改为”一栏填 是/可替代/否，拿不准的整行删掉。核对完运行：python -m agent.expand_lexicon --merge")


def existing():
    have = set()
    if CANON_PATH.exists():
        with open(CANON_PATH, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                have.add((canon((r.get("用户说的") or "").strip()), canon((r.get("菜谱写的") or "").strip())))
    return have


def merge(a):
    if not OUT.exists():
        print(f"没有 {OUT}：先运行 python -m agent.expand_lexicon")
        return
    for enc in ("utf-8-sig", "gbk"):                                          # Excel 另存后可能变成 GBK
        try:
            with open(OUT, encoding=enc, newline="") as f:
                new = list(csv.DictReader(f))
            break
        except UnicodeDecodeError:
            new = []
    have = existing()
    add = [r for r in new if r.get("用户说的") and r.get("菜谱写的") and (canon(r["用户说的"]), canon(r["菜谱写的"])) not in have]
    write_header = not CANON_PATH.exists()
    if not write_header and not CANON_PATH.read_bytes().endswith(b"\n"):    # 原文件最后一行没换行：先补一个
        with open(CANON_PATH, "a", encoding="utf-8") as f:
            f.write("\n")
    with open(CANON_PATH, "a", encoding="utf-8-sig" if write_header else "utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if write_header:
            w.writeheader()
        w.writerows(add)
    print(f"已追加 {len(add)} 条到 {CANON_PATH}（跳过已有的 {len(new) - len(add)} 条）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default="data/processed/kb_merged.jsonl")
    ap.add_argument("--top", type=int, default=400, help="取菜谱库里最常见的多少个食材")
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--merge", action="store_true", help="把核对好的 alias_suggest.csv 并进 ingredient_canon.csv")
    a = ap.parse_args()
    merge(a) if a.merge else suggest(a)


if __name__ == "__main__":
    main()
