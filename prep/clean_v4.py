"""用 v4 解析器（带词表）处理 sample_50k.jsonl，输出统计、覆盖率和人工复核清单。
先跑一次 build_lexicon.py 生成词表；没有词表时自动退回内置种子词表（效果会差一些）。
用法： python clean_v4.py            （默认路径 D:\\project\\Cook Agent）"""
import json, random, csv, sys, collections
from pathlib import Path
import ing_parser as P

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\project\Cook Agent")
SAMPLE = ROOT / "data" / "interim" / "sample_50k.jsonl"
LEX = ROOT / "data" / "lexicon" / "lexicon.tsv"
EQUIP = ROOT / "data" / "lexicon" / "lexicon_equipment.txt"
STOP = ROOT / "data" / "lexicon" / "lexicon_stop.txt"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)
random.seed(11)
AD_WORDS = ("公众号", "微信号", "加我微信", "http", "www.")
BAD_STATUS = ("unknown_name", "suspect", "orphan_qty")


def pct(a, b):
    return f"{a / b * 100:.1f}%" if b else "-"


def main():
    if STOP.exists():
        P.add_stopwords([l.strip() for l in STOP.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")])
    if LEX.exists():
        lex = P.load_lexicon(LEX)
        miss = [w for w in P.SEED_FOODS if w not in lex and w not in P.STOP_NAMES]
        if miss:
            print(f"【提示】lexicon.tsv 缺少 {len(miss)} 个内置种子词（如 {miss[:8]}），已自动补上。可能是 lexicon_block.txt / lexicon_equipment.txt 误伤；请重跑 build_lexicon.py。")
            lex.update({w: 10 ** 9 for w in miss})
        P.set_lexicon(lex)
        print("词表:", LEX, "| 词数:", len(lex))
    else:
        P.set_lexicon(P.SEED_FOODS)
        print("【提示】没找到词表，先用内置种子词表。建议先运行 build_lexicon.py")

    if EQUIP.exists():
        P.add_equipment([l.strip() for l in EQUIP.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")])
    with open(SAMPLE, encoding="utf-8") as f:
        recs = [json.loads(l) for l in f if l.strip()]

    status, qtype, flags = collections.Counter(), collections.Counter(), collections.Counter()
    names, unknown = collections.Counter(), collections.Counter()
    examples = collections.defaultdict(list)
    all_items, kept, reasons = [], [], collections.Counter()
    for i, rec in enumerate(recs):
        items = P.parse_recipe_ingredients(rec.get("recipeIngredient") or [])
        for it in items:
            status[it["status"]] += 1
            all_items.append(it)
            if it["status"] == "unknown_name":
                unknown[it["name"]] += 1
                if len(examples[it["name"]]) < 3:
                    examples[it["name"]].append(it["raw"][:40])
        good = [it for it in items if it["status"] == "ok"]
        for it in good:
            qtype[it["qty_type"]] += 1
            names[it["name"]] += 1
            for fl in it["flags"]:
                flags[fl.split(":")[0]] += 1
        real = [it for it in items if it["status"] in ("ok",) + BAD_STATUS]       # 不算标题、注释、器具
        steps = [x.strip() for x in (rec.get("recipeInstructions") or []) if isinstance(x, str) and x.strip()]
        text = (rec.get("name") or "") + (rec.get("description") or "") + " ".join(steps)
        if len(good) < 2:
            why = "too_few_ingredients"
        elif len(good) > 30:
            why = "too_many_ingredients"
        elif real and sum(1 for it in real if it["status"] in BAD_STATUS) / len(real) > 0.3:
            why = "many_unrecognized"
        elif len(steps) < 3:
            why = "too_few_steps"
        elif sum(len(x) for x in steps) < 60:
            why = "steps_too_short"
        elif any(w in text for w in AD_WORDS):
            why = "ad"
        else:
            why = None
        reasons[why or "KEEP"] += 1
        if not why:
            kept.append({"id": f"xcfs_{i}", "name": rec.get("name"), "dish": rec.get("dish"),
                         "description": rec.get("description"), "ingredients": good,
                         "raw_ingredients": rec.get("recipeIngredient") or [],          # 原文整份保留：过敏原/忌口按原文子串匹配，不依赖解析
                         "equipment": [{"name": it["name"], "qty": it["qty"], "unit": it["unit"]} for it in items if it["status"] == "equipment"],
                         "unrecognized": [it["raw"] for it in items if it["status"] in BAD_STATUS],
                         "mentioned_terms": sorted({w for it in items if it["status"] in BAD_STATUS for w in P.scan_terms(it["raw"])}),   # 没解析出来的行里仍然提到的食材词
                         "steps": rec.get("recipeInstructions"), "keywords": rec.get("keywords", [])})

    total, ok = len(all_items), status["ok"]
    real_n = ok + status["unknown_name"] + status["suspect"]
    print("孤立数量行(orphan_qty，名称丢了，不计入覆盖率):", status["orphan_qty"])      # 真正“应该是食材”的条目（不含标题/注释/器具/比例/空行）
    print("【复核提示】名称对错只标 status=ok 的行；status 是 unknown_name/suspect/comment 的行，名称列留空，只标“分类对错”。")
    print("记录数:", len(recs), "| 解析出的条目:", total)
    print(f"【覆盖率】ok / (ok+unknown_name+suspect) = {ok}/{real_n} = {pct(ok, real_n)}   （目标 ≥97%）")
    print("状态:", {k: f"{v} ({pct(v, total)})" for k, v in status.most_common()})
    print("数量类型(仅ok):", {k: f"{v} ({pct(v, ok)})" for k, v in qtype.most_common()})
    print("标记:", dict(flags.most_common()))
    print("记录过滤:", {k: f"{v} ({pct(v, len(recs))})" for k, v in reasons.most_common()})

    print(f"\n不同食材名(ok): {len(names)} | 只出现 1 次: {sum(1 for c in names.values() if c == 1)}")
    unk_items = [it for it in all_items if it["status"] == "unknown_name"]
    UNIT_START = set("克勺个只根片瓣块条颗粒袋盒包碗杯瓶罐把束棵朵段张枚头滴撮节串台寸")
    buckets = collections.Counter()
    for it in unk_items:
        fl = " ".join(it["flags"])
        if it["name"][:1] in UNIT_START:
            buckets["单位残留(克盐/勺生抽)"] += 1
        elif "english" in fl:
            buckets["英文名"] += 1
        elif "head_candidate" in fl or "head_ambiguous" in fl or "split_ambiguous" in fl:
            buckets["身份词/并列，故意不拆"] += 1
        elif len(it["name"]) <= 2:
            buckets["≤2字碎片"] += 1
        else:
            buckets["其他(多半是词表缺词)"] += 1
    print("unknown_name 分桶:", dict(buckets.most_common()))
    ident = collections.Counter(it["name"] for it in unk_items if any(f.startswith(("head_candidate", "head_ambiguous", "split_ambiguous")) for f in it["flags"]))
    print("“故意不拆”里出现最多的名称（多半是真食材，补进 lexicon_extra.txt 后就会变 ok）:", ident.most_common(40))
    sus_items = [it for it in all_items if it["status"] == "suspect"]
    sb = collections.Counter()
    for it in sus_items:
        fl = " ".join(it["flags"])
        sb["注释里带数量" if "comment_with_qty" in fl else
           "句子里夹数量" if "sentence_with_qty" in fl else "名称里带数字" if "digit_in_name" in fl else "其他"] += 1
    print("suspect 分桶:", dict(sb.most_common()))
    comp = sum(1 for it in all_items if "compound_head" in it["flags"])
    print(f"其中 compound_head（整词保留、核心词记在 head 字段）: {comp} 条（不截断名称，但“这是不是食材”只靠词尾判断，复核时留意）")
    print("\n--- 出现次数最多的 unknown_name（很可能是词表漏掉的真食材，确认后写进 lexicon_extra.txt）---")
    for w, k in unknown.most_common(40):
        print(f"  {k:5d}  {w!r:16} 原文示例: {examples[w]}")
    print("\n--- 词表补救出来的条目，随机 30 条（原文 -> 名称 | 备注）---")
    rescued = [it for it in all_items if any(fl.startswith(("lexicon_head", "comment_rescued", "lexicon_split")) for fl in it["flags"])]
    for it in random.sample(rescued, min(30, len(rescued))):
        print(f"  {it['raw']!r} -> {it['name']} | {it['note']}")
    print("\n--- 被判为 suspect 的随机 25 条 ---")
    sus = [it["raw"] for it in all_items if it["status"] == "suspect"]
    for x in random.sample(sus, min(25, len(sus))):
        print("  ", x)

    def pick(pred, k):
        pool = [it for it in all_items if pred(it)]
        return random.sample(pool, min(k, len(pool)))

    review = (pick(lambda it: it["status"] == "ok" and not it["flags"], 120)
              + pick(lambda it: any(fl.startswith(("lexicon_head", "comment_rescued", "lexicon_split")) for fl in it["flags"]), 80)
              + pick(lambda it: it["status"] in BAD_STATUS + ("comment", "equipment"), 80)
              + pick(lambda it: it["qty_type"] in ("ratio", "unit_only", "range"), 40))
    with open(OUT / "parse_review_v4_320.csv", "w", encoding="utf-8-sig", newline="") as g:
        w = csv.writer(g)
        # 两列分开标：名称对错 = name 是不是对的食材名（只对 ok 条目有意义，其余可留空）；
        #            分类对错 = status（ok/comment/equipment/unknown_name…）判得对不对
        w.writerow(["raw", "name", "modifiers", "form", "brand", "qty", "unit", "qty_type", "optional", "alternatives", "note",
                    "flags", "status", "整行解析结果", "名称对错(对/错)", "分类对错(对/错)", "备注"])
        for it in review:
            w.writerow([it["raw"], it["name"], "/".join(it["modifiers"]), it["form"], it["brand"], it["qty"], it["unit"],
                        it["qty_type"], it["optional"], "/".join(it["alternatives"]), it["note"], " ".join(it["flags"]),
                        it["status"], it.get("line_out", ""), "", "", ""])
    with open(OUT / "clean_sample_v4.jsonl", "w", encoding="utf-8") as g:
        for r in kept:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("\n保留记录:", len(kept), "->", OUT / "clean_sample_v4.jsonl")


if __name__ == "__main__":
    main()
