"""解析 HowToCook（A 层）：Markdown 菜谱 -> 与 clean_sample_v4.jsonl 同格式的 jsonl + 抽查表。
用法（项目根目录）：
    python htc_parse.py                      默认读 data\\howtocook\\HowToCook-master\\dishes
    python htc_parse.py <dishes 目录> <项目根目录>
输出（data\\processed\\）：
    htc_recipes.jsonl        解析后的菜谱（source="howtocook"）
    htc_review.csv           抽查表：所有非 ok 行 + 150 条随机 ok 行（名称对错列填 对/错）
    htc_report.txt           统计（可直接贴回来）
HowToCook 是 Unlicense（公有领域），可自由使用。"""
import re, sys, json, csv, random, collections
from pathlib import Path
import ing_parser as P

ROOT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(r"D:\project\Cook Agent")
def find_dishes():
    """没给路径时，在 data 目录下自动找 dishes 文件夹（里面有 meat_dish 之类的分类目录）。"""
    for base in (ROOT / "data", ROOT):
        if base.exists():
            for p in base.rglob("dishes"):
                if p.is_dir() and (p / "meat_dish").exists():
                    return p
    return ROOT / "data" / "howtocook" / "HowToCook-master" / "dishes"


DISHES = Path(sys.argv[1]) if len(sys.argv) > 1 else find_dishes()
OUT = ROOT / "data" / "processed"
LEXD = ROOT / "data" / "lexicon"
IMG = (".jpg", ".jpeg", ".png", ".webp", ".gif")
random.seed(7)


def setup_parser():
    stop, equip, lex = LEXD / "lexicon_stop.txt", LEXD / "lexicon_equipment.txt", LEXD / "lexicon.tsv"
    rd = lambda p: [l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    if stop.exists():
        P.add_stopwords(rd(stop))
    if lex.exists():
        d = P.load_lexicon(lex)
        d.update({w: 10 ** 9 for w in P.SEED_FOODS if w not in P.STOP_NAMES})
        d.update({w: 10 ** 6 for w in ("凉水", "开水", "温水", "热水", "冷水", "冰水", "沸水")})   # HTC 常写“凉水：没过食材”
        P.set_lexicon(d)
        src = f"lexicon.tsv ({len(d)} 词)"
    else:
        P.set_lexicon(P.SEED_FOODS)
        src = "内置种子词表（没找到 lexicon.tsv，效果会差一些）"
    if equip.exists():
        P.add_equipment(rd(equip))
    return src


def sections(text):
    """按 '## ' 切分；返回 (title, {section_name: [lines]}, preface_lines)。"""
    title, pre, secs, cur = "", [], {}, None
    for ln in text.splitlines():
        if ln.startswith("# ") and not title:
            title = ln[2:].strip()
        elif ln.startswith("## "):
            cur = ln[3:].strip()
            secs[cur] = []
        elif cur is None:
            pre.append(ln)
        else:
            secs[cur].append(ln)
    return title, secs, pre


def list_items(lines):
    """'- xxx' 列表项（含缩进的子项），带上最近的 '### 小标题' 作为 group。"""
    out, group = [], ""
    for ln in lines:
        m = re.match(r"^#{3,}\s*(.+)$", ln)
        if m:
            group = m.group(1).strip()
            continue
        m = re.match(r"^(\s*)[-*+]\s+(.*\S)\s*$", ln)
        if m:
            out.append((group, m.group(2), len(m.group(1).replace("\t", "    "))))
    return out


PARENT_RE = re.compile(r"^(?P<n>.+?)(?:的)?(?:用量为?|用量|量)?\s*[=＝:：]?\s*$")
OPEN_RE = re.compile(r"^(?P<n>[^=＝:：\d]{1,12}?)(?:的?用量为?)?\s*[=＝:：]?\s*$")


def normalize_calc(items):
    """HowToCook 计算段的特有写法 -> ing_parser 能认的写法。
    返回 [(group, text_for_parser, flags)]。"""
    out, i = [], 0
    while i < len(items):
        g, t, ind = items[i]
        flags = []
        t = t.strip().rstrip("。；;")
        t = re.sub(r"(\d)\s*[lL](?![A-Za-z])", r"\1升", t)        # 5L / 1.5 l -> 升（ing_parser 的单位表没有 L）
        nxt = items[i + 1] if i + 1 < len(items) else None
        has_child = bool(nxt and nxt[2] > ind)
        # 父项没有数量、也没有等号，下面缩进了子项：这是分组标题（“必须配料”“进阶配料”），不是食材
        if has_child and not re.search(r"[\d=＝]", t) and not re.search(r"(用量为?|[:：])\s*$", t):
            gname = t.strip("：:")
            i += 1
            while i < len(items) and items[i][2] > ind:
                g2, t2, ind2 = items[i]
                sub = normalize_calc([(gname, t2, 0)])
                out.extend(sub)
                i += 1
            continue
        # 父项只有名称（“五花肉的用量为”“姜 =”），数量在下一层子项里
        if has_child and not re.search(r"\d", t) and OPEN_RE.match(t) and re.search(r"(用量为?|=|＝|[:：])\s*$", t):
            name = OPEN_RE.match(t).group("n").strip()
            t = f"{name} {nxt[1].strip()}"
            i += 1
            while i + 1 < len(items) and items[i + 1][2] > ind:      # 更深的子项（如“0.3 斤/女人”）当备注
                i += 1
        if re.search(r"份数|[*×]\s*\d+\s*人|/\s*(?:男|女)?人|每人|人均", t):
            flags.append("per_serving")
        m = re.match(r"^(?P<n>[^\d，,：:]{1,6}?)共需\s*(?P<q>\d+(?:\.\d+)?\s*(?:克|g|斤|ml|个|只)?)", t)   # “青菜共需 455 克，其中…比例自定”
        if m:
            t = f"{m.group('n')} {m.group('q')}"
            flags.append("group_total")
        t = re.sub(r"比?拳头大(?:小|一点)?的?|(?:中等|较大|大号)?(?:大小|个头)的?|中等的?|较大的", "", t) if re.search(r"拳头|大小|个头|中等|较大", t) else t   # 大小形容词不是名称
        t = re.sub(r"^(中粗|中细)(?=[一-鿿])", "", t)                                # 中粗辣椒面 -> 辣椒面
        m = re.match(r"^(?P<n>[一-鿿]{1,4})[:：]\s*没过\S{0,4}的量", t)               # “凉水：没过食材的量即可”：水，量按锅定
        if m and not re.search(r"\d", t):
            t = m.group("n")
            flags.append("qty_descriptive")
        m = re.search(r"[*×]\s*(\S{1,4}?)\s*/\s*个\s*$", t)                        # “食用油 = 4ml * 鸡蛋/个”：每个鸡蛋 4ml
        if m:
            flags.append("per_ref:" + m.group(1))
            t = t[:m.start()].rstrip()
        t = re.sub(r"[，,]?\s*向[上下]取整", "", t)
        m = re.search(r"(\S{1,6}斤数)\s*[*×]", t)
        if m:
            flags.append("per_ref:" + m.group(1))
        t = re.sub(r"\s*[*×]\s*份数", "", t)
        t = re.sub(r"份数\s*[*×]\s*", "", t)
        t = re.sub(r"\S{1,6}斤数\s*[*×]\s*", "", t)
        t = re.sub(r"\s*[*×]\s*\d+\s*人", "", t)
        t = re.sub(r"\s*/\s*(?:男|女)?人", "", t)
        m = re.match(r"^(?P<n>.+?)的?用量为?\s*[:：]?\s*(?P<q>.*)$", t)        # “XX的用量为 Q”
        if m and m.group("q").strip():
            t = f"{m.group('n').strip()} {m.group('q').strip()}"
        pcs = [p.strip() for p in re.split(r"[，,]", t)]                          # “黑鳕鱼，带皮，2 片，450g”“姜，13g”
        if len(pcs) >= 2 and pcs[0] and not re.search(r"\d", re.sub(r"[（(][^）)]*[）)]", "", pcs[0])):
            qpos = [k for k, p in enumerate(pcs[1:], 1) if re.match(r"^(?:约|大约)?\s*\d", p)]
            if qpos:
                notes = [p for k, p in enumerate(pcs[1:], 1) if k != qpos[0] and p]
                t = f"{pcs[0]} {pcs[qpos[0]]}" + (f"（{'；'.join(notes)}）" if notes else "")
        if re.search(r"[=＝]", t):                                                # “名称 = 数量”
            lhs, rhs = [x.strip() for x in re.split(r"[=＝]", t, maxsplit=1)]
            lhs = re.sub(r"(?:的)?(?:数量|用量|总量|量)$", "", lhs) or lhs
            rhs = rhs.replace("～", "-").replace("~", "-")
            if not rhs or not re.search(r"[\d一二两三四五六七八九十半]|适量|少许|若干", rhs):   # 右边没有数量（“姜量 = 蒜量”）：只留名称
                t = lhs
                flags.append("qty_descriptive")
            else:
                alone = P.parse_ingredient(rhs)
                t = rhs if (len(alone) == 1 and alone[0]["status"] == "ok" and alone[0]["name"]) else f"{lhs} {rhs}"
        t = re.sub(r"^([^\d：:]{1,10})[：:]\s*(?=\d)", r"\1 ", t)               # “米：100ml-200ml”
        t = re.sub(r"(\d+(?:\.\d+)?)\s*([a-zA-Z克斤毫升]{1,3})\s*[-~～—－]\s*(\d+(?:\.\d+)?)\s*\2", r"\1-\3\2", t)   # 100ml-200ml -> 100-200ml
        t = t.strip()
        if t:
            out.append((g, t, flags))
        i += 1
    return out


def parse_steps(lines):
    steps, groups, cur, group = [], [], None, ""
    for ln in lines:
        m = re.match(r"^#{3,}\s*(.+)$", ln)
        if m:
            group = m.group(1).strip()
            continue
        m = re.match(r"^\s{0,3}\d+[.、)]\s*(.*\S)\s*$", ln)
        if m:
            cur = len(steps)
            steps.append(m.group(1))
            groups.append(group)
            continue
        m = re.match(r"^\s+[-*+]\s+(.*\S)\s*$", ln)
        if m and cur is not None:
            steps[cur] += "；" + m.group(1)
            continue
        s = ln.strip()
        if s and cur is None and not s.startswith("!["):      # 没有编号的步骤段落
            steps.append(s)
            groups.append(group)
    return steps, groups


def stated_minutes(desc):
    m = re.search(r"(?:约|大约|预计[^，。；]{0,12}?|耗时约?|需要|只需)\s*(\d+(?:\.\d+)?)\s*(分钟|小时|个小时)", desc)
    if not m:
        return None
    v = float(m.group(1))
    return int(round(v * 60)) if "小时" in m.group(2) else int(round(v))


def step_minutes(steps):
    tot = 0
    for s in steps:
        for v, u in re.findall(r"(\d+(?:\.\d+)?)\s*(分钟|小时)", s):
            tot += float(v) * (60 if u == "小时" else 1)
    return int(round(tot)) or None


def learn_required(files):
    """A 层自带人工整理的“必备原料”清单，名称可信；把其中的短名称并进词表（只在这份数据里用）。"""
    names = set()
    for fp in files:
        _, secs, _ = sections(fp.read_text(encoding="utf-8", errors="replace"))
        for k, v in secs.items():
            if "必备原料" in k:
                for _, t, _ in list_items(v):
                    t = re.sub(r"[（(].*$", "", t).strip()
                    if 1 <= len(t) <= 8 and not re.search(r"[\d的了，,。:：=*]", t) and not P.EQUIP_RE.search(t) and t not in P.STOP_NAMES:
                        names.add(t)
    cur = dict(P._LEXC) if P._LEXC else {w: 1 for w in (P._LEX or [])}
    cur.update({w: 10 ** 6 for w in names})
    P.set_lexicon(cur)
    return len(names)


def load_prev_review(path):
    """读已有的抽查表（Excel 另存的可能是 utf-8-sig 或 gbk），返回 {(recipe, raw, name, status): (名称对错, 分类对错, 备注)}，只含填过的行。"""
    if not path.exists():
        return {}
    for enc in ("utf-8-sig", "gbk"):
        try:
            with open(path, encoding=enc, newline="") as f:
                rows = list(csv.reader(f))
            break
        except (UnicodeDecodeError, OSError):
            rows = None
    if not rows or len(rows[0]) < 13:
        return {}
    out = {}
    for r in rows[1:]:
        if len(r) >= 13 and any(x.strip() for x in r[10:13]):
            out[(r[0], r[1], r[2], r[8])] = (r[10], r[11], r[12])
    return out


def main():
    src = setup_parser()
    files = sorted(p for p in DISHES.rglob("*.md") if "template" not in p.parts)
    print("菜谱目录:", DISHES, f"| 找到 {len(files)} 个 .md")
    if not files:
        raise SystemExit("没找到菜谱文件。请把 dishes 文件夹的路径作为参数传进来：python htc_parse.py \"...\\dishes\"")
    src += f" + 必备原料自建 {learn_required(files)} 词"
    recs, review_rows, st = [], [], collections.Counter()
    miss_req, req_total, req_hit = collections.Counter(), 0, 0
    n_img = n_cal = n_per = n_serv = 0
    for fp in files:
        text = fp.read_text(encoding="utf-8", errors="replace")
        title, secs, pre = sections(text)
        if not secs:
            continue
        rel = fp.relative_to(DISHES)
        category = rel.parts[0]
        name = re.sub(r"的做法\s*$", "", title) or fp.stem
        meta = "\n".join(pre)
        desc = "\n".join(l for l in pre if l.strip() and not l.startswith("预估")).strip()
        diff = len(re.findall("★", meta))
        mk = re.search(r"预估卡路里[：:]\s*(\d+)", meta)
        req_sec = next((v for k, v in secs.items() if "必备原料" in k), [])
        calc_sec = next((v for k, v in secs.items() if k.startswith("计算")), [])
        op_sec = next((v for k, v in secs.items() if k.startswith("操作")), [])
        extra_sec = next((v for k, v in secs.items() if "附加" in k), [])
        calc_items = normalize_calc(list_items(calc_sec))
        req_items = [(g, t) for g, t, _ in list_items(req_sec)]

        raw_calc = [t for _, t, _ in calc_items]
        items = []
        for g, t, fl in calc_items:
            for it in P.parse_recipe_ingredients([t]):
                it["group"] = g or it.get("group", "")
                it["flags"] = list(it["flags"]) + fl
                items.append(it)
        good = [it for it in items if it["status"] == "ok"]
        for it in items:
            st[it["status"]] += 1
        # 必备原料清单：只有名称（和器具）；用来做“自洽性检查”和补充过敏原文
        req_names, tools = [], []
        for _, t in req_items:
            for it in P.parse_ingredient(t):
                if it["status"] == "ok":
                    req_names.append(it["name"])
                elif it["status"] == "equipment":
                    tools.append(it["name"])
        calc_names = [it["name"] for it in good]
        have = lambda r: any(r in n or n in r for n in calc_names) or any(r in t for t in raw_calc)
        for r in req_names:                                                   # 自洽性：补充之前，必备原料有多少能在计算段找到
            req_total += 1
            if have(r):
                req_hit += 1
            else:
                miss_req[r] += 1
        for r in dict.fromkeys(req_names):                                    # 必备原料里有、计算段没写的：补成“无数量”食材
            if not have(r):
                add = P.parse_ingredient(r)
                if add and add[0]["status"] == "ok":
                    add[0]["flags"] = list(add[0]["flags"]) + ["required_only"]
                    good.append(add[0])
                    calc_names.append(add[0]["name"])
                    st["required_only"] += 1
        steps, step_groups = parse_steps(op_sec)
        calc_text = "\n".join(calc_sec) + meta
        sv = re.search(r"(\d+)\s*人份", calc_text)
        per_person = [it["raw"] for it in items if "per_serving" in it["flags"]]
        imgs = sorted(p.name for p in fp.parent.iterdir() if p.suffix.lower() in IMG) if fp.parent != DISHES / category else []
        imgs += re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
        n_img += bool(imgs); n_cal += bool(mk); n_per += bool(per_person); n_serv += bool(sv)
        bad = [it for it in items if it["status"] in ("unknown_name", "suspect", "orphan_qty")]
        parts = list(rel.with_suffix("").parts)
        if len(parts) >= 2 and parts[-1] == parts[-2]:                       # 目录名和文件名相同（红烧肉/红烧肉.md）只留一个
            parts.pop()
        rid = "htc_" + "_".join(parts)
        recs.append({
            "id": rid, "name": name, "dish": name, "source": "howtocook", "category": category,
            "description": desc, "difficulty": diff or None, "kcal_stated": int(mk.group(1)) if mk else None,
            "time_min_stated": stated_minutes(desc), "time_min_steps": step_minutes(steps),
            "servings": int(sv.group(1)) if sv else None, "per_person_lines": per_person,
            "ingredients": good, "required_names": req_names, "tools": tools,
            "raw_ingredients": list(dict.fromkeys(raw_calc + [t for _, t in req_items])),   # 过敏原文检查：计算 + 必备原料 两处都扫
            "equipment": [{"name": it["name"], "qty": it["qty"], "unit": it["unit"]} for it in items if it["status"] == "equipment"] + [{"name": t, "qty": None, "unit": None} for t in tools],
            "unrecognized": [it["raw"] for it in bad],
            "mentioned_terms": sorted({w for it in bad for w in P.scan_terms(it["raw"])}),
            "steps": steps, "step_groups": step_groups, "extra": "\n".join(l for l in extra_sec if l.strip()),
            "images": imgs, "keywords": [category],
        })
        for it in items:
            review_rows.append((rid, it))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "htc_recipes.jsonl", "w", encoding="utf-8") as g:
        for r in recs:
            g.write(json.dumps(r, ensure_ascii=False) + "\n")
    non_ok = [(r, it) for r, it in review_rows if it["status"] not in ("ok", "header")]
    oks = [(r, it) for r, it in review_rows if it["status"] == "ok"]
    prev = load_prev_review(OUT / "htc_review.csv")                    # 旧标注：(recipe, raw, name, status) 全部没变才沿用
    key = lambda r, it: (r, it["raw"], it["name"], it["status"])
    kept = [(r, it) for r, it in oks if (r, it["raw"], it["name"], "ok") in prev]   # 上次抽到过的 ok 行继续留着，免得重标
    rest = [x for x in oks if x not in kept]
    pick = non_ok + kept + random.sample(rest, max(0, min(150, len(oks)) - len(kept)))
    carried = 0
    with open(OUT / "htc_review.csv", "w", encoding="utf-8-sig", newline="") as g:
        w = csv.writer(g)
        w.writerow(["recipe", "raw", "name", "qty", "unit", "qty_type", "note", "flags", "status", "整行解析结果", "名称对错(对/错)", "分类对错(对/错)", "备注"])
        for r, it in pick:
            ann = prev.get(key(r, it), ("", "", ""))
            carried += any(ann)
            w.writerow([r, it["raw"], it["name"], it["qty"], it["unit"], it["qty_type"], it["note"], " ".join(it["flags"]), it["status"], it.get("line_out", ""), *ann])
    if carried:
        print(f"沿用上次标注 {carried} 行（解析结果变了的行会重新出现，需要重看）")

    tot = sum(st.values())
    real = st["ok"] + st["unknown_name"] + st["suspect"]
    lines = [f"词表: {src}", f"菜谱数: {len(recs)} | 计算段条目: {tot}",
             f"状态: {dict(st.most_common())}",
             f"覆盖率 ok/(ok+unknown+suspect) = {st['ok']}/{real} = {st['ok'] / real * 100:.1f}%" if real else "无条目",
             f"必备原料自洽性（必备原料名能在计算段找到）: {req_hit}/{req_total} = {req_hit / req_total * 100:.1f}%" if req_total else "",
             f"带预估卡路里: {n_cal} | 带人份: {n_serv} | 含按人计量行: {n_per} | 有图片: {n_img}",
             f"time_min_stated 有值: {sum(1 for r in recs if r['time_min_stated'])} | time_min_steps 有值: {sum(1 for r in recs if r['time_min_steps'])}",
             f"含未解析行的菜: {sum(1 for r in recs if r['unrecognized'])}",
             "必备原料里找不到的 Top 15: " + str(miss_req.most_common(15)),
             "按分类菜谱数: " + str(dict(collections.Counter(r['category'] for r in recs).most_common()))]
    unk = collections.Counter(it["name"] for _, it in review_rows if it["status"] == "unknown_name")
    ex = collections.defaultdict(list)
    for _, it in review_rows:
        if it["status"] == "unknown_name" and len(ex[it["name"]]) < 2:
            ex[it["name"]].append(it["raw"][:30])
    lines.append("unknown_name Top 40（多半是词表缺词，确认是食材后写进 lexicon_extra.txt）:")
    lines += [f"  {k:3d} {w!r:14} 原文: {ex[w]}" for w, k in unk.most_common(40)]
    lines.append("orphan_qty（名称丢了的孤立数量行，不计入覆盖率）: " + str(sum(1 for _, it in review_rows if it["status"] == "orphan_qty")))
    rep = "\n".join(x for x in lines if x)
    (OUT / "htc_report.txt").write_text(rep, encoding="utf-8")
    print(rep)
    print("\n输出:", OUT / "htc_recipes.jsonl", "|", OUT / "htc_review.csv", f"({len(pick)} 行待抽查)")


if __name__ == "__main__":
    main()
