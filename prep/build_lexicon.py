"""从全量语料里统计出“食材词表”，供 ing_parser 的阶段二使用（v4）。
用法：  python build_lexicon.py            （默认路径 D:\\project\\Cook Agent）
        python build_lexicon.py <项目根目录>
产出（data\\lexicon\\）：
    lexicon_auto.tsv    自动统计出的候选词（名称<TAB>频次），按频次降序，需要你扫一眼
    lexicon_extra.txt   你手动补充的食材名，一行一个（首次运行自动创建空模板）
    lexicon_block.txt   你确认不是食材的词，一行一个（首次运行自动创建空模板）
    lexicon_stop.txt    你确认的“碎片词”（大致、见下图…），判为 comment；不是食材也不是器具的写这里
    lexicon_equipment.txt  你确认的器具词（以它结尾即判为器具），一行一个（首次运行自动创建空模板）
    lexicon.tsv         最终词表 = 内置种子 + auto + extra - block - 器具词，解析器读这个
    stats_by_status.txt 各状态（ok/equipment/comment/header/ratio/unknown_name）出现最多的原文 Top 80：
                        用来回答“有没有漏掉的食材/器具/注释”——每一类都是按频次从高到低看
    stats_suffix.tsv    ok 名称的末 1~2 字、首 1~2 字频次：末尾字高频而不像食材的（盘 架 模 机…）多半是漏网的器具；
                        首字高频的（速冻 有机 鲜…）多半是可以拆出去的修饰词
统计时只用阶段一的结果（不依赖词表），所以不会“自己证明自己”。
"""
import json, re, sys, collections, random
from pathlib import Path
import ing_parser as P

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(r"D:\project\Cook Agent")
SRC = ROOT / "data" / "raw" / "XFC" / "recipe_corpus_full.json"
OUT = ROOT / "data" / "lexicon"
STEP = 3                 # 每 3 条取 1 条；想更准改成 1（约 10 分钟）
MIN_COUNT = 8            # 抽样后出现次数下限（STEP=3 时约等于全量 24 次）
MIN_COUNT_SINGLE = 120   # 单字食材（盐、葱、姜…）要求更高，防止杂质
BAD = re.compile(r"[的了吗呢吧啊,.!?~#/:()\[\]+等或各每约]|[\d]")          # 注意：不再拦“至”，否则牛至被误杀
UNIT_CHARS = set("克个勺根片只块条颗粒袋盒包碗杯瓶罐把束棵朵段张枚头滴撮节串")


GENERIC_TAIL = re.compile(r"(?:部分|份量|分量|少许|适量|随意|随便|大小|左右|可选|备用|装饰|点缀|制作|调味|就好|都行)$")
PREP_HEAD = re.compile(rf"^{P.PREPW}")                              # 只拦“切片/切丝/去皮…”，泡椒、剁椒、泡菜、切面是真食材
reject = collections.Counter()


def good_name(n, c):
    if not (1 <= len(n) <= 8) or BAD.search(n) or P.COMMENT_HINT.search(n):
        return False
    if n in P.STOP_NAMES:
        reject["stopwords"] += 1
        return False
    if GENERIC_TAIL.search(n) or PREP_HEAD.match(n):                     # 添加、份量、切片、切丝…：做法/用量碎片
        reject["generic_or_prep"] += 1
        return False
    if P.EQUIP_RE.search(n):                                             # 蒸锅、漏勺这类器具不进食材词表
        reject["equipment"] += 1
        return False
    if len(n) >= 2 and all(ch in "葱姜蒜" for ch in n):                  # 姜蒜、葱姜：并列食材，不是一个词（椒盐、葱油是整词，保留）
        reject["single_char_combo"] += 1
        return False
    if n in P.BASE_UNITS or re.search(r"放|看着|喜欢|随喜", n):            # 汤匙、看着放：单位和口语碎片
        reject["unit_or_colloquial"] += 1
        return False
    if re.fullmatch(r"[A-Za-z\s'\-]{1,3}", n) or not re.search(r"[一-鿿]", n) and len(n) < 4:   # or / for 之类的英文碎片
        reject["ascii_fragment"] += 1
        return False
    if n[0] in UNIT_CHARS and not any(n.startswith(e) for e in P.LEAD_UNIT_EXCEPT):
        return False
    if len(n) == 1 and c < MIN_COUNT_SINGLE:
        return False
    return True


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    P.set_lexicon(None)
    cnt, n = collections.Counter(), 0
    by_status = collections.defaultdict(collections.Counter)
    suf, pre = collections.Counter(), collections.Counter()
    stop_file = OUT / "lexicon_stop.txt"
    if stop_file.exists():
        P.add_stopwords([l.strip() for l in stop_file.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")])
    equip_file = OUT / "lexicon_equipment.txt"
    if equip_file.exists():
        P.add_equipment([l.strip() for l in equip_file.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")])
    with open(SRC, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % STEP:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            for raw in rec.get("recipeIngredient") or []:
                for it in P.parse_ingredient(raw):
                    by_status[it["status"]][it["name"] if it["status"] in ("ok", "equipment") else str(raw)[:30]] += 1
                    if it["status"] == "comment" and re.match(rf"^\s*(?:约|大约)?[\d一二两三四五六七八九十半]+(?:\.\d+)?\s*{P.UNIT}", re.sub(r"[(（\[【][^)）\]】]*[)）\]】]", "", str(raw))):    # 判为注释、原文里却有“数字+单位”：最可能是误杀
                        by_status["comment_has_qty"][str(raw)[:30]] += 1
                    if it["status"] == "ok":
                        nm = it["name"]
                        if len(nm) >= 3:
                            suf[nm[-2:]] += 1
                            pre[nm[:2]] += 1
                        if nm:
                            suf[nm[-1:]] += 1
                    if it["status"] == "ok" and not any(fl.startswith(("digit_in_name", "price")) for fl in it["flags"]):
                        cnt[it["name"]] += 1
            if n % 100000 == 0:
                print("已处理", n, "条记录…", flush=True)

    auto = [(w, c) for w, c in cnt.most_common() if c >= MIN_COUNT and good_name(w, c)]
    with open(OUT / "lexicon_auto.tsv", "w", encoding="utf-8") as g:
        for w, c in auto:
            g.write(f"{w}\t{c}\n")
    guide = {
        "comment_has_qty": "【最该先看】被判为注释、但原文一开头就是“数字+单位”的行（括号里的不算）。这里出现的几乎都是误杀：把原文发给我，我改规则。",
        "header": "【标题行】如 #主料 / 调味料：。看有没有“其实是食材”的被误判成标题；没有就忽略。真标题只影响分组，不影响食材。",
        "comment": "【注释行】整句话/无关内容。重点看：高频里有没有真食材被误杀（如“少许香菜”）。有就把原文发给我加测试。",
        "equipment": "【器具行】已被判为器具。看有没有食材被误杀（如“锡纸包”类不算，“烤鸭”算误杀）。",
        "ratio": "【比例行】如 1:1。基本不用看。",
        "suspect": "【存疑行】阶段一里带数字的长名称。这里面可能有真食材：确认后把食材名写进 lexicon_extra.txt。",
        "empty": "【空行】忽略。",
        "ok": "【已识别食材名 Top】只是健康检查（泡打粉、盐这类高频词正常出现）。看有没有明显不是食材的词（盘、模具、一句话），有就写进 lexicon_block.txt / lexicon_equipment.txt。",
    }
    order = ["comment_has_qty", "header", "comment", "equipment", "suspect", "ratio", "ok", "empty"]
    with open(OUT / "stats_by_status.txt", "w", encoding="utf-8") as g:
        for st in order + [k for k in by_status if k not in order]:
            c = by_status.get(st)
            if not c:
                continue
            g.write(f"=== {st}（共 {sum(c.values())} 条，不同 {len(c)} 种）===\n# {guide.get(st, '')}\n")
            for w, k in c.most_common(80):
                g.write(f"{k}\t{w}\n")
            g.write("\n")
    with open(OUT / "stats_suffix.tsv", "w", encoding="utf-8") as g:
        g.write("# 末尾（后 1~2 字）\n")
        for w, k in suf.most_common(150):
            g.write(f"{w}\t{k}\n")
        g.write("# 开头（前 2 字）\n")
        for w, k in pre.most_common(100):
            g.write(f"{w}\t{k}\n")
    for name, tip in (("lexicon_stop.txt", "# 既不是食材也不是器具的碎片词（如：大致、见下图），一行一个，会被判为 comment\n"), ("lexicon_equipment.txt", "# 确认是器具的词（以它结尾即判为器具），一行一个，如：烤盘\n"), ("lexicon_extra.txt", "# 手动补充的食材名，一行一个\n"), ("lexicon_block.txt", "# 确认不是食材的词，一行一个\n")):
        if not (OUT / name).exists():
            (OUT / name).write_text(tip, encoding="utf-8")

    def read_list(p):
        return [l.strip() for l in (OUT / p).read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]

    with open(OUT / "lexicon_auto.tsv", "w", encoding="utf-8") as g:
        for w, c in auto:
            g.write(f"{w}\t{c}\n")
    final = {w: 10 ** 9 for w in P.SEED_FOODS}
    final.update({w: c for w, c in auto})
    final.update({w: 10 ** 9 for w in read_list("lexicon_extra.txt")})
    for w in read_list("lexicon_block.txt"):
        final.pop(w, None)
    eq = tuple(read_list("lexicon_equipment.txt"))
    if eq:
        final = {w: c for w, c in final.items() if not w.endswith(eq)}
    with open(OUT / "lexicon.tsv", "w", encoding="utf-8") as g:
        for w, c in sorted(final.items(), key=lambda x: -x[1]):
            g.write(f"{w}\t{c}\n")

    print(f"\n抽样记录: {n} | 不同名称: {len(cnt)} | 进入词表的候选: {len(auto)} | 最终词表: {len(final)}")
    print("词表候选被过滤掉:", dict(reject))
    print("各状态条数:", {k: sum(v.values()) for k, v in by_status.items()})
    print("频次 Top 80:", [w for w, _ in auto[:80]])
    print("请打开 stats_by_status.txt / stats_suffix.tsv 看漏网的器具、注释和修饰词。")
    random.seed(3)
    tail = [w for w, c in auto if c < MIN_COUNT * 2]
    print("\n低频边缘词随机 80 个（最容易混进杂质，请扫一眼，不是食材的写进 lexicon_block.txt）:")
    print(random.sample(tail, min(80, len(tail))))
    print("\n词表写入:", OUT / "lexicon.tsv")


if __name__ == "__main__":
    main()
