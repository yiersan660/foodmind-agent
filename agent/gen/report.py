"""第二阶段造数据 ⑤：汇总报告 + 样例。python -m agent.gen.report --name pilot
data/gen/<名字>/report.md：各类合格率（规则 / 评审 / 最终保留）、各类合格轮数 vs 配额、花费、长度、状态卡准确率、
                          Haiku 和 Sonnet 评审一致率、老师面对两种用户的合格率、最常见的问题。
data/gen/<名字>/samples.md：挑 10 段对话排好版给人看。
“保留”的规则见 select.py。"""
import argparse, collections, json, random
from .common import GEN, Ledger, read_jsonl
from .select import verdicts, statuses, rule_ok
from .plan import CLASSES, TARGETS

MARK = {"keep": "✅ 学", "mask": "◻️ 不学（留在记录里）", "dup": "◻️ 分叉重复的开头", "unjudged": "◻️ 没评审", "cut": "❌ 截断"}


def problems(g):
    """评审结果里的问题（新格式：错误清单；旧格式：problems）。"""
    sc = g["scores"]
    if "violations" in sc:
        return [f"[{v['type']}·{v['severity']}] {v['why']}" for v in sc["violations"]]
    return sc.get("problems") or []


def pct(a, b):
    return f"{a}/{b}（{100 * a / b:.0f}%）" if b else "0/0"


def build_report(name):
    d = GEN / name
    convs = read_jsonl(d / "convs.jsonl")
    graded = read_jsonl(d / "judge.jsonl")
    ver = verdicts(graded)
    hj = {(g["conv"], g["turn"]): g for g in graded if g["judge"] == "haiku"}
    sj = {(g["conv"], g["turn"]): g for g in graded if g["judge"] == "sonnet"}
    vtypes = collections.Counter(v["type"] for g in graded for v in g["scores"].get("violations") or [] if v["severity"] != "轻微")
    dropped = sum(g["scores"].get("dropped", 0) for g in graded)
    st = collections.defaultdict(lambda: collections.Counter())
    issues, card_bad, lengths = collections.Counter(), collections.Counter(), collections.defaultdict(list)
    by_user = collections.defaultdict(collections.Counter)
    kept_conv, kept_cls, stat_all = 0, collections.Counter(), collections.Counter()
    for c in convs:
        sts = statuses(c, ver)
        kept_conv += "keep" in sts
        stat_all.update(sts)
        for k, t in enumerate(c["turns"]):
            cls, sc = t["cls"], t["score"]
            s = st[cls]
            s["生成"] += 1
            s["规则过"] += rule_ok(t)
            s["状态卡错"] += bool(sc["card"])
            s["状态卡漏"] += bool(sc.get("card_miss"))
            key = (c["id"], k)
            if key in hj:
                s["Haiku评过"] += 1
                s["Haiku合格"] += hj[key]["pass"]
            s[sts[k]] += 1
            if sts[k] == "keep":
                kept_cls[cls] += 1
            for code, _ in sc["issues"]:
                issues[code] += 1
            for x in sc["card"]:
                card_bad[x.split("：")[0]] += 1
            lengths[cls].append(len(t["answer"] or ""))
            u = "Sonnet 用户" if "sonnet" in (t.get("user_model") or "") else "Haiku 用户"
            by_user[u]["轮"] += 1
            by_user[u]["规则过"] += rule_ok(t)
            by_user[u]["评审过"] += key in ver and ver[key]["pass"]
    from .run import PILOT_LIMITS
    led = Ledger(d / "ledger.json", override=PILOT_LIMITS if name == "pilot" else None)
    L = [f"# 造数据报告：{name}\n", f"对话 {len(convs)} 段（{len({c['tree'] for c in convs})} 棵树，分叉出来的 {sum(c['branch'] > 0 for c in convs)} 段），"
         f"轮次 {sum(len(c['turns']) for c in convs)}；**要学的轮次 {sum(kept_cls.values())}（来自 {kept_conv} 段对话）**\n",
         "每轮的去向：" + "，".join(f"{MARK[k]} {stat_all[k]}" for k in MARK) + "\n",
         "## 各类合格情况\n", "| 类 | 生成 | 规则过 | 状态卡说错 | Haiku 评审合格 | 学 | 不学 | 分叉重复 | 没评审 | 截断 | 学 vs 目标 | 平均长度 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for cls in CLASSES:
        s = st.get(cls, collections.Counter())
        ln = lengths.get(cls) or [0]
        L.append(f"| {cls} | {s['生成']} | {pct(s['规则过'], s['生成'])} | {s['状态卡错']} | {pct(s['Haiku合格'], s['Haiku评过'])} | "
                 f"{s['keep']} | {s['mask']} | {s['dup']} | {s['unjudged']} | {s['cut']} | {kept_cls[cls]}/{TARGETS.get(cls, 0)} | {sum(ln) / len(ln):.0f} 字 |")
    L += ["\n## 老师面对两种用户\n", "| 用户 | 轮次 | 规则过 | 评审过 |", "|---|---|---|---|"]
    for u, s in sorted(by_user.items()):
        L.append(f"| {u} | {s['轮']} | {pct(s['规则过'], s['轮'])} | {pct(s['评审过'], s['轮'])} |")
    both = [k for k in sj if k in hj]
    L += ["\n## Haiku 和 Sonnet 评审一致率（两个都评过的轮次）\n", "| 类 | 都评过 | 结论一致 | Haiku 过、Sonnet 不过 | Haiku 不过、Sonnet 过 |",
          "|---|---|---|---|---|"]
    cls_of = {(c["id"], k): t["cls"] for c in convs for k, t in enumerate(c["turns"])}
    agg = collections.defaultdict(collections.Counter)
    for k in both:
        a = agg[cls_of.get(k, "?")]
        a["n"] += 1
        a["same"] += hj[k]["pass"] == sj[k]["pass"]
        a["h_only"] += hj[k]["pass"] and not sj[k]["pass"]
        a["s_only"] += sj[k]["pass"] and not hj[k]["pass"]
    tot = collections.Counter()
    for cls in CLASSES + ["?"]:
        a = agg.get(cls)
        if a:
            tot.update(a)
            L.append(f"| {cls} | {a['n']} | {pct(a['same'], a['n'])} | {a['h_only']} | {a['s_only']} |")
    L.append(f"| 合计 | {tot['n']} | {pct(tot['same'], tot['n'])} | {tot['h_only']} | {tot['s_only']} |")
    L += ["\n## 最常见的问题（规则检查）\n"] + [f"- {code}：{n} 次" for code, n in issues.most_common(15)]
    L += ["\n## 状态卡说错的地方\n"] + ([f"- {k}：{n} 次" for k, n in card_bad.most_common()] or ["- 无"])
    L += ["\n## 评审找到的错误（严重 / 明显，按类型）\n"] + ([f"- {t}：{n} 条" for t, n in vtypes.most_common()] or ["- 无"])
    L.append(f"\n评审引用的原句在回答里找不到、作废的：{dropped} 条")
    n_conv = max(1, len(convs))
    L += ["\n## 花费\n", led.summary(), f"\n平均每段对话（生成部分）约 ${(led.spent['haiku_gen'] + led.spent['sonnet_user']) / n_conv:.4f}；"
          f"每段保留下来的对话约 ${sum(led.spent.values()) / max(1, kept_conv):.4f}"]
    (d / "report.md").write_text("\n".join(L), encoding="utf-8")
    write_samples(d, convs, ver, hj, sj)
    print("\n".join(L))
    print(f"\n报告：{d / 'report.md'}\n样例：{d / 'samples.md'}")
    return {"kept": dict(kept_cls), "status": dict(stat_all)}


def write_samples(d, convs, ver, hj, sj, n=10, seed=1):
    """挑 10 段：尽量覆盖各类、含 Sonnet 用户的、含被截断的。"""
    rng = random.Random(seed)
    pool = list(convs)
    rng.shuffle(pool)
    pick, seen = [], set()
    for c in sorted(pool, key=lambda c: -len(set(t["cls"] for t in c["turns"]) - seen)):
        if len(pick) >= n:
            break
        new = set(t["cls"] for t in c["turns"]) - seen
        if new or (c.get("sonnet_user") and not any(p.get("sonnet_user") for p in pick)):
            pick.append(c)
            seen |= new
    pick += [c for c in pool if c not in pick][:n - len(pick)]
    out = ["# 样例对话（10 段）\n", "每轮：用户说的话（模拟用户是谁、标签）→ 助手回答 → 工具 → 规则 / 评审结果。"
           "✅ 学；◻️ 不学（留在对话记录里）；❌ 从这里截断。\n"]
    for c in pick:
        s = c["setting"]
        out.append(f"\n---\n## {c['id']}{'（Sonnet 扮演用户）' if c.get('sonnet_user') else ''}\n")
        out.append(f"> 设定：有 {'、'.join(s['pantry'] + s['distract'])}；后补 {'、'.join(s['hold']) or '无'}；过敏/忌口 {'、'.join(s['allergens'] + s['diets']) or '无'}；"
                   f"缺 {s['lack_tool'] or '无'}；答案菜「{s['anchor_name']}」\n")
        sts = statuses(c, ver)
        for k, t in enumerate(c["turns"]):
            mark = MARK[sts[k]]
            tools = " → ".join(x["tool"] for x in t["traj"] if not x["tool"].startswith("_")) or "无"
            hs, ss = hj.get((c["id"], k)), sj.get((c["id"], k))
            sc = lambda g: (("合格" if g["pass"] else "不合格") + f"（清楚{g['scores'].get('clear')}、自然{g['scores'].get('natural')}）") if g else "未评"
            out.append(f"**{mark} 第 {k + 1} 轮 · {t['cls']}** · 用户（{t.get('user_model', '').split('-')[1] if '-' in t.get('user_model', '') else ''}）："
                       f"{t['utterance']}  \n标签：`{json.dumps(t['labels'], ensure_ascii=False)}`\n")
            out.append("助手：\n\n" + "\n".join("> " + ln for ln in (t["answer"] or "（空）").splitlines()) + "\n")
            out.append(f"工具：{tools}  \n规则：{'通过' if not t['score']['issues'] else '；'.join(x[1] for x in t['score']['issues'])}"
                       f"{'；状态卡说错：' + '；'.join(t['score']['card']) if t['score']['card'] else ''}  \n"
                       f"评审：Haiku {sc(hs)}；Sonnet {sc(ss)}" + (f"  \n评审意见：{'；'.join(problems(ss or hs))}" if (ss or hs) and problems(ss or hs) else "") + "\n")
    (d / "samples.md").write_text("\n".join(out), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="main")
    a = ap.parse_args(argv)
    build_report(a.name)


if __name__ == "__main__":
    main()
