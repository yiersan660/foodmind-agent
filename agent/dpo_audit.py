"""DPO 配对抽查（在你电脑上跑，要 ANTHROPIC_API_KEY；约 $0.15，上限 $0.30）：
让 Haiku 看抽出来的 200 对（data/train/dpo2_audit.jsonl，服务器上 agent.dpo_pairs 导出、scp 下载），
两条回答随机排成 A / B（不告诉它哪条是规则判的“好”），问哪条更好地回应了用户这一轮。
量的是“规则判对错”有多准：Haiku 也选“好”的那条 = 一致；选了“差”的 = 配反了（这种配对会教错）。
  python -m agent.dpo_audit
产出：data/train/dpo2_audit_result.jsonl、dpo2_audit_report.md（一致率、按类 / 按来源、配反的例子）。"""
import argparse, json, random, threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TRAIN = Path("data/train")
VERDICT = {"name": "verdict", "description": "提交比较结果。", "input_schema": {"type": "object", "properties": {
    "better": {"type": "string", "enum": ["A", "B", "差不多"], "description": "哪条回答更好地回应了用户这一轮"},
    "a_wrong": {"type": "boolean", "description": "A 有没有明显的错（没回应用户要的、用错食材、不安全、编造等）"},
    "b_wrong": {"type": "boolean", "description": "B 有没有明显的错"},
    "reason": {"type": "string", "description": "一句话理由"}}, "required": ["better", "a_wrong", "b_wrong", "reason"]}}
SYSTEM = ("你在评估一个做饭助手的两条回答。助手可以调用工具（搜菜谱、读菜谱原文等），[调用工具 …] 和 [工具结果] 是它这一轮做的事。"
          "看用户这一轮说的话（以及上一条助手回答的节选），判断哪条回答更好地回应了用户：有没有做用户要的事、用的食材和菜对不对、"
          "有没有照顾过敏忌口、有没有编造。不要因为长短、语气、格式加分减分。两条都好或都差、分不出来就选“差不多”。")
CAP = 0.30


def prompt(x, flip):
    a, b = (x["rejected"], x["chosen"]) if flip else (x["chosen"], x["rejected"])
    return (f"【上一条助手回答（节选）】{x['prev_answer'] or '（这是第一句）'}\n\n【用户这一轮说】{x['utterance']}\n\n"
            f"【回答 A】\n{a}\n\n【回答 B】\n{b}")


def main(argv=None):
    from .gen.common import anthropic_client, cost, HAIKU
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="dpo2")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    items = [json.loads(l) for l in open(TRAIN / f"{a.name}_audit.jsonl", encoding="utf-8")]
    client, lock, spent, out = anthropic_client(), threading.Lock(), [0.0], []

    def job(x):
        with lock:
            if spent[0] >= CAP:
                return
        flip = random.Random(x["qid"]).random() < 0.5
        try:
            r = client.messages.create(model=HAIKU, max_tokens=400, system=SYSTEM, tools=[VERDICT],
                                       tool_choice={"type": "tool", "name": "verdict"}, messages=[{"role": "user", "content": prompt(x, flip)}])
        except Exception as e:                                   # 网络 / 限流：这一对记成没判，不让整批停下
            r = None
            print(f"  {x['qid']} 调用失败：{type(e).__name__}: {str(e)[:120]}")
        with lock:
            spent[0] += cost(HAIKU, r.usage) if r is not None else 0.0
        v = (next((b.input for b in r.content if getattr(b, "type", "") == "tool_use"), None) if r is not None else None) or {}
        # Haiku 偶尔会漏填某一项（即使要求必填）：漏了“哪条更好”的这一对不算（记成 invalid），漏了别的按“没写”处理
        pick = {"A": "rejected" if flip else "chosen", "B": "chosen" if flip else "rejected", "差不多": "tie"}.get(v.get("better"), "invalid")
        aw, bw = bool(v.get("a_wrong", False)), bool(v.get("b_wrong", False))
        cw, rw = (bw, aw) if flip else (aw, bw)
        v.setdefault("reason", "")
        with lock:
            out.append({**{k: x[k] for k in ("qid", "cls", "src", "rejected_issues")}, "pick": pick, "chosen_wrong": cw,
                        "rejected_wrong": rw, "reason": v["reason"]})

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(job, items))
    with open(TRAIN / f"{a.name}_audit_result.jsonl", "w", encoding="utf-8") as f:
        for r in out:                                           # 先全部存下（含没填的），再算
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    bad = [r for r in out if r["pick"] == "invalid"]
    out_all, out = out, [r for r in out if r["pick"] != "invalid"]
    n = len(out)
    c = Counter(r["pick"] for r in out)
    L = [f"# DPO 配对抽查（Haiku 看了 {len(out_all)} 对，有效 {n} 对（没填“哪条更好”的 {len(bad)} 对不算），花费 ${spent[0]:.3f}）", "",
         f"- Haiku 也认为“好”的那条更好（一致）：{c['chosen']}（{c['chosen'] / max(1, n):.0%}）",
         f"- 差不多：{c['tie']}（{c['tie'] / max(1, n):.0%}）",
         f"- 认为“差”的那条更好（配反了）：{c['rejected']}（{c['rejected'] / max(1, n):.0%}）",
         f"- “差”的那条 Haiku 也认为有明显错：{sum(r['rejected_wrong'] for r in out) / max(1, n):.0%}；"
         f"“好”的那条 Haiku 认为有明显错：{sum(r['chosen_wrong'] for r in out) / max(1, n):.0%}", "",
         "| 分组 | 对数 | 一致 | 差不多 | 配反 |", "|---|---|---|---|---|"]
    groups = defaultdict(list)
    for r in out:
        groups["来源：" + ("模型自己" if r["src"] == "model" else "老师")].append(r)
        groups[r["cls"]].append(r)
    for g, rs in sorted(groups.items()):
        cc = Counter(r["pick"] for r in rs)
        L.append(f"| {g} | {len(rs)} | {cc['chosen'] / len(rs):.0%} | {cc['tie'] / len(rs):.0%} | {cc['rejected'] / len(rs):.0%} |")
    L += ["", "## 配反的例子（Haiku 的理由 + 规则判“差”的原因）", ""]
    L += [f"- {r['qid']}（{r['cls']}）：{r['reason']}；规则：{', '.join(r['rejected_issues']) or '无'}" for r in out if r["pick"] == "rejected"][:30]
    (TRAIN / f"{a.name}_audit_report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
