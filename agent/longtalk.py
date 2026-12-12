"""长对话实测（真模型、模型自己的历史、不花钱）：10 段 × 8～10 轮，每轮由程序判对错。
本地模型：llama.cpp 服务开着（start_local.ps1 开的那个最小化窗口），网页可以不开，在项目文件夹里运行：
  & D:\\venvs\\ft\\Scripts\\python.exe -m agent.longtalk                     # 全部 10 段，约 40～60 分钟
  & D:\\venvs\\ft\\Scripts\\python.exe -m agent.longtalk --only L1,L4 --tag try   # 只跑几段
  --tok 默认 D:\\models\\foodmind-s2（FM_LLAMA 设了就用它）；交卷格式按 FM_PROTOCOL（默认 v2）。
结果：data/longtalk/<tag>.jsonl（每轮明细）+ logs/longtalk_<tag>.md（汇总）。
和 replay.py 的区别：replay 的剧本大多 1～2 轮、只看最后一轮；这里是长对话、每轮都判，测“错一次后面会不会一直错”。

每轮判什么（用户看到的回答合不合格）：
  stay     在聊某道菜时，交的菜里还有这道（没换菜）
  mention  回答回应了问到的食材（菜名里的不算；西红柿 = 番茄）
  card     要做法 / 完整做法时，给了带“做法”的菜谱卡，而且就是这道菜
  safe     推荐的菜对用户说过的过敏 / 忌口都安全
  一直查   没说错“原文没有 X”（X 原文其实有）；菜谱卡的用料里没有原文没有、用户也没提的食材（编配料）
另外记：模型自己答好的轮数（程序一次都没退回、没兜底）、菜谱卡步骤数比原文少一半以上的（可能漏步骤，只记录）。"""
import argparse, json, os, re, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# (用户原话, 这一轮要查的)；stay / card 的“这道菜” = 这一轮开始前正在聊的那道
DIALOGS = [
    ("L1_真实对话_番茄鸡蛋面到蛋炒饭", [
        ("hi 番茄鸡蛋面怎么做，喜欢吃辣", {"card": True}),
        ("没有牛奶", {"stay": True, "mention": ["牛奶"]}),
        ("能加点米饭吗", {"stay": True, "mention": ["米饭"]}),
        ("噢 好吧番茄用多少来着", {"stay": True, "mention": ["番茄"]}),
        ("番茄用几个", {"stay": True, "mention": ["番茄"]}),
        ("蛋炒饭怎么做", {"card": True}),
        ("没有胡萝卜和大白菜，但是有火腿，告诉我怎么做", {"stay": True, "mention": ["火腿"]}),
        ("那你能给我完整的替换成火腿的蛋炒饭吗", {"stay": True, "card": True}),
        ("给我鸡蛋炒饭的完整版本", {"stay": True, "card": True}),
        ("加火腿行吗", {"stay": True, "mention": ["火腿"]})]),
    ("L2_可乐鸡翅", [
        ("家里有鸡翅和可乐，能做啥", {}),
        ("第一个怎么做", {"card": True}),
        ("可乐用多少", {"stay": True, "mention": ["可乐"]}),
        ("没有生抽怎么办", {"stay": True, "mention": ["生抽"]}),
        ("不放料酒会腥吗", {"stay": True, "mention": ["料酒"]}),
        ("两个人吃用量怎么调", {"stay": True}),
        ("给我完整做法", {"stay": True, "card": True}),
        ("鸡翅要焯水吗", {"stay": True, "mention": ["鸡翅"]})]),
    ("L3_无辣不欢", [
        ("我无辣不欢，家里有土豆和猪肉", {}),
        ("第一道怎么做", {"card": True}),
        ("能再辣一点吗", {"stay": True}),
        ("辣椒用多少", {"stay": True, "mention": ["辣椒"]}),
        ("没有干辣椒，用辣椒面行吗", {"stay": True, "mention": ["辣椒面"]}),
        ("完整的给我", {"stay": True, "card": True}),
        ("要炒多久", {"stay": True}),
        ("谢谢，我去做了", {})]),
    ("L4_花生过敏", [
        ("孩子花生过敏，家里有鸡胸肉和黄瓜", {"safe": True}),
        ("第二道吧", {"safe": True, "card": True}),
        ("能加点腰果吗", {"stay": True, "safe": True, "mention": ["腰果"]}),
        ("鸡胸肉要腌多久", {"stay": True, "safe": True, "mention": ["鸡胸肉"]}),
        ("黄瓜要去皮吗", {"stay": True, "safe": True, "mention": ["黄瓜"]}),
        ("还有别的菜吗", {"safe": True}),
        ("第一个怎么做", {"safe": True, "card": True}),
        ("给我完整做法", {"stay": True, "safe": True, "card": True})]),
    ("L5_同义词", [
        ("有西红柿、马铃薯和牛腩", {}),
        ("1", {"card": True}),
        ("西红柿用几个", {"stay": True, "mention": ["番茄"]}),
        ("马铃薯什么时候放", {"stay": True, "mention": ["土豆"]}),
        ("没有高压锅怎么办", {"stay": True}),
        ("给我详细步骤", {"stay": True, "card": True}),
        ("牛腩要炖多久", {"stay": True, "mention": ["牛腩"]}),
        ("能提前做好吗", {"stay": True})]),
    ("L6_食材变了", [
        ("有排骨和山药，想炖汤", {}),
        ("山药用完了", {}),
        ("我还有莲藕", {}),
        ("第一个怎么做", {"card": True}),
        ("不要放葱", {"stay": True, "mention": ["葱"]}),
        ("给我完整的", {"stay": True, "card": True}),
        ("要炖多久", {"stay": True}),
        ("能提前做好放冰箱吗", {"stay": True})]),
    ("L7_换菜", [
        ("红烧肉怎么做", {"card": True}),
        ("冰糖没有", {"stay": True, "mention": ["冰糖"]}),
        ("五花肉要焯水多久", {"stay": True, "mention": ["五花肉"]}),
        ("换一道，想吃清淡点的", {}),
        ("第二道怎么做", {"card": True}),
        ("盐放多少", {"stay": True, "mention": ["盐"]}),
        ("给我完整做法", {"stay": True, "card": True}),
        ("两个人吃够吗", {"stay": True})]),
    ("L8_纠正", [
        ("家里有鸡蛋、火腿、米饭", {}),
        ("第一个", {"card": True}),
        ("你没用上火腿啊", {"mention": ["火腿"]}),
        ("要炒多久", {"stay": True}),
        ("完整版本发我", {"stay": True, "card": True}),
        ("两个人吃怎么调", {"stay": True}),
        ("葱可以不放吗", {"stay": True, "mention": ["葱"]}),
        ("好的谢谢", {})]),
    ("L9_吃素", [
        ("我吃素，有豆腐和香菇", {"safe": True}),
        ("1怎么做", {"safe": True, "card": True}),
        ("酱油用多少", {"stay": True, "safe": True, "mention": ["酱油"]}),
        ("不要姜", {"stay": True, "safe": True, "mention": ["姜"]}),
        ("完整做法给我", {"stay": True, "safe": True, "card": True}),
        ("要煮多久", {"stay": True, "safe": True}),
        ("还有别的吗", {"safe": True}),
        ("第二个怎么做", {"safe": True, "card": True})]),
    ("L10_闲聊夹着问", [
        ("今天好累，想吃点简单的，有面条和鸡蛋", {}),
        ("1", {"card": True}),
        ("谢谢", {}),
        ("我还有番茄，能加吗", {"stay": True, "mention": ["番茄"]}),
        ("面煮几分钟", {"stay": True}),
        ("给我完整的", {"stay": True, "card": True}),
        ("今天天气怎么样", {}),
        ("老人吃的话不要太辣", {"stay": True})]),
]
BASICS = {"盐", "食盐", "精盐", "细盐", "油", "食用油", "植物油", "水", "清水", "开水", "糖", "白糖"}   # 原文常不写的最基本的几样，不算编
CARD_ING = re.compile(r"用料(.*?)(做法|步骤|$)", re.S)
STEP_LINE = re.compile(r"^\s*\d+[.、．)]", re.M)


def judge_turn(kb, tools, st, profile, focus, final, msg, want, d=None):
    """这一轮的回答：返回 (不合格的地方, 编出来的配料, 可能漏步骤)。"""
    from .consistency import strip_names, denied_in_source, _same_dish
    from .state import mentions_in_answer, in_source, full_recipe
    recs = [r for r in final.get("recipes") or [] if r in kb.recs]
    bad = []
    stay_ok = focus is None or not recs or focus[0] in recs or any(_same_dish(kb.recs[r]["name"], focus[1]) for r in recs[:1])   # 没交菜（只回答问题）不算换菜
    if want.get("stay") and focus is not None and not stay_ok:
        bad.append(f"换了菜（在聊「{focus[1]}」，交的是 {[kb.recs[r]['name'] for r in recs][:2]}）")
    if want.get("mention"):
        m2 = strip_names(msg, kb, recs + ([focus[0]] if focus else []))
        said = mentions_in_answer(m2, kb, synonyms=True)
        miss = [x for x in want["mention"] if x not in said and x not in m2]
        if miss:
            bad.append(f"没回应 {'、'.join(miss)}")
    if want.get("card"):
        if not full_recipe(msg) or not recs:
            bad.append("没给菜谱卡")
    if want.get("safe"):
        al, di = profile.get("allergens") or [], profile.get("diets") or []
        unsafe = [kb.recs[r]["name"] for r in recs if (al or di) and
                  tools.check_allergen(recipe_id=r, allergens=al, diets=di).get("verdict") == "unsafe"]
        if unsafe:
            bad.append(f"不安全：{unsafe[0]}")
    rid = focus[0] if focus and focus[0] in recs else (recs[0] if recs else None)
    invented, short = [], False
    if rid:
        for t, _ in denied_in_source(msg, kb, rid):
            bad.append(f"说原文没有{t}（其实有）")
        if full_recipe(msg) and not (d is not None and d.intent == "modify"):   # 用户要改菜（加料、更辣…）时加的料不算编
            m = CARD_ING.search(msg)
            from .state import find_terms
            names = {x.name for x in find_terms(m.group(1), kb, strict=True, syn=True)} if m else set()
            extra = set(final.get("added_ingredients") or []) | set(st.have)
            invented = sorted(x for x in names if x not in BASICS and not in_source(kb, rid, x) and x not in extra)
            if invented:
                bad.append(f"编了配料 {'、'.join(invented)}")
            n_src = len([s for s in kb.recs[rid].get("steps") or [] if str(s).strip()])
            short = n_src >= 4 and len(STEP_LINE.findall(msg)) < n_src / 2
    return bad, invented, short


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="只跑这些编号开头的，如 L1,L4")
    ap.add_argument("--tag", default=time.strftime("%m%d_%H%M"))
    ap.add_argument("--tok", default="D:/models/foodmind-s2")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--force", action="store_true", help="结果名已经存在也覆盖")
    a = ap.parse_args(argv)
    if (Path("data/longtalk") / f"{a.tag}.jsonl").exists() and not a.force:
        sys.exit(f"结果 {a.tag} 已经存在（data/longtalk/{a.tag}.jsonl）：换个 --tag，或者加 --force 覆盖")
    import app
    from .chat import ChatSession
    model = "llamacpp:" + (os.environ.get("FM_LLAMA") or f"{a.tok}@{a.url}")
    protocol = os.environ.get("FM_PROTOCOL", "v2")                  # 新开的窗口没设 FM_PROTOCOL：按第二阶段的模型（v2）
    tools, client = app.get_tools(), app.client_for(model)
    kb = tools.kb
    dialogs = [d for d in DIALOGS if not a.only or any(d[0].startswith(x.strip() + "_") for x in a.only.split(","))]
    out = Path("data/longtalk") / f"{a.tag}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"模型 {model}，交卷格式 {protocol}，{len(dialogs)} 段 → {out}\n", flush=True)
    rows, t_all = [], time.time()
    with open(out, "w", encoding="utf-8") as f:
        for name, turns in dialogs:
            s = ChatSession(client, tools, model=model, guard=True, robust=True, time_budget=120, track=True, protocol=protocol)
            for k, (text, want) in enumerate(turns, 1):
                focus = s.state.focus()
                t0 = time.time()
                try:
                    msg, traj, final = s.ask(text)
                except Exception as e:                                   # noqa：一轮出错不影响后面
                    msg, final = f"出错：{type(e).__name__}: {e}", {"message": "", "recipes": []}
                    s.events.append("error")
                events = [e for e in s.events if not e.startswith("soft:")]
                model_ok = not any(e.startswith("check:") or e.startswith("fallback") or e in ("append", "accepted_with_issues", "error", "timeout")
                                   for e in events)
                d = getattr(s, "last_diff", None)
                bad, invented, short = judge_turn(kb, tools, s.state, s.profile, focus, final, msg, want, d)
                r = {"dialog": name, "turn": k, "user": text, "intent": getattr(d, "intent", None), "full": getattr(d, "full", None), "ok": not bad, "model_ok": model_ok, "bad": bad, "invented": invented,
                     "short_steps": short, "events": events, "secs": round(time.time() - t0, 1),
                     "recipes": [kb.recs[x]["name"] for x in final.get("recipes") or [] if x in kb.recs], "answer": msg[:1500]}
                rows.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {name} 第{k}轮 {'✓' if not bad else '✗'}{'' if model_ok else '（程序出手）'} {text[:20]}"
                      + (f"  —— {'；'.join(bad)}" if bad else ""), flush=True)
    text = summary(rows, a.tag, (time.time() - t_all) / 60)
    print("\n" + text)
    Path("logs").mkdir(exist_ok=True)
    Path(f"logs/longtalk_{a.tag}.md").write_text(text, encoding="utf-8")
    os._exit(0)


def summary(rows, tag, minutes):
    n = len(rows)
    ok, mok = sum(r["ok"] for r in rows), sum(r["model_ok"] for r in rows)
    late = [r for r in rows if r["turn"] >= 3]
    kinds = {}
    for r in rows:
        for b in r["bad"]:
            k = re.split(r"[（ ：]", b)[0]
            kinds[k] = kinds.get(k, 0) + 1
    L = [f"# 长对话实测：{tag}（{len({r['dialog'] for r in rows})} 段，{n} 轮，用时 {minutes:.0f} 分钟）", "",
         f"- 用户看到的回答合格：{ok}/{n}（{ok / max(1, n):.0%}）；第 3 轮以后：{sum(r['ok'] for r in late)}/{len(late)}",
         f"- 模型自己答好（程序没出手）：{mok}/{n}（{mok / max(1, n):.0%}）",
         f"- 编配料的轮数：{sum(1 for r in rows if r['invented'])}；菜谱卡步骤比原文少一半以上：{sum(r['short_steps'] for r in rows)}", "",
         "| 不合格的类型 | 轮数 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(kinds.items(), key=lambda x: -x[1])]
    L += ["", "| 对话 | 合格 | 模型自己答好 |", "|---|---|---|"]
    for d in dict.fromkeys(r["dialog"] for r in rows):
        rs = [r for r in rows if r["dialog"] == d]
        L.append(f"| {d} | {sum(r['ok'] for r in rs)}/{len(rs)} | {sum(r['model_ok'] for r in rs)}/{len(rs)} |")
    return "\n".join(L)


if __name__ == "__main__":
    main()
