"""FoodMind 聊天前端（Gradio）。
用法（项目根目录，PowerShell）：
    $env:ANTHROPIC_API_KEY="你的key"
    python app.py
然后浏览器打开 http://127.0.0.1:7860
需要：pip install gradio anthropic（向量检索另需 sentence-transformers，没装会自动只用 BM25）"""
import os, json, time
from pathlib import Path
from types import SimpleNamespace

KB_PATH = Path("data/processed/kb_merged.jsonl")
MODELS = {"Claude Haiku 5.5（快、便宜）": "claude-haiku-5-5", "Claude Sonnet 5.5（更强）": "claude-sonnet-5-5"}
# 自己训练的本地模型：设环境变量 FM_LOCAL=底座目录@LoRA目录（可以用 ; 分隔多个），下拉框里就会多出来
for _i, _spec in enumerate(filter(None, os.environ.get("FM_LOCAL", "").split(";"))):
    _name = _spec.split("@")[-1].rstrip("/\\").split("/")[-1].split("\\")[-1]
    MODELS[f"本地：{_name}（自己训练，免费）"] = "local:" + _spec.strip()
# llama.cpp 版（Intel 集显 / CPU，不用 NVIDIA）：FM_LLAMA=分词器目录@服务地址，start_local.ps1 会自动设置
if os.environ.get("FM_LLAMA"):
    MODELS["本地自研小模型（Intel 显卡，免费）"] = "llamacpp:" + os.environ["FM_LLAMA"].strip()
# 下拉框顺序 = 默认选第一个：本地模型（llama.cpp 版最前）→ Haiku → Sonnet
_rank = lambda v: 0 if v.startswith("llamacpp:") else 1 if v.startswith("local:") else 2
MODELS = dict(sorted(MODELS.items(), key=lambda kv: _rank(kv[1])))      # sorted 是稳定排序：Haiku 仍在 Sonnet 前


def is_local(model):
    return model.startswith(("local:", "llamacpp:"))
_CLIENTS = {}
import threading as _th
_LOAD_LOCKS = {}                                              # 后台预载入和用户第一次提问可能同时要模型：每个模型一把锁，只载入一次


def client_for(model):
    """Claude 用 API；local:… 在本机显卡上加载一次、之后复用（第一次约 10~30 秒）。"""
    with _LOAD_LOCKS.setdefault(model, _th.Lock()):
        return _client_for(model)


def _client_for(model):
    if model not in _CLIENTS:
        if model.startswith("llamacpp:"):
            from agent.local_llm import LlamaCppClient
            _CLIENTS[model] = LlamaCppClient(model, robust=True)              # 长度规则和评测一样（见 LlamaCppClient）
        elif model.startswith("local:"):
            from agent.local_llm import LocalClient
            _CLIENTS[model] = LocalClient(model, max_context=8000, robust=True)   # 8GB 笔记本显卡：上下文上限 8000；开保护
        else:
            import anthropic
            _CLIENTS[model] = anthropic.Anthropic(max_retries=5)
    return _CLIENTS[model]
PRICE = {"claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125), "claude-sonnet-5-5": (2, 10, 0.10, 2.50)}   # 美元/百万 token
EXAMPLES = ["我对花生过敏，红烧排骨怎么做？", "冰箱里有鸡蛋和番茄，晚上吃啥？不吃辣", "意式烩饭怎么做",
            "来个下饭的土豆菜", "可乐机翅咋做啊", "第二道改成 4 人份"]

_TOOLS = None


_TOOLS_LOCK = _th.Lock()


def get_tools():
    """知识库和检索引擎只在第一次提问时加载（约 10~20 秒），之后所有对话共用。
    加锁：后台预热和用户第一次提问可能同时要它，只加载一次。"""
    with _TOOLS_LOCK:
        return _get_tools()


def _get_tools():
    global _TOOLS
    if _TOOLS is None:
        from agent import kb as K, tools as TL
        t0 = time.time()
        kb = K.load(KB_PATH)
        cur = Path("data/processed/curated_recipes.jsonl")         # 精选整合版（审核表里填“否”的不用）
        if cur.exists():
            from agent.curate_merge import rejected
            bad = rejected()
            extra = [json.loads(l) for l in open(cur, encoding="utf-8") if l.strip()]
            extra = [r for r in extra if r["name"] not in bad]
            kb = K.KB(list(kb.recs.values()) + extra)
            print(f"[启动] 精选整合版 {len(extra)} 道（审核不通过 {len(bad)} 道已排除）")
        _TOOLS = TL.ToolsV3(kb)
        _TOOLS.no_limit_safe = True                      # 没有过敏忌口时不报“未解析原料”，免得老师 / 模型因此拒绝给做法
        _TOOLS.rank_quality = True                       # 按食材找：精选版、写得完整的菜谱排前面，质量差的（用量写“随意”、夹着闲聊）靠后
        _ = _TOOLS.engine
        print(f"[启动] 知识库 {len(_TOOLS.kb)} 道菜，检索引擎就绪（{time.time() - t0:.0f} 秒）")
    return _TOOLS


def top_names(items, verdict=True):
    """排在前面的 3 个菜名；同名的多个版本合成一个，写成「红烧排骨（3 个版本）」。"""
    out = {}
    for x in items[:3]:
        k = x["name"][:14] + (VERDICT.get(x.get("verdict"), "") if verdict else "")
        out[k] = out.get(k, 0) + 1
    return "、".join(k + (f"（{n} 个版本）" if n > 1 else "") for k, n in out.items())


def fmt_step(i, s):
    """把一次工具调用压成一行人能看懂的话。"""
    name, a, o = s["tool"], s.get("args") or {}, s.get("out") or {}
    if name == "search_by_name":
        hits = top_names(o.get("results", []))
        return f"{i}. 🔍 按菜名找「{a.get('query')}」→ 理解成「{o.get('understood_query')}」，{o.get('level')}" + (f"；排在前面的：{hits}" if hits else "")
    if name == "search_recipes":
        hits = top_names(o.get("recipes", []))
        cond = "，".join(filter(None, ["用 " + "、".join(a.get("include") or []) if a.get("include") else "",
                                       "避开 " + "、".join((a.get("allergens") or []) + (a.get("diets") or [])) if (a.get("allergens") or a.get("diets")) else ""]))
        return f"{i}. 🔍 按食材找（{cond or '不限'}）→ 找到 {o.get('total', '?')} 道；排在前面的：{hits or '没有'}"
    if name == "check_allergen":
        if "results" in o:
            vs = [v.get("verdict") for v in o["results"].values()]
            return f"{i}. 🛡️ 查了 {len(vs)} 道菜的过敏原：" + "，".join(f"{VERDICT_WORD[k]} {vs.count(k)} 道" for k in VERDICT_WORD if vs.count(k))
        hit = "、".join(o.get("matched_terms") or [])
        return f"{i}. 🛡️ 查过敏原：{VERDICT_WORD.get(o.get('verdict'), o.get('verdict'))}" + (f"（{hit}）" if hit else "")
    if name == "get_recipe":
        return f"{i}. 📖 翻开菜谱「{o.get('name', a.get('recipe_id'))}」（{len(o.get('steps') or [])} 步）"
    if name == "update_profile":
        said = "；".join(f"{lab} {'、'.join(a[k])}" for k, lab in (("allergens", "过敏"), ("diets", "忌口"), ("dislikes", "不爱吃")) if a.get(k))
        return f"{i}. 📝 记下了：{said or '你的偏好'}"
    if name == "scale_recipe":
        return f"{i}. ⚖️ 用量按 {a.get('factor')} 倍换算"
    if name == "substitute":
        opts = "、".join(f"{x.get('name')}（{x.get('why')}）" if x.get("why") else str(x.get("name")) for x in (o.get("options") or []))
        return f"{i}. 🔄 找{a.get('ingredient')}的替代：{opts or '没有现成的替代'}"
    if name == "_nudge_text":
        return f"{i}. 🔁 提醒它把回答整理好再交"
    if name == "_ref":
        return f"{i}. 🔗 {a.get('note')}"
    if name == "_state":
        return f"{i}. 📋 目前记下：{a.get('card')}"
    if name == "_program_search":
        hits = top_names(o.get("recipes") or [], verdict=False)
        drop = f"（全部一起没有，先不算 {'、'.join(a.get('dropped'))}）" if a.get("dropped") else ""
        return f"{i}. 🔍 按你的食材 {'、'.join(a.get('include') or [])} 又找了一次{drop} → 找到 {o.get('total', '?')} 道；排在前面的：{hits or '没有'}"
    if name == "_intent":
        return f"{i}. 🔗 {a.get('note')}"
    if name == "_cleaned":
        return f"{i}. 🧹 删掉了 {a.get('n')} 处重复的提示"
    if name == "_fixed_taste":
        return f"{i}. 🧹 菜谱里没有辣的东西，去掉了“{'、'.join(a.get('removed') or [])}”的说法"
    if name == "_smalltalk":
        return f"{i}. 💬 打招呼 / 道谢，直接回了一句"
    if name == "_program_read":
        return f"{i}. 📖 补看了菜谱「{o.get('name', a.get('recipe_id'))}」"
    if name == "_card_from_source":
        return f"{i}. 📖 用料和做法照原菜谱整理"
    if name == "_guard_consistency":
        return f"{i}. 🔁 检查发现问题，让它重写：{'；'.join(o.get('issues', []))}"
    if name.startswith("_guard_"):
        return f"{i}. " + GUARD_LABELS.get(name[7:], f"⚠️ {name[7:]}")
    if name == "自检退回":
        return f"{i}. 🔁 回答前自己检查发现问题，重写：{'；'.join(o.get('issues', []))}"
    return f"{i}. {name}({json.dumps(a, ensure_ascii=False)[:60]})"


GUARD_LABELS = {"degenerate": "✂️ 回答开始车轱辘话，后面重复的截掉了", "broken_call": "🔁 查菜谱的指令写错了，让它重写",
                "same_above": "🔁 回答只写了“同上”，让它重写", "oom_retry": "🔁 对话太长，精简后重试",
                "timeout": "⏱ 想了 2 分钟还没好，让它马上回答", "stopped": "⏹ 已停止", "error": "⚠️ 出了点问题",
                "fallback_list": "🔧 换个办法：直接列出按你的食材找到的菜", "fallback": "⚠️ 这次没答好",
                "append": "🔧 你问的有一样没答到，末尾补上了",
                "fallback_facts": "🔧 换个办法：直接告诉你原菜谱里能确定的内容（还是这道菜）"}
VERDICT = {"safe": "", "unknown": "（过敏原待确认）", "unsafe": "（含过敏原）"}     # 搜索结果里的过敏检查：没问题的不标
VERDICT_WORD = {"safe": "没问题", "unknown": "拿不准", "unsafe": "含过敏原"}


def visible_steps(traj):
    """过程区只显示真正做了的事：空的“记住偏好”（什么都没记）不显示。"""
    return [s for s in traj or [] if not (s["tool"] == "update_profile" and not any((s.get("args") or {}).values()))]

# ---------------- 指代（“1”“第二道”“前两个”“除了第一个”“那个炒饭”“这道”）：见 agent/context.py


def clean_list(msg, is_list):
    """显示前整理推荐列表：同名的菜只留一个（“另一版本”之类）；是推荐列表时最多 5 道。"""
    import re
    out, seen, kept = [], set(), 0
    for ln in (msg or "").splitlines():
        m = re.match(r"^\s*(?:[-*•·]|\d{1,2}[.、)）])\s*(?:\*\*)?([^：:*\n]{1,30}?)(?:\*\*)?\s*[：:]", ln)
        if m:
            key = re.sub(r"[（(【\[].*?[）)】\]]|\s", "", m.group(1))
            if key in seen:
                continue
            seen.add(key)
            kept += 1
            if is_list and kept > 5:
                continue
        out.append(ln)
    return "\n".join(out)


def dedupe_recipes(tools, ids, limit=5):
    """卡片用：同名菜只留一个，最多 5 道。"""
    import re
    seen, out = set(), []
    for rid in ids or []:
        r = tools.kb.recs.get(rid) if tools is not None and hasattr(tools.kb, "recs") else None
        key = re.sub(r"[（(【\[].*?[）)】\]]|\s", "", (r or {}).get("name", rid))
        if key not in seen:
            seen.add(key)
            out.append(rid)
    return out[:limit]


FAILURES = Path("data/failures.jsonl")


def log_failure(kind, sid, session, question, answer, extra=None):
    """触发了保护措施、或用户打了“差”评：把这一轮存下来，第 2 阶段补训练数据 / 做真实对话测试集用。"""
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind, "sid": sid, "model": getattr(session, "model", None),
           "question": question, "answer": answer, "profile": getattr(session, "profile", None)}
    rec.update(extra or {})
    try:
        FAILURES.parent.mkdir(parents=True, exist_ok=True)
        with open(FAILURES, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass


_RUNNING = {}                                                  # 对话编号 → 正在回答的会话（「停止」按钮用）


def stop_run(sid):
    ses = _RUNNING.get(sid)
    if ses is not None:
        ses.stop_flag.set()


def tidy(text):
    """显示前的小修正：Markdown 会把“3~4 小时 … 2~3 人份”里成对的 ~ 当成删除线，数字之间的 ~ 换成全角“～”。"""
    import re
    text = re.sub(r"(?<=\d)\s*~\s*(?=\d)", "～", text or "")
    text = re.sub(r"⚠\ufe0f?\s*易错点", "💡 小提示", text)                # 模型照旧写“易错点”，网页上显示成“小提示”
    return re.sub(r"(?<=\*\*)(\s*)易错点", r"\1💡 小提示", text)


def tidy_live(text):
    """打字过程中用：同 tidy，另外“⚠️ 易错”这种还没打完的小标题先不显示，免得先闪出“易错点”再变成“小提示”。"""
    import re
    return re.sub(r"(?:⚠\ufe0f?\s*(?:易错?)?|(?<=\*\*)\s*易错?)$", "", tidy(text))


def trace_title(traj, secs, profile):
    """折叠栏标题：说人话——这一轮做了哪几件事、用了多久。"""
    n = lambda *names: sum(1 for st in traj if st["tool"] in names)
    checked = bool((profile or {}).get("allergens") or (profile or {}).get("diets")) and n("search_by_name", "search_recipes", "check_allergen")
    parts = [f"找了 {n('search_by_name', 'search_recipes')} 轮菜" if n("search_by_name", "search_recipes") else "",
             f"细看了 {n('get_recipe')} 份菜谱" if n("get_recipe") else "",
             "找了替代" if n("substitute") else "",
             "换算了用量" if n("scale_recipe") else "",
             "记下了你的偏好" if n("update_profile") else "",
             "按你的食材又找了一次" if n("_program_search") else "",
             "核对了你的过敏忌口" if checked else "",
             "检查后重写了一次" if n("自检退回", "_guard_consistency") else ""]
    body = "，".join(x for x in parts if x) or ("随口聊了一句" if n("_smalltalk") else "直接回答")
    return f"🔎 {body} · {secs:.0f} 秒"


def trace_block(title, lines):
    """过程做成 HTML 折叠块（<details> 默认收起），不依赖 Gradio 版本对 metadata 的折叠支持。"""
    import html as H
    body = "<br>".join(H.escape(x).replace("**", "") for x in lines) or "（这一轮没有调用工具）"
    return f'<details class="fm-trace"><summary>{H.escape(title)}<span class="fm-trace-hint">点开看过程</span></summary><div class="fm-trace-body">{body}</div></details>'


def as_text(c):
    """消息内容统一转成文字：新版 Gradio 把消息内容传回来时，可能是 [{"type": "text", "text": ...}] 这样的列表。"""
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        return str(c.get("text") or c.get("content") or "")
    if isinstance(c, (list, tuple)):
        return "".join(as_text(x) for x in c)
    return "" if c is None else str(c)


def is_trace(m):
    c = as_text(m.get("content"))
    return bool(m.get("metadata")) or c.startswith('<details class="fm-trace"')


def cost_of(model, u):
    p = PRICE.get(model)
    if not p:
        return 0.0
    g = lambda k: (u or {}).get(k, 0) or 0
    return (g("input_tokens") * p[0] + g("output_tokens") * p[1] + g("cache_read_input_tokens") * p[2] + g("cache_creation_input_tokens") * p[3]) / 1e6


THINKING = "⏳ 正在思考…"


def add_user(text, history):
    """第一步（立刻完成）：把用户的话放进对话框，再放一个“正在生成”的占位气泡；输入框清空。"""
    history = list(history or [])
    if not text or not text.strip():
        return "", history, ""
    history += [{"role": "user", "content": text}, {"role": "assistant", "content": THINKING}]
    return "", history, text


def bot(text, history, session, model_label, sid=""):
    """第二步（生成器）：后台线程跑模型，前台每 0.15 秒刷新占位气泡：
    还在查资料时显示“做到哪一步”；模型开始写回答后，回答逐字出现。
    全部完成后，占位气泡换成【可折叠的工具过程】+【正式回答】，再更新右侧画像、下方卡片和追问按钮。"""
    import gradio as gr
    import threading, queue
    keep = getattr(gr, "skip", None) or gr.update                  # “这个输出先不变”
    nochange = (keep(),) * 5                                     # info, board, 3 个追问按钮
    snap = lambda h: [dict(m) for m in h]
    history = list(history or [])
    if not text:
        yield (snap(history), session) + nochange
        return
    model = MODELS.get(model_label, "claude-haiku-5-5")
    if not is_local(model) and not os.environ.get("ANTHROPIC_API_KEY"):
        history[-1] = {"role": "assistant", "content": "还没设置 API key：关掉程序，在 PowerShell 里先运行 `$env:ANTHROPIC_API_KEY=\"你的key\"`，再启动。"}
        yield (snap(history), session) + nochange
        return
    hide = [gr.update(visible=False)] * 3
    if session is None and load_chat(sid):                          # 刷新过页面：从存档接着聊
        if _TOOLS is None:
            history[-1] = {"role": "assistant", "content": "⏳ 正在恢复上次的对话（第一次要加载菜谱库，约 10～20 秒）…"}
            yield (snap(history), session, keep(), keep(), *hide)
        session = restore_session(load_chat(sid))
    if session is None or session.model != model:
        if _TOOLS is None:
            history[-1] = {"role": "assistant", "content": "⏳ 第一次使用，正在加载菜谱库（约 10～20 秒）…"}
            yield (snap(history), session, keep(), keep(), *hide)
        if model.startswith("local:") and model not in _CLIENTS:
            history[-1] = {"role": "assistant", "content": "⏳ 第一次用本地模型，正在加载到显卡（约 10~30 秒）…"}
            yield (snap(history), session, keep(), keep(), *hide)
        session = ChatSessionLazy(client_for(model), get_tools(), model)
    q, box, t0 = queue.Queue(), {}, time.time()
    live = {"text": ""}

    def work():
        try:
            box["res"] = session.ask(as_text(text), on_step=q.put, on_text=lambda t: live.__setitem__("text", t))
        except Exception as e:                                         # noqa
            box["err"] = e
    th = threading.Thread(target=work, daemon=True)
    _RUNNING[sid] = session
    th.start()
    steps, first = [], True
    TICK = 0.04                                                  # 每 40 毫秒刷新一次（约 25 帧/秒）
    # 先检查好、再打字：模型写的草稿不上屏（检查不通过会被退回重写，菜谱卡的用料和做法最后还要换成原文），
    # 写的过程中只显示进度；检查通过、整理好以后，再用打字效果把最终答案打出来——屏幕上出现的字不会再被收回。
    REDO = ("自检退回", "_guard_consistency", "_guard_same_above", "_guard_broken_call")
    while th.is_alive() or not q.empty():
        try:
            steps.append(q.get(timeout=TICK))
        except queue.Empty:
            pass
        lines = [fmt_step(i, s) for i, s in enumerate(visible_steps(steps), 1)]
        n = len(live["text"])
        status = ""
        if n:
            redo = any(s["tool"] in REDO for s in steps)
            status = f"{'🔁 检查发现问题，正在重写' if redo else '✍️ 正在写回答'}（已写 {n} 字）"
        body = "\n".join(lines[-4:] + ([status] if status else []))
        history[-1] = {"role": "assistant", "content": f"⏳ 已用 {time.time() - t0:.0f} 秒（可以点「停止」）\n\n{body}" if body
                       else f"{THINKING}（{time.time() - t0:.0f} 秒）"}
        yield (snap(history), session, keep(), keep(), *(hide if first else [keep()] * 3))
        first = False
    _RUNNING.pop(sid, None)
    if "err" in box:
        e = box["err"]
        history[-1] = {"role": "assistant", "content": f"出错了：{type(e).__name__}: {e}"}
        yield (snap(history), session, side_info(session), keep(), *hide)
        return
    msg, traj, final = box["res"]
    if final.get("_ask"):                                            # 指代说不清：直接反问，不交给模型去猜
        history[-1] = {"role": "assistant", "content": msg}
        try:
            save_chat(sid, history, session)
        except Exception:
            pass
        yield (snap(history), session, keep(), keep(), *hide)
        return
    final = dict(final, recipes=dedupe_recipes(get_tools(), final.get("recipes") or []))
    msg = clean_list(msg, is_list=len(final.get("recipes") or []) >= 2)
    if getattr(session, "events", None):                             # 触发了保护措施：存下来（按问题类型 check:xxx 统计），以后补数据用
        log_failure("guard", sid, session, text, msg, {"sent": session.last_sent, "events": session.events,
                    "steps": [s.get("tool") for s in traj]})
    session.last_final, session.last_traj = final, traj
    history[-1] = {"role": "assistant",
                   "content": trace_block(trace_title(visible_steps(traj), time.time() - t0, session.profile), [fmt_step(i, s) for i, s in enumerate(visible_steps(traj), 1)])}
    shown_msg = tidy(msg) or "（空回答）"
    history.append({"role": "assistant", "content": ""})
    # 检查过的最终答案用打字效果打出来：每帧（0.04 秒）至少 2 个字，最长约 TYPE_SECS 秒打完（短回答约 1～2 秒，完整菜谱约 4 秒）
    step = max(2, -(-len(shown_msg) // int(TYPE_SECS / TICK)))
    for k in range(step, len(shown_msg), step):
        history[-1] = {"role": "assistant", "content": tidy_live(shown_msg[:k]) + " ▍"}
        yield (snap(history), session, keep(), keep(), *[keep()] * 3)
        time.sleep(TICK)
    history[-1] = {"role": "assistant", "content": shown_msg}
    fu = [str(x).strip()[:20] for x in (final.get("followups") or []) if str(x).strip()][:3]
    btns = [gr.update(value=fu[i], visible=True) if i < len(fu) else gr.update(visible=False) for i in range(3)]
    try:
        save_chat(sid, history, session)
    except Exception as e:                                             # 存档失败不影响聊天
        print(f"[存档] 失败：{type(e).__name__}: {e}")
    yield (snap(history), session, side_info(session), cards(session), *btns)


def protocol_for(model):
    """交卷方式：Claude 用 v2（没有“同上”）；自己训练的本地模型按 FM_PROTOCOL（第一阶段的模型是 v1，第二阶段训练出的是 v2）。"""
    return os.environ.get("FM_PROTOCOL", "v1") if is_local(model) else "v2"


def ChatSessionLazy(client, tools, model):
    from agent.chat import ChatSession
    return ChatSession(client, tools, model=model, guard=True, protocol=protocol_for(model),   # 产品里始终开着安全兜底
                       robust=True, time_budget=120,               # 保护措施 + 每轮最多约 2 分钟
                       track=True)                                 # 状态卡 + 必须动作 + 交卷检查 + 程序兜底


CHAT_DIR = Path("data/chats")


def _plain(x):
    """把 SDK 对象（TextBlock / ToolUseBlock / ThinkingBlock …）转成普通 dict，才能存成 JSON、下次再发给 API。"""
    if isinstance(x, list):
        return [_plain(i) for i in x]
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if hasattr(x, "model_dump"):
        return _plain(x.model_dump(exclude_none=True))
    if isinstance(x, SimpleNamespace):                                # 本地模型（llama.cpp / transformers）的内容块
        return _plain(vars(x))
    return x


def save_chat(sid, history, session):
    """每轮结束存一次：页面显示的聊天记录 + 恢复会话需要的全部状态（发给模型的消息、画像、花费、卡片）。"""
    if not sid or session is None:
        return
    import ui
    CHAT_DIR.mkdir(parents=True, exist_ok=True)
    data = {"history": history, "model": session.model, "profile": session.profile, "usage": session.usage,
            "msgs": _plain(session.msgs), "pending": _plain(session.pending),
            "last_final": getattr(session, "last_final", None),
            "state": session.state.to_dict() if getattr(session, "track", False) else None,
            "last_related": ui.related_ids(getattr(session, "last_traj", None)) or getattr(session, "last_related", []),
            "time": time.strftime("%Y-%m-%d %H:%M")}
    tmp = CHAT_DIR / f"{sid}.tmp"
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(CHAT_DIR / f"{sid}.json")


def load_chat(sid):
    f = CHAT_DIR / f"{sid}.json" if sid else None
    if not f or not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None


def restore_session(data):
    """从存档恢复一个能继续对话的 ChatSession（要加载知识库，所以放在下一次提问时才做）。"""
    from agent.chat import ChatSession
    ses = ChatSession(client_for(data["model"]), get_tools(), model=data["model"], guard=True, robust=True, time_budget=120, track=True,
                      protocol=protocol_for(data["model"]))
    ses.msgs, ses.pending = data["msgs"], data.get("pending") or []
    ses.profile, ses.usage = data.get("profile") or {}, data.get("usage") or ses.usage
    ses.last_final, ses.last_related = data.get("last_final"), data.get("last_related") or []
    from agent.state import DialogState                              # 旧存档没有状态卡：只恢复推荐列表
    ses.state = DialogState.from_dict(data.get("state"), data.get("rec_lists"), data.get("last_ids"))
    return ses


FEEDBACK = Path("data/feedback.jsonl")
RATE_TIP = '<div class="fm-rate-tip">给上一条回答打分：</div>'


def chat_list(limit=15):
    """历史对话：data/chats 里最近的 limit 个，标题 = 时间 + 第一句提问。返回 Radio 的 (标题, 编号) 列表。"""
    if not CHAT_DIR.exists():
        return []
    out = []
    for f in sorted(CHAT_DIR.glob("*.json"), key=lambda f: -f.stat().st_mtime)[:limit]:
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        first = next((t for m in d.get("history", []) if m.get("role") == "user" and (t := as_text(m.get("content")).strip())), "（空对话）")
        out.append((f"{d.get('time', '')[5:]}  {first[:14]}", f.stem))
    return out


RATINGS = {"好": 1.0, "一般": 0.5, "差": 0.0}


def last_answer_index(history):
    """最后一条正式回答（不是工具过程、不是“正在思考”的占位）在聊天记录里的位置。"""
    for j in range(len(history or []) - 1, -1, -1):
        m = history[j]
        if m.get("role") == "assistant" and not is_trace(m) and not str(m.get("content", "")).startswith("⏳"):
            return j
    return None


def record_feedback(history, idx, rating, sid, session):
    """三档评分（好 / 一般 / 差）：把“问题 + 回答 + 评分”追加到 data/feedback.jsonl。
    以后做 DPO：同一类问题里 好 > 一般 > 差，任意两档都能组成一对偏好数据（比只有好/差多出一倍的对）。
    同一条回答改评分时会再记一行，以最后一次为准。"""
    if not history or idx is None or not (0 <= idx < len(history)):
        return False
    m = history[idx]
    if m.get("role") != "assistant" or is_trace(m):
        return False
    q = next((history[j]["content"] for j in range(idx - 1, -1, -1) if history[j].get("role") == "user"), "")
    trace = next((history[j]["content"] for j in range(idx - 1, -1, -1) if is_trace(history[j])), "")
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "sid": sid, "index": idx, "rating": rating, "score": RATINGS.get(rating),
           "question": q, "answer": m.get("content"), "trace": trace,
           "model": getattr(session, "model", None), "profile": getattr(session, "profile", None),
           "recipes": (getattr(session, "last_final", None) or {}).get("recipes")}
    FEEDBACK.parent.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    if rating == "差":
        log_failure("rated_bad", sid, session, q, m.get("content"), {"trace": trace, "history": history[max(0, idx - 8):idx + 1]})
    return True


def side_info(session):
    import ui
    if session is None:
        return ui.profile_html({}, 0.0, "")
    return ui.profile_html(session.profile, cost_of(session.model, session.usage), session.model)


def cards(session):
    import ui
    if session is None or not getattr(session, "last_final", None):
        return ui.cards_html(None, None, None, None)
    rel = ui.related_ids(getattr(session, "last_traj", None)) or getattr(session, "last_related", [])
    return ui.cards_html(session.tools.kb, session.tools, session.last_final, session.profile, related=rel)


TYPE_SECS = 4                                                       # 最终答案最长打几秒（嫌快就调大）
CHAT_H = "calc(100vh - 300px)"                                   # 对话框高度跟着窗口变（最小 420px，见 ui.CSS）


def build_ui():
    import gradio as gr
    import ui
    n = sum(1 for _ in open(KB_PATH, encoding="utf-8")) if KB_PATH.exists() else 0
    style = dict(theme=ui.theme(), css=ui.CSS, js=ui.FORCE_LIGHT)
    try:
        demo = gr.Blocks(title="FoodMind 菜谱助手", **style)
    except TypeError:                                          # 新版 Gradio 把主题/样式移到了 launch()
        demo = gr.Blocks(title="FoodMind 菜谱助手")
    with demo:
        gr.HTML(ui.hero_html(n))
        session = gr.State(None)
        with gr.Row(equal_height=False):
            with gr.Column(scale=3):
                avatars = (str(ui.ASSETS / "avatar_user.svg"), str(ui.ASSETS / "avatar_bot.svg"))
                try:
                    # autoscroll=False：生成时不再强行拉到底（否则滚动条拖不动）；“在底部才跟着滚”由 ui.py 里的脚本负责
                    chat = gr.Chatbot(type="messages", height=CHAT_H, label="对话", avatar_images=avatars, show_label=False,
                                      autoscroll=False, elem_id="fm-chat")
                except TypeError:
                    chat = None
                if chat is None:
                  try:
                    chat = gr.Chatbot(type="messages", height=CHAT_H, label="对话", avatar_images=avatars, show_label=False,
                                      elem_id="fm-chat")
                  except TypeError:
                    chat = gr.Chatbot(height=520, label="对话", avatar_images=avatars, show_label=False)
                with gr.Row():
                    box = gr.Textbox(placeholder="比如：我对花生过敏，红烧排骨怎么做？", show_label=False, scale=6, container=False)
                    send = gr.Button("发送", variant="primary", scale=1, min_width=90)
                    stop = gr.Button("⏹ 停止", scale=1, min_width=80)
                    clear = gr.Button("新对话", scale=1, min_width=90)
                with gr.Row(elem_classes="fm-rate"):
                    rate_tip = gr.HTML('<div class="fm-rate-tip">给上一条回答打分：</div>')
                    RATE_LABELS = ("👍 好", "😐 一般", "👎 差")
                    rate_btns = [gr.Button(t, size="sm", min_width=70) for t in RATE_LABELS]
                with gr.Row(elem_classes="fm-follow"):
                    follow = [gr.Button("", visible=False, size="sm", min_width=60) for _ in range(3)]
                gr.Examples(EXAMPLES, inputs=box, label="试试这些")
            with gr.Column(scale=1, min_width=260):
                model = gr.Dropdown(list(MODELS), value=list(MODELS)[0], label="模型")
                info = gr.HTML(side_info(None))
                with gr.Group(elem_classes="fm-hist"):
                    hist = gr.Radio(choices=chat_list(), label="📜 历史对话（点一下切换）", interactive=True)
                gr.HTML(f'''<div class="fm-side" style="margin-top:12px"><h3>ℹ️ 说明</h3>
<div class="fm-small" style="line-height:1.8">🛡️ 每道菜都先查过敏忌口，做法步骤里的也查<br>🙅 菜谱库里没有的菜，直接说没有，不乱编<br>
📖 用料和做法照原菜谱；<b>💡 小提示是经验之谈</b>，里面的食材也查过过敏<br>⏳ 第一次提问要等 10～20 秒，在加载菜谱库</div></div>''')
        board = gr.HTML(cards(None))
        bridge_text = gr.Textbox(elem_id="fm-bridge-text", elem_classes="fm-bridge", show_label=False, container=False)
        bridge_btn = gr.Button("ask", elem_id="fm-bridge-btn", elem_classes="fm-bridge")

        pending = gr.State("")
        quiet = dict(show_progress="hidden")                     # 不要 Gradio 自带的 processing 遮罩，进度显示在气泡里
        outs = [chat, session, info, board, *follow]
        # 对话编号存在浏览器里（localStorage），刷新页面不丢；聊天内容存在 data/chats/<编号>.json
        sid = gr.BrowserState("", storage_key="foodmind_sid") if hasattr(gr, "BrowserState") else gr.State("")

        def on_load(cur):
            import uuid
            from types import SimpleNamespace as NS
            data = load_chat(cur)
            if not data:
                return cur or uuid.uuid4().hex[:12], [], side_info(None), gr.update(choices=chat_list(), value=None)
            fake = NS(profile=data.get("profile") or {}, usage=data.get("usage") or {}, model=data.get("model", ""))
            try:
                info_html = side_info(fake)
            except Exception:
                info_html = side_info(None)
            return cur, data.get("history") or [], info_html, gr.update(choices=chat_list(), value=cur)
        demo.load(on_load, [sid], [sid, chat, info, hist])

        def switch(target, cur):
            """切到另一段历史对话：显示它的聊天记录和画像；会话对象清空，下次提问时从存档恢复。"""
            from types import SimpleNamespace as NS
            data = load_chat(target)
            if not data or target == cur:
                return (cur, gr.update(), gr.update(), gr.update(), gr.update(), gr.update(), *[gr.update()] * 3)
            fake = NS(profile=data.get("profile") or {}, usage=data.get("usage") or {}, model=data.get("model", ""))
            return (target, data.get("history") or [], None, side_info(fake), cards(None), gr.update(value=target),
                    *[gr.update(visible=False)] * 3)
        hist.input(switch, [hist, sid], [sid, chat, session, info, board, hist, *follow], **quiet)

        def make_rate(label):
            rating = label.split(" ", 1)[1]

            def on_rate(history, s_id, ses):
                idx = last_answer_index(history)
                if record_feedback(history, idx, rating, s_id, ses):
                    return f'<div class="fm-rate-tip">已评：<b>{rating}</b>（可以改）</div>'
                return '<div class="fm-rate-tip">还没有回答可以评分</div>'
            return on_rate
        for btn, lab in zip(rate_btns, RATE_LABELS):
            btn.click(make_rate(lab), [chat, sid, session], [rate_tip], **quiet)

        def wire(ev, src):
            try:
                ev(add_user, [src, chat], [box, chat, pending], **quiet).then(bot, [pending, chat, session, model, sid], outs, **quiet) \
                    .then(lambda c: (gr.update(choices=chat_list(), value=c), RATE_TIP), [sid], [hist, rate_tip], **quiet)
            except TypeError:                                    # 旧版 Gradio 不认识某些参数
                ev(add_user, [src, chat], [box, chat, pending]).then(bot, [pending, chat, session, model, sid], outs)
        wire(send.click, box)
        wire(box.submit, box)
        for fb in follow:                                        # 追问按钮：按钮上的字就是要发的话
            wire(fb.click, fb)
        wire(bridge_btn.click, bridge_text)                      # 点卡片（前端 JS 填隐藏输入框再点隐藏按钮）

        def new_chat():
            import uuid
            return (uuid.uuid4().hex[:12], [], None, side_info(None), cards(None), gr.update(choices=chat_list(), value=None),
                    *[gr.update(visible=False)] * 3)
        clear.click(new_chat, None, [sid, chat, session, info, board, hist, *follow], **quiet)
        stop.click(stop_run, [sid], None, **quiet)                  # 只是举手示意：正在跑的那一轮看到后尽快停下
    return demo, style


def preload_local():
    """网页一启动就在后台载入本地模型（约半分钟）：打开网页、打字的这段时间里就载完了，第一次提问不用干等。"""
    for m in MODELS.values():
        if is_local(m):
            _th.Thread(target=_preload_one, args=(m,), daemon=True).start()


def _preload_one(m):
    """载入模型；llama.cpp 版再预热：把系统说明和工具说明先读一遍存进服务，第一次提问省几秒。"""
    try:
        c = client_for(m)
        if hasattr(c, "warmup"):
            s = ChatSessionLazy(c, get_tools(), m)
            c.warmup(s.system, s.schemas)
    except Exception as e:                                             # 预热失败不影响使用（比如服务还没起来）
        print(f"[本地模型] 预载入 / 预热没成功（不影响使用）：{type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    preload_local()
    demo, style = build_ui()
    import ui
    icon = str(ui.ASSETS / "favicon.png")                      # 浏览器标签上的小图标：蓝色饭碗 + 白米饭
    try:
        demo.launch(**style, favicon_path=icon)               # 新版 Gradio：主题/样式在这里生效
    except TypeError:
        demo.launch(favicon_path=icon)
