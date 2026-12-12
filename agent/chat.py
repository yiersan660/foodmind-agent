"""多轮对话：保留对话历史和用户画像，每轮用户发言跑一次工具调用循环，直到模型调用 final_answer。
和评测用的 loop.run_episode 规则一致（过敏硬约束、交卷前自检、提示缓存），区别是：
- 历史跨轮保留（“第二道怎么做”“换成 4 人份”能接上）；画像跨轮保留（说过一次花生过敏，后面都避开）。
- 工具多了 search_by_name（第三版工具），能回答“红烧肉怎么做”，并按四档如实说“库里没有/相近的有”。
- 交卷后，final_answer 的工具结果先暂存，和下一句用户发言放在同一条 user 消息里（API 要求 user/assistant 交替）。"""
import json, threading, time
from . import tools as TL
from .curated import prefer_curated
from .kb import recipe_quality   # noqa: F401（旧代码从这里取）
from .loop import FINAL_TOOL, PROFILE_TOOL, selfcheck_issues, added_issues
from .issues import INCOMPLETE, FIXABLE_BY_SEARCH, REPLACE_IN_FOCUS, gen_fail       # 回答能用只是漏了东西（末尾补一句）/ 程序按食材查一次能补救：见 issues.py
from .prompts import (CHAT_SYSTEM, NUDGE, RULE6_V1, RULE6_V2, CHAT_SYSTEM_V2, NUDGE_V2, FINAL_DESC_V1, FINAL_DESC_V2, HINT, FALLBACK, SAME_ABOVE, SMALLTALK)   # noqa: F401（提示词在 prompts.py）


# 三种运行方式（track=True 时）的差别都在这张表里：
#   反问       说不清指的是哪道菜时，直接反问用户（不调模型）
#   寒暄       “你好 / 谢谢 / 好的”程序直接回复
#   检查       交卷后按状态卡检查回答
#   退回次数   检查不过时最多退回几次让模型改
#   兜底       退回后还不行：程序替它查 / 读原文 / 补一句 / 直接列出查到的菜
#   清理       交卷后程序清理回答（内部用语、抄来的提示）、整理历史（删掉被退回的回答）
#   记录类也退回  网页上只记录的问题（系统用语、夹英文），只要造数据时算不合格，也退回让它改（issues.py 的“造数据不合格”列）
MODES = {
    "full":    dict(反问=True, 寒暄=True, 检查=True, 退回次数=1, 兜底=True, 清理=True),     # 网页
    "teacher": dict(反问=False, 寒暄=False, 检查=True, 退回次数=2, 兜底=False, 清理=False, 记录类也退回=True),  # 造数据的老师：改不好就照原样交（这一轮会被筛掉）
    "model":   dict(反问=False, 寒暄=False, 检查=False, 退回次数=0, 兜底=False, 清理=False),  # 评测“只有模型”
}


class ChatSession:
    def __init__(self, client, tools, model="claude-haiku-5-5", max_turns=8, max_tokens=4096, selfcheck=True, guard=False,
                 robust=False, time_budget=None, track=False, protocol="v1", mode="full"):
        """robust=True（聊天前端用；评测保持 False，分数可比）：
        - 模型复写、工具调用写坏、交卷只写“同上”：丢掉这次输出，提示后重答（最多 2 次）
        - 出错 / 超时 / 用户点停止：这一轮不把半截的垃圾留在对话历史里，换成一句简短说明
        time_budget：每轮最多多少秒，到了就要求模型立即交卷。
        track=True（聊天前端用）：每轮走 记状态（state.py）→ 定必须动作（policy.py）→ 交卷检查（consistency.py）→ 不行就程序兜底。
        protocol：v1 = 文字回答 + final_answer(message=“同上”)（第一阶段的模型）；v2 = 文字回答 + final_answer 只交结构化信息。
        mode（track=True 时）：full = 网页（检查 + 退回 + 程序兜底 + 寒暄 / 反问 / 清理）；
                              teacher = 造数据的老师（附状态卡、检查后可以退回改一次，不用任何程序兜底）；
                              model = 评测“只有模型”（附状态卡，不检查、不退回、不兜底）。"""
        self.client, self.tools, self.model, self.guard = client, tools, model, guard
        self.protocol, self.mode = protocol, mode
        self.M = MODES[mode]
        self.track = bool(track and hasattr(tools, "kb"))
        if self.track:
            from .state import DialogState
            self.state = DialogState()
        self.last_sent = ""
        self.robust, self.time_budget = robust, time_budget
        self.local = bool(getattr(getattr(client, "messages", None), "supports_on_text", False))
        self.stop_flag = threading.Event()                 # 前端「停止」按钮
        self.events = []                                   # 这一轮触发了哪些保护（复写、写坏、同上、显存、超时、停止、出错）
        self.max_turns, self.max_tokens, self.selfcheck = max_turns, max_tokens, selfcheck
        self.profile = {}
        self.msgs = []
        self.pending = []                     # 上一轮 final_answer 的工具结果，和下一句用户发言一起发
        self.schemas = TL.TOOL_SCHEMAS_V3 + [PROFILE_TOOL, self._final_tool()]
        self.system = (CHAT_SYSTEM_V2 if protocol == "v2" else CHAT_SYSTEM).format(profile="（新对话，尚未记录）")   # 一局里 system 不变
        self.usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}

    def _final_tool(self):
        t = json.loads(json.dumps(FINAL_TOOL))
        if self.protocol == "v2":
            t["input_schema"]["properties"].pop("message", None)
            t["input_schema"]["required"] = []
            t["description"] = FINAL_DESC_V2 + t["description"].replace("在 message 里", "在回答里")
        else:
            t["description"] = FINAL_DESC_V1 + t["description"]
        t["input_schema"]["properties"]["added_ingredients"] = {
            "type": "array", "items": {"type": "string"}, "description": "【厨师补充】里额外建议、菜谱原文没有的食材（含替代品），系统会做过敏/忌口检查"}
        t["input_schema"]["properties"]["followups"] = {
            "type": "array", "items": {"type": "string"}, "description": "2~3 个用户接下来可能想问的短问题（≤12 字），前端做成一点就发的按钮"}
        if self.selfcheck:
            t["input_schema"]["properties"]["requested_ingredients"] = {
                "type": "array", "items": {"type": "string"}, "description": "按食材推荐时，用户明确说要用的食材（用于自动核对）"}
        return t

    def _create(self, on_text=None):
        """调一次模型。on_text 不为空且客户端支持流式时，边生成边把 final_answer 里 message 已生成的部分回调出去（逐字显示）。"""
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=self.system, tools=self.schemas, messages=self.msgs,
                  extra_body={"cache_control": {"type": "ephemeral"}})
        if self.local and self.robust:                     # 本地模型：自己实现的逐字回调 + 可中途停止
            on_text and on_text("")
            return self.client.messages.create(**kw, on_text=on_text, should_stop=self.stop_flag.is_set)
        if on_text is None or not hasattr(self.client.messages, "stream"):
            return self.client.messages.create(**kw)
        names, bufs, texts = {}, {}, {}
        on_text("")                                                     # 新的一次回复：前端清空上次的半截文字
        with self.client.messages.stream(**kw) as st:
            for ev in st:
                et = getattr(ev, "type", "")
                if et == "content_block_start":
                    cb = ev.content_block
                    names[ev.index] = getattr(cb, "name", None) if getattr(cb, "type", "") == "tool_use" else "_text"
                elif et == "content_block_delta":
                    d = ev.delta
                    if getattr(d, "type", "") == "input_json_delta" and names.get(ev.index) == "final_answer":
                        bufs[ev.index] = bufs.get(ev.index, "") + d.partial_json
                        part = partial_message(bufs[ev.index])
                        if part and not texts and len(part) > 4:        # 兼容：模型把回答写在 message 里
                            on_text(part)
                    elif getattr(d, "type", "") == "text_delta":
                        texts[ev.index] = texts.get(ev.index, "") + d.text
                        on_text("".join(texts[k] for k in sorted(texts)))
            return st.get_final_message()

    def ask(self, text, on_step=None, on_text=None):
        """处理一句用户发言，返回 (给用户的回答, 这一轮的工具调用轨迹, final)。
        on_step：每完成一次工具调用就回调一次（前端用来实时显示“正在做什么”）。"""
        if self.guard:                                   # 安全兜底：规则认出的过敏/忌口直接记进画像（不改对话内容）
            from . import guard as G
            G.merge(self.profile, G.extract(text))
        self.events, self.stop_flag = [], threading.Event()
        traj, ctx, sent = [], None, text
        if self.track:                                   # 第 1、2 步：记状态、定必须动作；说不清指的哪道菜就直接反问
            ctx, sent, early = self._begin(text, traj, on_step)
            if early is not None:
                return early
        self.last_sent = sent
        n0 = len(self.msgs)                              # 这一轮开始前的历史长度（出错时回滚到这里）
        self.msgs.append({"role": "user", "content": self.pending + [{"type": "text", "text": sent}]})
        self.pending = []
        final, repairs, retries, forced, t_start = None, 0, 0, False, time.time()
        cons_tries = 0                                                  # 一致性检查最多退回 1 次
        last_said, nudged = "", False                                   # 这一轮里模型最近一次写出的文字回答（被自检退回后它可能只回“同上”）

        def note(kind):
            self.events.append(kind)
            traj.append({"tool": "_guard_" + kind, "args": {}, "out": {}})
            on_step and on_step(traj[-1])

        def add(tool, args=None, out=None):
            traj.append({"tool": tool, "args": args or {}, "out": out or {}})
            on_step and on_step(traj[-1])

        def retry(why):
            """丢掉这次输出（不进历史），在最后一条用户消息后面加一句提示，让模型重答。"""
            nonlocal retries
            retries += 1
            last = self.msgs[-1]
            if isinstance(last["content"], list):
                last["content"] = list(last["content"]) + [{"type": "text", "text": HINT.format(why=why), "_hint": True}]

        for turn in range(self.max_turns):
            if self.robust and self.stop_flag.is_set():
                note("stopped")
                break
            if self.robust and self.time_budget and not forced and turn > 0 and time.time() - t_start > self.time_budget:
                forced = True                            # 超时：要求马上交卷（再给一次机会）
                note("timeout")
                if isinstance(self.msgs[-1]["content"], list):
                    self.msgs[-1]["content"] = list(self.msgs[-1]["content"]) + [
                        {"type": "text", "text": "提醒：时间到了，请根据已有信息直接调用 final_answer。", "_hint": True}]
            elif forced and turn > 0 and final is None and self.robust and time.time() - t_start > self.time_budget * 1.5:
                break
            try:
                resp = self._create(on_text)
            except Exception as e:                       # noqa：robust 时出错不往外抛，给一句说明
                if not self.robust:
                    raise
                note("error")
                self.events.append(f"{type(e).__name__}: {str(e)[:200]}")
                break
            for ev in getattr(resp, "events", []) or []:
                if ev not in ("stopped",):
                    note(ev)
            if "stopped" in (getattr(resp, "events", []) or []):
                note("stopped")
                break
            u = getattr(resp, "usage", None)
            for k in self.usage:
                self.usage[k] += (getattr(u, k, 0) or 0) if u else 0
            uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
            _t = "".join(getattr(x, "text", "") for x in resp.content if getattr(x, "type", "") == "text").strip()
            if self.robust and self.local and retries < 2:
                fin = [b for b in uses if b.name == "final_answer"]
                bad = None
                if getattr(resp.content, "broken", False) and not uses and len(_t) < 10:
                    bad = "工具调用的格式写坏了"
                elif fin and (self.protocol == "v2" or (fin[0].input or {}).get("message", "").strip() in SAME_ABOVE) \
                        and not (_t or last_said):
                    bad = "交卷前没有写回答" if self.protocol == "v2" else "交卷只写了“同上”，但前面没有写回答"
                    note("same_above")
                elif not uses and not _t:
                    bad = "什么都没有写"
                if bad:
                    retry(bad)
                    continue
            self.msgs.append({"role": "assistant", "content": resp.content})
            if len(_t) > 20 or (_t and not uses):          # 纯文字回复一定是回答本身
                last_said = _t
            if not uses:
                said = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
                if not nudged and turn < self.max_turns - 1:
                    # 写了文字回答却没交卷：提醒一次（推荐了哪些菜要结构化提交，前端卡片和自动核对都靠它）
                    nudged = True
                    traj.append({"tool": "_nudge_text", "args": {}, "out": {}})
                    on_step and on_step(traj[-1])
                    self.msgs.append({"role": "user", "content": [{"type": "text", "text": NUDGE_V2 if self.protocol == "v2" else NUDGE}]})
                    continue
                final = {"message": said or last_said, "recipes": []}
                if ctx is not None and turn < self.max_turns - 1:      # 没交卷的文字回答也要检查
                    fb = self._judge(final, text, traj, ctx, turn, note, add)
                    if fb is not None and "final" in fb:
                        final = fb["final"]
                    elif fb is not None:
                        final = None
                        self.msgs.append({"role": "user", "content": [{"type": "text", "text": "（系统检查：" + json.dumps(
                            fb["out"], ensure_ascii=False, default=str)[:6000] + "）"}]})
                        continue
                break
            results = []
            for b in uses:
                args = dict(b.input or {})
                if self.track and self.state.taste == "喜欢辣" and "不吃辣" in (args.get("diets") or []):   # 用户说了喜欢辣，模型却加了“不吃辣”：去掉再执行
                    args["diets"] = [x for x in args["diets"] if x != "不吃辣"]
                    self.events.append("dropped:不吃辣")
                if b.name == "final_answer":
                    issues = selfcheck_issues(self.tools, args.get("recipes", []), args.get("requested_ingredients") or [], self.profile) \
                        if self.selfcheck else []
                    issues = issues + added_issues(args.get("added_ingredients") or [], self.profile)   # 补充食材的过敏检查始终开启
                    if issues and repairs < 2 and turn < self.max_turns - 1:
                        repairs += 1
                        out = {"ok": False, "selfcheck_failed": issues, "instruction": "请修改后重新调用 final_answer。"}
                        traj.append({"tool": "自检退回", "args": {}, "out": {"issues": issues}})
                        on_step and on_step(traj[-1])
                    else:
                        final, out = args, {"ok": True}
                        said = "".join(getattr(x, "text", "") for x in resp.content if getattr(x, "type", "") == "text").strip() or last_said
                        if self.protocol == "v2":
                            final = dict(args, message=said or "")
                        elif said and len(said) > len((args.get("message") or "").strip()):
                            final = dict(args, message=said)
                        if ctx is not None:                                       # 第 3、4 步：检查，不行就逐级兜底
                            fb = self._judge(final, text, traj, ctx, turn, note, add)
                            if fb is not None and "final" in fb:
                                final, out = fb["final"], {"ok": True}
                            elif fb is not None:
                                final, out = None, fb["out"]
                        elif self.robust and cons_tries < 1 and hasattr(self.tools, "kb"):
                            hard, soft = self._consistency(final, text, traj)
                            self.events += ["soft:" + x for x in soft]
                            if hard and turn < self.max_turns - 1:
                                cons_tries, final = cons_tries + 1, None
                                out = {"ok": False, "consistency_failed": hard,
                                       "instruction": "请按上面的问题修改：重新写出完整的文字回答，再调用 final_answer。"}
                                self.events.append("consistency")
                                traj.append({"tool": "_guard_consistency", "args": {}, "out": {"issues": hard}})
                                on_step and on_step(traj[-1])
                elif b.name == "update_profile":
                    for k in ("allergens", "diets", "dislikes"):
                        self.profile[k] = sorted(set(self.profile.get(k, [])) | set(args.get(k, [])))
                    out = {"profile": self.profile}
                elif hasattr(self.tools, b.name):
                    try:
                        out = getattr(self.tools, b.name)(**args)
                        if b.name == "search_by_name":
                            out = prefer_curated(self.tools, add_quality(self.tools.kb, out), args)
                    except Exception as e:
                        out = {"error": f"{type(e).__name__}: {e}"}
                else:
                    out = {"error": "unknown_tool"}
                if b.name != "final_answer":
                    traj.append({"tool": b.name, "args": args, "out": out})
                    on_step and on_step(traj[-1])
                txt = json.dumps(out, ensure_ascii=False, default=str)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": txt[:8000]})
            if final is not None:
                self.pending = results                     # 交卷的工具结果留到下一句用户发言时一起发
                break
            if turn == self.max_turns - 2:
                results.append({"type": "text", "text": "提醒：下一轮是最后一轮，请直接调用 final_answer。"})
            self.msgs.append({"role": "user", "content": results})
        if ctx is not None and final is not None and self.M["清理"]:
            self._clean(final, traj, on_step)
            self._render_card(final, traj, on_step, ctx, text)
            self._tidy_turn(n0, final, ctx)
        for m in self.msgs:                                # 重答提示只在这一轮有用：去掉，不留在历史里
            if isinstance(m.get("content"), list) and any(isinstance(b, dict) and b.get("_hint") for b in m["content"]):
                m["content"] = [b for b in m["content"] if not (isinstance(b, dict) and b.get("_hint"))]
        if self.robust and final is not None and (final.get("message") or "").strip() in SAME_ABOVE:
            final = None                                   # 重答了还是空的 / “同上”：当作失败处理
        if final is None:
            msg = "（已停止）" if "stopped" in self.events else (FALLBACK if self.robust else
                                                                 "抱歉，这个问题我没能在限定步骤内完成，请换个说法再试试。")
            final = {"message": msg, "recipes": []}
            self.pending = []
            if self.robust:                                # 这一轮半截的输出全部丢掉，只留用户的话 + 一句说明
                self.msgs = self.msgs[:n0 + 1]
                self.msgs.append({"role": "assistant", "content": [{"type": "text", "text": msg}]})
                if "stopped" not in self.events and "error" not in self.events:
                    self.events.append("fallback")
            elif self.msgs and self.msgs[-1]["role"] == "user":           # 最后一条是工具结果：补一句占位，保持交替
                self.msgs.append({"role": "assistant", "content": [{"type": "text", "text": final["message"]}]})
        if self.guard:
            from . import guard as G
            final = G.enforce(self.tools, final, self.profile)
        if ctx is not None and final.get("message") not in (FALLBACK, "（已停止）"):
            self.state.after_answer(text, final, final.get("message", ""), traj, self.tools.kb)
        return final.get("message", ""), traj, final

    def _consistency(self, final, text, traj):
        """没有状态卡时（旧用法）的检查：只看用户这一句话。"""
        from .consistency import check
        try:
            return check(self.tools.kb, final, text, _seen_ids(traj))
        except Exception as e:                                             # 检查本身出错不影响回答
            return [], [f"一致性检查出错：{type(e).__name__}: {e}"]

    # ---------------- 聊天前端：状态卡 + 必须动作 + 检查 + 兜底
    def _begin(self, text, traj, on_step):
        from . import policy as P
        kb = self.tools.kb
        d, ref = self.state.update(text, kb)
        if self.guard and (d.allergens or d.taste):                    # 小模型（开着时）认出的过敏 / 口味：和规则认出的合在一起
            from . import guard as G
            G.merge(self.profile, {"allergens": d.allergens, "diets": ["不吃辣"] if d.taste == "不辣" else []})
            if d.taste == "喜欢辣" and "不吃辣" in (self.profile.get("diets") or []):     # 改口说喜欢辣了
                self.profile["diets"] = [x for x in self.profile["diets"] if x != "不吃辣"]
        if ref.ask and self.M["反问"]:
            return None, text, (ref.ask, [], {"message": ref.ask, "recipes": [], "_ask": True})
        reply = self._smalltalk(text) if self.M["寒暄"] else None
        if reply:                                                      # 寒暄 / 收尾：程序直接回复，也记进历史
            self.msgs.append({"role": "user", "content": self.pending + [{"type": "text", "text": text}]})
            self.msgs.append({"role": "assistant", "content": [{"type": "text", "text": reply}]})
            self.pending, self.last_sent = [], text
            traj.append({"tool": "_smalltalk", "args": {}, "out": {}})
            return None, text, (reply, traj, {"message": reply, "recipes": [], "_smalltalk": True})
        expects = P.expectations(d, ref, self.state, kb)
        note = self.state.note(d, ref, expects, self.profile)
        card = self.state.card(self.profile)
        for tool, args in (("_state", {"card": card}) if note and card and "用户目前" in note else (None, None),
                           ("_ref", {"note": ref.show}) if ref.show else (None, None)):
            if tool:
                traj.append({"tool": tool, "args": args, "out": {}})
                on_step and on_step(traj[-1])
        focus = self.state.focus_of(ref) if (d.intent or d.full) else None
        if focus:
            what = "的完整做法" if d.full else {"modify": "能不能这样改", "question": "的问题"}[d.intent]
            traj.append({"tool": "_intent", "args": {"note": f"理解为：在问「{focus[1]}」{what}" +
                                                             (f"（{'、'.join(d.asked)}）" if d.asked else "") + "，不换菜"}, "out": {}})
            on_step and on_step(traj[-1])
        ctx = {"state": self.state, "diff": d, "ref": ref, "expects": expects, "level": 0, "prog": None, "focus": focus}
        self.last_diff = d                                             # 长对话实测要看这一轮在改菜还是在问
        return ctx, text + ("\n\n" + note if note else ""), None

    def _clean(self, final, traj, on_step):
        """程序直接清理回答：内部用语、别的菜抄来的提示、重复的提示。"""
        from .consistency import clean_lines, sanitize
        mine = set(final.get("recipes") or [])
        others = [a["msg"] for a in self.state.answers if not mine & set(a.get("recipes") or [])]
        text, n = clean_lines(sanitize(final.get("message")), others)
        if text and text != (final.get("message") or "").strip():
            final["message"] = text
            if n:
                self.events.append("dedupe_lines")
                traj.append({"tool": "_cleaned", "args": {"n": n}, "out": {}})
                on_step and on_step(traj[-1])

    def _render_card(self, final, traj, on_step, ctx, text):
        """菜谱卡的用料和做法换成原文（模型改写原文时容易漏步骤、编配料）；历史里也记换过的版本。"""
        import os
        from . import policy as P
        if os.environ.get("FM_CARD") == "0":                            # 对比用：关掉这一步
            return
        try:
            new = P.render_card(self.tools.kb, self.state, final, traj, ctx["diff"], ctx["ref"], text)
        except Exception as e:                                         # 换不了就保留模型写的
            self.events.append(f"soft:菜谱卡按原文出错 {type(e).__name__}: {e}")
            return
        if new and new != (final.get("message") or "").strip():
            final["message"], final["_patched"] = new, True
            self.events.append("card_from_source")
            traj.append({"tool": "_card_from_source", "args": {"recipe_id": (final.get("recipes") or [None])[0]}, "out": {}})
            on_step and on_step(traj[-1])

    def _smalltalk(self, text):
        import re
        t = re.sub(r"[\s，,。.！!？?~～、…😊🙏👍❤️]+", "", (text or "").lower())
        prev = self.state.answers[-1]["msg"][-40:] if self.state.answers else ""
        asked = bool(re.search(r"[？?吗]", prev))
        for kind, pat, reply in SMALLTALK:
            if t and re.fullmatch(pat, t):
                if kind == "ok" and asked:                             # 上一轮在问“要不要…？”：“好”是在回答，交给模型
                    return None
                return reply
        return None

    def _tidy_turn(self, n0, final, ctx=None):
        """这一轮答完后整理历史（只影响以后发给模型的内容）：
        - 被检查退回的那几次回答连同退回说明一起删掉：小模型看到历史里的错答案容易照抄，也省上下文
        - 最后是程序直接列出的菜 / 程序在末尾补了一句：把历史里模型那次回答换成实际给用户看的内容
        - 程序查到的菜（菜名 + 编号）作为证据留给下一轮，模型才知道这些菜是查来的、不会说“库里没有”"""
        from .local_llm import _get
        bad = lambda m: m["role"] == "user" and isinstance(m["content"], list) and any(
            (_get(b, "type") == "tool_result" and '"ok": false' in str(_get(b, "content", ""))) or
            (_get(b, "type") == "text" and str(_get(b, "text", "")).startswith("（系统检查：")) for b in m["content"])
        i = n0 + 1
        while i < len(self.msgs) - 1:
            if self.msgs[i]["role"] == "assistant" and bad(self.msgs[i + 1]):
                del self.msgs[i:i + 2]
            else:
                i += 1
        if final.get("_fallback") or final.get("_patched"):
            for m in reversed(self.msgs[n0 + 1:]):
                if m["role"] == "assistant":
                    calls = [b for b in m["content"] if _get(b, "type") == "tool_use"]
                    def fa(b):                                   # 交卷的写法和这个模型训练时一样：v1 带 message=“同上”，v2 不带 message
                        args = {k: v for k, v in dict(_get(b, "input") or {}).items() if k != "message"}
                        args["recipes"] = final.get("recipes") or []
                        return {"type": "tool_use", "id": _get(b, "id"), "name": "final_answer",
                                "input": args if self.protocol == "v2" else dict(args, message="同上")}
                    m["content"] = [{"type": "text", "text": final["message"]}] + [
                        fa(b) if _get(b, "name") == "final_answer" else b for b in calls]
                    break
        final.pop("_fallback", None)
        final.pop("_patched", None)
        prog = (ctx or {}).get("prog")
        if prog and prog.get("recipes"):
            ev = "、".join(f"「{r['name']}」({r['id']})" for r in prog["recipes"][:8])
            self.pending = list(self.pending) + [{"type": "text", "text": f"（上一轮系统按 {'、'.join(prog['include'])} 查到过：{ev}）"}]

    def _judge(self, final, text, traj, ctx, turn, note, add):
        """检查交卷。返回 None（通过）/ {"out": 退回的说明} / {"final": 兜底的回答}。
        第 1 次不通过：退回并说明问题；第 2 次：程序替它查（或读菜谱）再退回；第 3 次（或步数快用完）：直接列出程序查到的菜。"""
        from .consistency import check, sanitize
        from . import policy as P
        if not self.M["检查"]:                                         # 评测“只有模型”：不检查、不退回、不兜底
            return None
        final["message"] = sanitize(final.get("message"))              # “同上，但…”、工具调用残片：程序直接去掉
        from .consistency import fix_taste
        final["message"], cut = fix_taste(final["message"], self.tools.kb, final.get("recipes"), text, ctx.get("diff"))
        if cut:                                                        # 没辣的菜说成“微辣”：程序直接去掉这几个字
            self.events.append("fix_taste")
            add("_fixed_taste", {"removed": cut}, {})
        if not final["message"] and not last_turn(turn, self.max_turns):
            ctx["level"] += 1
            add("_guard_consistency", {}, {"issues": ["回答是空的（只写了“同上”）"]})
            return {"out": {"ok": False, "issues": ["回答是空的"], "instruction": "请先写出完整的文字回答，再调用 final_answer。"}}
        try:
            hard, soft = check(self.tools.kb, final, text, _seen_ids(traj), ctx=dict(ctx, traj=traj))
        except Exception as e:                                         # 检查本身出错不影响回答
            self.events.append(f"soft:检查出错 {type(e).__name__}: {e}")
            return None
        self.events += ["soft:" + x for x in soft]
        if self.M.get("记录类也退回"):
            hard = hard + [x for x in soft if gen_fail(x.code)]
        if not hard:
            return None
        ctx["level"] += 1
        last = turn >= self.max_turns - 2                              # 步数快用完：直接收尾
        codes = {h.code for h in hard}
        self.events += ["check:" + c for c in sorted(codes)]
        if not self.M["兜底"]:                                         # 造数据：退回改；还不行就照原样交（这一轮会被筛掉），不用程序兜底
            if ctx["level"] <= self.M["退回次数"] and not last:
                add("_guard_consistency", {}, {"issues": [str(h) for h in hard]})
                return {"out": {"ok": False, "issues": [str(h) for h in hard],
                                "instruction": "请按上面的问题修改：针对用户这句话重新写出完整的文字回答，再调用 final_answer。"}}
            self.events.append("accepted_with_issues")
            return None
        st, issues, pick = ctx["state"], [str(h) for h in hard], bool(ctx["ref"].picks)
        incomplete = codes <= INCOMPLETE                               # 回答能用，只是漏了用户的食材
        # 第 1 次：退回说明问题。例外：用户明确选了某道菜、回答只是漏了新食材 → 不退回，直接在末尾补一句
        if ctx["level"] <= self.M["退回次数"] and not last and not (pick and incomplete):
            add("_guard_consistency", {}, {"issues": issues})
            return {"out": {"ok": False, "issues": issues,
                            "instruction": "请按上面的问题修改：针对用户这句话重新写出完整的文字回答，再调用 final_answer。"}}
        # 没读原文就讲做法：程序读好，再给一次机会（写做法只能靠模型）
        need_read = next((e for e in ctx["expects"] if e.code == "read_recipe" and e.code in codes), None)
        if need_read and not ctx.get("read_done") and not last:
            ctx["read_done"] = True
            o = self.tools.get_recipe(need_read.args["id"])
            add("_program_read", {"recipe_id": need_read.args["id"]}, o)
            return {"out": {"ok": False, "issues": issues, "program_result": o,
                            "instruction": "系统已经替你读好了这道菜的原文（program_result）：按它重新写出完整回答，再调用 final_answer。"}}
        # 在改 / 问正在聊的菜：兜底不换菜。漏了回应 → 末尾补一句程序能确定的事实；回答不能用 → 换成这些事实
        if ctx.get("focus") and (ctx["diff"].intent or ctx["diff"].full):
            d, focus = ctx["diff"], ctx["focus"]
            if incomplete:
                line = (P.question_line(self.tools, st, d, focus, self.profile, text) if d.intent == "question" and not d.full
                        else P.modify_line(self.tools, st, d, focus, self.profile))
                if line:
                    note("append")
                    return {"final": dict(final, message=(final.get("message") or "").rstrip() + "\n\n" + line["text"],
                                          recipes=list(final.get("recipes") or []) + line["ids"], _extra=line["ids"], _patched=True)}
                self.events.append("accepted_with_issues")
                return None
            if codes & REPLACE_IN_FOCUS or not final.get("message"):        # 照抄 / 说错原文 / 换了菜：错话不能留在历史里（后面几轮会跟着抄）
                fb = P.focus_answer(self.tools, st, d, focus, self.profile, text)
                if fb:
                    note("fallback_facts")
                    return {"final": dict(fb, _fallback=True)}
                if "copy" in codes or not final.get("message"):          # 程序也没有能确定的事实：照抄 / 空的只能说没答好
                    note("fallback")
                    return {"final": {"message": FALLBACK, "recipes": []}}
                # 其它问题、程序又给不出事实：保留模型的回答（比一句“没答好”有用）
            self.events.append("accepted_with_issues")
            return None
        # 同样的问题还在（小模型基本不听退回说明）：程序接手，不再让它重答
        prog = ctx["prog"]
        if prog is None and st.core_have() and codes & FIXABLE_BY_SEARCH:
            prog = ctx["prog"] = P.program_search(self.tools, st, self.profile)
            add("_program_search", {"include": prog["include"], "dropped": prog["dropped"], "exclude": prog["exclude"]},
                {"total": prog.get("total"), "recipes": prog.get("recipes")})
        if incomplete:                                                 # 补一句：保留回答（尤其是用户自己选的菜）
            line = P.suggest_line(prog, st, ctx["diff"], pick, exclude=final.get("recipes") or [])
            if line:
                note("append")
                return {"final": dict(final, message=(final.get("message") or "").rstrip() + "\n\n" + line["text"],
                                      recipes=list(final.get("recipes") or []) + line["ids"], _extra=line["ids"], _patched=True)}
            self.events.append("accepted_with_issues")
            return None
        if prog and codes & FIXABLE_BY_SEARCH:                         # 换掉：回答本身不能用（照抄、编造、用了不要的…）
            fb = P.fallback_answer(prog, st)
            if fb:
                note("fallback_list")
                return {"final": dict(fb, _fallback=True)}
        if "copy" in codes:
            note("fallback")
            return {"final": {"message": FALLBACK, "recipes": []}}
        self.events.append("accepted_with_issues")
        return None


def last_turn(turn, max_turns):
    return turn >= max_turns - 2


def _seen_ids(traj):
    """这一轮工具查到过的菜谱 id。"""
    ids = []
    for s in traj:
        o = s.get("out") or {}
        for k in ("results", "recipes"):
            ids += [x.get("id") for x in o.get(k) or [] if isinstance(x, dict) and x.get("id")]
        if s.get("tool") == "get_recipe" and o.get("id"):
            ids.append(o["id"])
    return ids




def partial_message(js):
    """从还没生成完的 JSON 里取出 "message" 字段已生成的部分（处理转义；字符串没结束也能取）。"""
    import re
    m = re.search(r'"message"\s*:\s*"', js)
    if not m:
        return ""
    out, i, esc = [], m.end(), {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "/": "/", "r": "", "b": "", "f": ""}
    while i < len(js):
        c = js[i]
        if c == '"':
            break
        if c == "\\":
            if i + 1 >= len(js):
                break
            n = js[i + 1]
            if n == "u":
                if i + 6 > len(js):
                    break
                try:
                    out.append(chr(int(js[i + 2:i + 6], 16)))
                except ValueError:
                    pass
                i += 6
                continue
            out.append(esc.get(n, n))
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def add_quality(kb, out):
    """给 search_by_name 的结果加 quality；同一个 level 内把同名的版本按 quality 从高到低排（不同名的菜顺序不动）。"""
    res = out.get("results") if isinstance(out, dict) else None
    if not res:
        return out
    for x in res:
        r = kb.recs.get(x.get("id"))
        if r:
            x["quality"] = recipe_quality(r)
    order = {}
    for i, x in enumerate(res):
        order.setdefault(x.get("name"), i)
    res.sort(key=lambda x: (order.get(x.get("name"), 0), -x.get("quality", 0)))
    out["results"] = res
    return out
