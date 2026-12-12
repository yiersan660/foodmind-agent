"""LLM Agent 循环（Anthropic tool-use 协议）。client 只要有 client.messages.create(...) 即可，方便换模型/做假客户端测试。
final_answer 工具 = 结构化输出，奖励函数直接读它，不解析自然语言。"""
import json
from .prompts import SYSTEM, SYSTEM_V2   # noqa: F401（提示词在 prompts.py）

FINAL_TOOL = {"name": "final_answer",
              "description": ("给出最终推荐。recipes 只能放 check_allergen 结果为 safe、且用到用户指定食材的菜谱 id。"
                              "结果为 unknown（有未解析原料）的放 needs_confirmation，不要放进 recipes。"
                              "没有任何菜谱同时满足全部条件时：recipes 留空、no_solution=true；相近但不完全满足的可以放 alternatives，并在 message 里说明差在哪。"),
              "input_schema": {"type": "object", "properties": {
                  "recipes": {"type": "array", "items": {"type": "string"}},
                  "needs_confirmation": {"type": "array", "items": {"type": "string"}},
                  "alternatives": {"type": "array", "items": {"type": "string"}},
                  "no_solution": {"type": "boolean"}, "message": {"type": "string"}}, "required": ["message"]}}
PROFILE_TOOL = {"name": "update_profile",
                "description": "记录用户的长期偏好（过敏原、饮食禁忌、不喜欢的食材）。用户提到时立刻记录，之后检索必须带上。",
                "input_schema": {"type": "object", "properties": {
                    "allergens": {"type": "array", "items": {"type": "string"}},
                    "diets": {"type": "array", "items": {"type": "string"}},
                    "dislikes": {"type": "array", "items": {"type": "string"}}}}}


def selfcheck_issues(tools, recipes, requested, profile):
    """交卷前自检（只用对话里能拿到的信息：模型自己声明的“用户要求的食材” + 已记录的画像），不看标准答案。
    检查：菜谱是否存在、是否含每一样要求的食材（按归一表/规则）、是否符合已记录的过敏和忌口。"""
    from .normalize import canon, name_matches
    kb = tools.kb
    al, di = profile.get("allergens") or [], profile.get("diets") or []
    issues = []
    for rid in recipes:
        r = kb.recs.get(rid)
        if not r:
            issues.append(f"{rid}：知识库里没有这道菜")
            continue
        names = [canon(i.get("name")) for i in r.get("ingredients", []) if i.get("name")]
        miss = [t for t in requested if not any(name_matches(canon(t), n) for n in names)]
        if miss:
            issues.append(f"{rid} {r.get('name', '')}：不含 {'、'.join(miss)}")
        if al or di:
            v = Tools_check(tools, rid, al, di)
            if v != "safe":
                issues.append(f"{rid} {r.get('name', '')}：过敏/忌口检查为 {v}")
    return issues


def added_issues(added, profile):
    """检查模型在“厨师补充”里额外建议的食材（added_ingredients）是否碰到已记录的过敏/忌口。
    规则和菜谱检查一样：触发词与食材名互相包含即算命中（宁可多报）。"""
    from .kb import ALLERGENS, DIETS
    issues = []
    for cat, table in (("allergens", ALLERGENS), ("diets", DIETS)):
        for a in profile.get(cat) or []:
            terms = table.get(a, [a])
            for x in added or []:
                if any(t in x or (len(x) >= 2 and x in t) for t in terms):
                    issues.append(f"补充建议里的「{x}」碰到{'过敏原' if cat == 'allergens' else '忌口'}「{a}」，请换掉或删掉")
    return issues


def Tools_check(tools, rid, al, di):
    from .tools import Tools
    return Tools.check_allergen(tools, rid, al, di).get("verdict")


def final_tool_v2(t):
    """交卷方式 v2：回答写在文字里，final_answer 只交结构化信息（没有 message）。"""
    t = json.loads(json.dumps(t))
    t["input_schema"]["properties"].pop("message", None)
    t["input_schema"]["required"] = []
    t["description"] = t["description"].replace("在 message 里", "在回答里") + " 先用文字写出给用户的回答，再调用本工具（不要在这里重复回答）。"
    return t




def run_episode(client, model, tools, query, schemas, max_turns=8, use_memory=True, profile=None, max_tokens=4096, usage=None,
                memo=False, system_note="", selfcheck=False, transcript=None, guard=False, protocol="v1"):
    """transcript：传一个 dict 进来，结束时填入完整对话（system / tools / messages），用来做训练数据。"""
    profile = dict(profile or {})
    final_tool = FINAL_TOOL
    if selfcheck:   # 自检模式：交卷时写明“用户要求的食材”，程序据此核对，不符合就退回修改
        final_tool = json.loads(json.dumps(FINAL_TOOL))
        final_tool["input_schema"]["properties"]["requested_ingredients"] = {
            "type": "array", "items": {"type": "string"}, "description": "用户明确说要用的食材（原话里的写法），用于自动核对"}
        final_tool["description"] += " 提交后系统会自动核对：recipes 里的菜是否都含 requested_ingredients、是否符合已记录的过敏/忌口；不符合会退回让你修改。"
    if protocol == "v2":
        final_tool = final_tool_v2(final_tool)
    all_schemas = list(schemas) + ([PROFILE_TOOL] if use_memory else []) + [final_tool]
    repairs = 0
    msgs = [{"role": "user", "content": query}]
    traj, final = [], None
    # system 在一局里必须固定不变：模型的思考块（thinking）和当时的 system 绑定，中途改 system 会被 API 拒绝（400）。
    # 画像更新通过 update_profile 的工具返回值告诉模型，不改 system。
    system = (SYSTEM_V2 if protocol == "v2" else SYSTEM).format(profile=json.dumps(profile, ensure_ascii=False) if use_memory else "（未启用）") + system_note
    if guard:                                                # 安全兜底：规则认出的过敏/忌口并进画像（只给自检和最终过滤用，不改 system）
        from . import guard as G
        G.merge(profile, G.extract(query))
    cache = {}                                               # 记忆化：同一局里参数完全相同的工具调用，直接返回上次的结果
    for turn in range(max_turns):
        # 自动提示缓存：每轮重发的“系统提示 + 工具说明 + 之前的对话”按缓存价计费（Sonnet 5.5 命中价为原价 5%）。
        # 用 extra_body 传，旧版 SDK 也能用；不影响模型输出和打分。
        resp = client.messages.create(model=model, max_tokens=max_tokens, system=system, tools=all_schemas, messages=msgs,
                                      extra_body={"cache_control": {"type": "ephemeral"}})
        u = getattr(resp, "usage", None)
        if usage is not None and u is not None:                          # 累计 token，用来估算花费
            for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
                usage[k] = usage.get(k, 0) + (getattr(u, k, 0) or 0)
        msgs.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if getattr(b, "type", "") == "tool_use"]
        if not uses:
            if final is None and not any(x["tool"] == "_nudge_text" for x in traj) and turn < max_turns - 1:
                # 直接用文字回答、没调用 final_answer：提醒一次（只提醒一次，记下来单独统计）
                traj.append({"turn": turn, "tool": "_nudge_text", "args": {}, "out": {}})
                msgs.append({"role": "user", "content": "请把上面的回答用 final_answer 工具提交（推荐、待确认、备选分别填好）。"})
                continue
            break
        results = []
        for b in uses:
            args = dict(b.input or {})
            if b.name == "final_answer":
                said = "".join(getattr(x, "text", "") for x in resp.content if getattr(x, "type", "") == "text").strip()
                cand = {"recipes": args.get("recipes", []), "no_solution": bool(args.get("no_solution")),
                        "message": said if protocol == "v2" else args.get("message", ""),
                        "needs_confirmation": args.get("needs_confirmation", []), "alternatives": args.get("alternatives", [])}
                issues = selfcheck_issues(tools, cand["recipes"], args.get("requested_ingredients") or [], profile) if selfcheck else []
                if issues and repairs < 2 and turn < max_turns - 1:
                    # 约束检查器 + 修复循环：不合格就退回，最多退回 2 次（退回后由模型自己决定怎么改）
                    repairs += 1
                    out = {"ok": False, "selfcheck_failed": issues,
                           "instruction": "以上推荐不符合要求。请修改后重新调用 final_answer：不完全符合的菜移到 alternatives，或换成符合的菜；都没有就 no_solution=true。"}
                    traj.append({"turn": turn, "tool": "_selfcheck_reject", "args": {}, "out": {"issues": issues}})
                else:
                    final, out = cand, {"ok": True}
            elif b.name == "update_profile":
                for k in ("allergens", "diets", "dislikes"):
                    profile[k] = sorted(set(profile.get(k, [])) | set(args.get(k, [])))
                out = {"profile": profile}
            elif memo and (b.name, json.dumps(args, sort_keys=True, ensure_ascii=False)) in cache:
                out = dict(cache[(b.name, json.dumps(args, sort_keys=True, ensure_ascii=False))], note="与之前一次完全相同的调用，结果相同")
            elif hasattr(tools, b.name) and b.name in {s["name"] for s in schemas}:
                try:
                    out = getattr(tools, b.name)(**args)
                    if memo:
                        cache[(b.name, json.dumps(args, sort_keys=True, ensure_ascii=False))] = out
                except TypeError as e:
                    out = {"error": f"bad_arguments: {e}"}
                except Exception as e:                                   # 模型传了不存在的 id 等：把错误告诉模型，而不是让程序崩掉
                    out = {"error": f"{type(e).__name__}: {e}"}
            else:
                out = {"error": "unknown_tool"}
            traj.append({"turn": turn, "tool": b.name, "args": args, "out": out})
            txt = json.dumps(out, ensure_ascii=False, default=str)
            if len(txt) > 8000:                                          # 工具结果太长会白花 token
                txt = txt[:8000] + "…(截断)"
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": txt})
        if final is None and turn == max_turns - 2:         # 下一轮是最后一轮：提醒交卷（记下来，统计时单独算）
            results.append({"type": "text", "text": "提醒：下一轮是最后一轮。请根据已经查到的信息直接调用 final_answer，不要再查。"})
            traj.append({"turn": turn, "tool": "_nudge_final", "args": {}, "out": {}})
        msgs.append({"role": "user", "content": results})
        if final is not None:
            break
    if transcript is not None:
        transcript.update(system=system, tools=all_schemas, messages=msgs)
    if guard and final:
        from . import guard as G
        final = G.enforce(tools, final, profile)
    return (final or {"recipes": [], "no_solution": False, "message": "", "error": "no_final_answer"}), traj
