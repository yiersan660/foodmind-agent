"""第二阶段造数据的公用部分：价格、分项记账（预算上限）、加载知识库、调用 API 的重试、取结构化输出。"""
import json, os, threading, time
from pathlib import Path

GEN = Path("data/gen")
HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"
# 美元 / 百万 token：(输入, 5 分钟缓存写入, 缓存命中, 输出)。来源：platform.claude.com/docs/en/about-claude/pricing（2026-11）
PRICE = {HAIKU: (0.10, 0.125, 0.01, 0.50), SONNET: (2.0, 2.50, 0.10, 10.0)}
BATCH_DISCOUNT = 0.5
# 预算分项（美元）。试跑时按 --budget 等比例缩小。
BUDGET = {"haiku_gen": 10.5, "sonnet_user": 3.0, "haiku_judge": 2.0, "sonnet_judge": 3.0, "eval_users": 1.5}


def cost(model, u, batch=False):
    """一次调用的花费。u：SDK 的 usage 对象或 dict。"""
    p = PRICE.get(model)
    if not p or u is None:
        return 0.0
    g = (lambda k: (u.get(k) if isinstance(u, dict) else getattr(u, k, 0)) or 0)
    c = (g("input_tokens") * p[0] + g("cache_creation_input_tokens") * p[1] + g("cache_read_input_tokens") * p[2]
         + g("output_tokens") * p[3]) / 1e6
    return c * (BATCH_DISCOUNT if batch else 1.0)


class BudgetExceeded(Exception):
    pass


class Ledger:
    """分项记账：每次调用后记一笔；某一项花到上限，这一项就停（其它项不受影响）。存在 data/gen/ledger.json，重跑接着算。"""

    def __init__(self, path=GEN / "ledger.json", scale=1.0, override=None):
        self.path, self.lock = Path(path), threading.Lock()
        self.limit = {k: v * scale for k, v in BUDGET.items()}
        self.limit.update(override or {})
        caps = self.path.with_name("caps.json")                     # 这一批单独定的上限（救数据、补跑时由 finish.py 写）
        if caps.exists():
            self.limit.update(json.loads(caps.read_text(encoding="utf-8")))
        self.spent = {k: 0.0 for k in BUDGET}
        self.calls = {k: 0 for k in BUDGET}
        if self.path.exists():
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.spent.update(d.get("spent", {}))
            self.calls.update(d.get("calls", {}))

    def check(self, bucket):
        if self.spent[bucket] >= self.limit[bucket]:
            raise BudgetExceeded(f"{bucket} 花到上限 ${self.limit[bucket]:.2f}")

    def add(self, bucket, dollars):
        with self.lock:
            self.spent[bucket] += dollars
            self.calls[bucket] += 1
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"spent": self.spent, "calls": self.calls, "limit": self.limit}, ensure_ascii=False, indent=1),
                           encoding="utf-8")
            tmp.replace(self.path)

    def left(self, bucket):
        return self.limit[bucket] - self.spent[bucket]

    def summary(self):
        rows = [f"| {k} | ${self.spent[k]:.3f} | ${self.limit[k]:.2f} | {self.calls[k]} |" for k in BUDGET]
        return "| 分项 | 已花 | 上限 | 调用次数 |\n|---|---|---|---|\n" + "\n".join(rows) + \
            f"\n| 合计 | ${sum(self.spent.values()):.3f} | ${sum(self.limit.values()):.2f} | |"


class MeteredClient:
    """包一层 Anthropic 客户端：每次 messages.create 自动记账、出错重试；花到上限就抛 BudgetExceeded。
    ChatSession 用它就和用原客户端一样（client.messages.create）。"""

    def __init__(self, raw, ledger, bucket):
        self.raw, self.ledger, self.bucket = raw, ledger, bucket
        self.messages = self

    def create(self, **kw):
        self.ledger.check(self.bucket)
        for attempt in range(4):
            try:
                resp = self.raw.messages.create(**kw)
                break
            except Exception as e:                       # noqa：限流 / 网络抖动：等一会儿再试（SDK 自己也会重试）
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
                last = e  # noqa: F841
        self.ledger.add(self.bucket, cost(kw.get("model"), getattr(resp, "usage", None)))
        return resp


def anthropic_client():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("没有设置 ANTHROPIC_API_KEY：在 PowerShell 里先运行 $env:ANTHROPIC_API_KEY=\"你的key\"")
    return anthropic.Anthropic(max_retries=5)


NO_FORCED = {SONNET}          # Sonnet 5.5 不支持 tool_choice=tool/any（会报 400）：改成 auto + 说明“必须调用”


def tool_choice_for(model, tool_name):
    return {"type": "auto"} if model in NO_FORCED else {"type": "tool", "name": tool_name}


def must_call(model, system, tool_name):
    return system + (f"\n\n（必须调用 {tool_name} 工具提交结果，不要只写文字。）" if model in NO_FORCED else "")


def tool_input(content, tool_name):
    """从回复里取出工具参数；没调用工具时，试着从文字里找 JSON。"""
    for b in content or []:
        if getattr(b, "type", "") == "tool_use" and getattr(b, "name", "") == tool_name:
            return dict(b.input or {})
    import re
    txt = "".join(getattr(b, "text", "") for b in content or [] if getattr(b, "type", "") == "text")
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {}


def forced_tool(raw_client, model, system, user, tool, ledger, bucket, max_tokens=1500, batch=False):
    """让模型调用一次指定工具，返回它的参数（dict）。用来拿结构化输出（模拟用户的话 + 标签、评审分数）。"""
    ledger.check(bucket)
    msgs = [{"role": "user", "content": user}]
    for k in range(2):
        kw = dict(model=model, max_tokens=max_tokens, system=must_call(model, system, tool["name"]), tools=[tool],
                  tool_choice=tool_choice_for(model, tool["name"]), messages=msgs)
        for attempt in range(4):
            try:
                resp = raw_client.messages.create(**kw)
                break
            except Exception as e:
                if "tool_choice" in str(e) and model not in NO_FORCED:       # 这个模型不支持强制调用：以后都改用 auto
                    NO_FORCED.add(model)
                    kw.update(system=must_call(model, system, tool["name"]), tool_choice={"type": "auto"})
                    continue
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        ledger.add(bucket, cost(model, getattr(resp, "usage", None), batch))
        out = tool_input(resp.content, tool["name"])
        if out:
            return out
        msgs = msgs + [{"role": "assistant", "content": resp.content},
                       {"role": "user", "content": f"请调用 {tool['name']} 工具提交。"}]
    return {}


_TOOLS, _KB = None, None
_LOCK = threading.Lock()


def load_kb():
    """知识库（原知识库 + 精选整合版，审核为“否”的不要）。只读一次。"""
    global _KB
    with _LOCK:
        if _KB is None:
            from .. import tasks2
            _KB = tasks2.load_full_kb()
        return _KB


def load_tools(dense=True):
    """和网页同一套工具；检索引擎和网页一样（装了向量模型就用）。"""
    global _TOOLS
    kb = load_kb()
    with _LOCK:
        if _TOOLS is None:
            from .. import tools as TL
            _TOOLS = TL.ToolsV3(kb, use_dense=dense)
            _TOOLS.no_limit_safe = True                  # 没有过敏忌口时不报“未解析原料”（和网页一致）
            _ = _TOOLS.engine
        return _TOOLS


def clip(x, n):
    """转成文字，超过 n 个字就截断加“…”。"""
    x = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)
    return x if len(x) <= n else x[:n] + "…"


def compact_out(out, n=3000):
    """存档用：工具结果太长时只留关键字段（id、菜名、判断、结果列表）。评审和报告够用；训练用的是完整的 messages。"""
    s = json.dumps(out, ensure_ascii=False, default=str)
    if len(s) <= n or not isinstance(out, dict):
        return out
    keep = {k: out[k] for k in ("id", "name", "level", "total", "verdict", "understood_query") if k in out}
    for k in ("recipes", "results"):
        if isinstance(out.get(k), list):
            keep[k] = [{kk: r.get(kk) for kk in ("id", "name", "verdict")} for r in out[k] if isinstance(r, dict)][:10]
    for k in ("ingredients", "steps"):
        if k in out:
            keep[k] = json.dumps(out[k], ensure_ascii=False)[:1500]
    return keep


def append_jsonl(path, obj, lock=threading.Lock()):
    with lock:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")


def unique_ids(path):
    """对话存档里同一个编号出现两次（中途按 Ctrl+C 再重跑时，正在跑的那棵树可能被两次运行各存一份）：
    后出现的改个编号（t119-0 → t119r1-0），文件原地改好。返回改了几条。"""
    p = Path(path)
    if not p.exists():
        return 0
    rows, seen, n = read_jsonl(p), set(), 0
    for c in rows:
        if c.get("id") in seen:
            n += 1
            c["tree"] = f"{c['tree']}r{n}"
            c["id"] = f"t{c['tree']}-{c.get('branch', 0)}"
        seen.add(c.get("id"))
    if n:
        tmp = p.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(c, ensure_ascii=False, default=str) + "\n" for c in rows), encoding="utf-8")
        tmp.replace(p)
        print(f"  对话存档里有 {n} 个重复编号，已改名")
    return n


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for l in open(p, encoding="utf-8"):
        l = l.strip()
        if l:
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:                  # 写到一半被打断的最后一行：跳过
                pass
    return out
