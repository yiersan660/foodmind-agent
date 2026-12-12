"""本地模型适配器：让本地的 Qwen（transformers）“冒充” Anthropic 客户端。
评测循环（loop.run_episode）、聊天（chat.ChatSession）只认 client.messages.create(...)，
所以只要把输入翻译成 Qwen 的格式、把输出翻译回 Anthropic 的格式，现有代码一行不改就能评测本地模型，
训练前后、Claude 和本地模型用的是同一批题、同一个打分器——比较才公平。

翻译规则（Anthropic → Qwen2.5 的聊天模板）：
- system → {"role": "system"}
- assistant 的 tool_use 块 → assistant 消息的 tool_calls（模板会渲染成 <tool_call>{...}</tool_call>）
- user 里的 tool_result 块 → 一条条 {"role": "tool"} 消息；user 里的文字 → {"role": "user"}
- 工具说明 input_schema → OpenAI 风格的 {"type": "function", "function": {..., "parameters": ...}}
模型输出里的 <tool_call>{"name":..., "arguments":...}</tool_call> 解析回 tool_use 块；其余文字是 text 块。
JSON 写坏了的工具调用当作普通文字（模型自己的错，打分时自然体现）。

用法：模型名写成  local:<基座模型目录>  或  local:<基座模型目录>@<LoRA 目录>
  python -m agent.run_llm_eval data\\processed\\kb_merged.jsonl --model local:D:/models/Qwen2.5-0.5B-Instruct --tools v2 --n 20"""
import json, os, re, threading, time, uuid
from types import SimpleNamespace as NS

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


class Blocks(list):
    """模型输出解析出的内容块；.raw 保留模型生成的原文。
    原因：把 tool_use 再按模板渲染回去，JSON 的空格/键顺序可能和模型当时写的不一样；
    下一轮提示词、以及强化学习算概率时，都要用模型“真正写出来的那串字”，否则算的是另一段文字的概率。
    truncated：写到字数上限被截断（vLLM 的 finish_reason == "length"）；prompt_cut：提示词太长、中间被删掉了一段（DPO 配对时都不用）。"""
    raw = None
    truncated = False
    prompt_cut = False


def _get(b, k, default=None):
    return b.get(k, default) if isinstance(b, dict) else getattr(b, k, default)


def to_hf_tools(schemas):
    return [{"type": "function", "function": {"name": s["name"], "description": s.get("description", ""),
                                              "parameters": s.get("input_schema", {"type": "object", "properties": {}})}}
            for s in schemas or []]


def to_hf_messages(system, messages):
    """Anthropic 格式的 system + messages → transformers 聊天模板用的消息列表。"""
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        c = m["content"]
        if isinstance(c, str):
            out.append({"role": m["role"], "content": c})
            continue
        if m["role"] == "assistant" and getattr(c, "raw", None) is not None:
            out.append({"role": "assistant", "content": c.raw})
            continue
        if m["role"] == "assistant":
            text = "".join(_get(b, "text", "") for b in c if _get(b, "type") == "text")
            calls = [{"type": "function", "function": {"name": _get(b, "name"), "arguments": _get(b, "input") or {}}}
                     for b in c if _get(b, "type") == "tool_use"]
            msg = {"role": "assistant", "content": text}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            texts = []
            for b in c:
                if _get(b, "type") == "tool_result":
                    cont = _get(b, "content", "")
                    if isinstance(cont, list):
                        cont = "".join(_get(x, "text", "") for x in cont)
                    out.append({"role": "tool", "content": str(cont)})
                elif _get(b, "type") == "text":
                    texts.append(_get(b, "text", ""))
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


def parse_output(text):
    """模型生成的文字 → Anthropic 风格的 content 块列表。"""
    blocks, last = [], 0
    for mt in TOOL_CALL_RE.finditer(text):
        try:
            obj = json.loads(mt.group(1))
            name, args = obj["name"], obj.get("arguments", {})
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError
        except Exception:
            continue                                             # 写坏的调用：留在文字里
        pre = text[last:mt.start()].strip()
        if pre:
            blocks.append(NS(type="text", text=pre))
        blocks.append(NS(type="tool_use", id=f"call_{uuid.uuid4().hex[:12]}", name=name, input=args))
        last = mt.end()
    rest = text[last:].strip()
    if rest:
        blocks.append(NS(type="text", text=rest))
    out = Blocks(blocks or [NS(type="text", text="")])
    out.raw = text
    return out


def _repair_call(body):
    """写到一半被截断的工具调用：试着补上结尾的引号和括号，能解析出来就算救回来了。"""
    for tail in ("", "}", "}}", '"}}', '"]}}', ']}}', '"}]}}', '"}}}'):
        try:
            obj = json.loads(body + tail)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                if isinstance(args, str):
                    args = json.loads(args)
                if isinstance(args, dict):
                    return obj["name"], args
        except Exception:
            pass
    if '"final_answer"' in body:                                 # 交卷写坏了：至少把 message 抢救出来
        from .chat import partial_message
        i = body.find('"arguments"')
        msg = partial_message(body[body.find("{", i):] if i >= 0 else body)
        if msg and len(msg.strip()) >= 2:
            return "final_answer", {"message": msg, "recipes": []}
    return None


def parse_output_robust(text):
    """聊天前端用的解析：比 parse_output 多两条保护（评测仍用 parse_output，保证分数可比）：
    1. 写坏 / 被截断的 <tool_call>：先尝试修补；修不好就从文字里删掉，绝不把原始代码显示给用户（.broken = True）
    2. 其余和 parse_output 一样"""
    out = parse_output(text)
    blocks, broken = list(out), False
    new = []
    for b in blocks:
        if b.type != "text" or "<tool_call>" not in b.text:
            new.append(b)
            continue
        pieces = b.text.split("<tool_call>")
        pre = pieces[0].strip()
        if pre:
            new.append(NS(type="text", text=pre))
        for body in pieces[1:]:
            body = body.split("</tool_call>")[0].strip()
            fixed = _repair_call(body)
            if fixed:
                new.append(NS(type="tool_use", id=f"call_{uuid.uuid4().hex[:12]}", name=fixed[0], input=fixed[1]))
            else:
                broken = True
    res = Blocks(new or [NS(type="text", text="")])
    res.raw, res.broken = text, broken
    return res


def _loop_tail(text, min_len=8, times=3):
    """复写检测：最后几行里，同一行（≥8 个字）连续出现 3 次 → 返回第一次出现之后应截断的位置，否则 None。"""
    norm = text.replace("\\n", "\n")                          # 回答写在交卷 JSON 里时，换行是转义的“\\n”两个字符
    lines = norm.split("\n")
    if len(lines) < times + 1:
        return None
    last = [ln.strip() for ln in lines[-(times + 1):-1]]          # 最后一行可能还没写完，不算
    if len(last[-1]) >= min_len and all(x == last[-1] for x in last):
        first = text.find(last[-1])                              # 在原文里找第一次出现的位置（这一行本身不含换行）
        return first + len(last[-1]) if first >= 0 else None
    return None


class _Messages:
    """让本地 / 云端客户端长得像 Anthropic 客户端（client.messages.create）。
    只有支持逐字输出的客户端（owner.streams=True：本机 transformers、llama.cpp）才接收 on_text / should_stop；
    vLLM 客户端（评测用）不接收，保持原来的调用方式。"""
    def __init__(self, owner):
        self.o = owner
        self.supports_on_text = bool(getattr(owner, "streams", False))   # ChatSession 看到这个标记，才把逐字回调传进来

    def create(self, model=None, max_tokens=1024, system=None, tools=None, messages=(), on_text=None, should_stop=None, **_):
        if self.supports_on_text:
            return self.o.generate(system, tools, messages, max_tokens, on_text=on_text, should_stop=should_stop)
        return self.o.generate(system, tools, messages, max_tokens)


class LocalClient:
    """spec：'local:<基座目录>' 或 'local:<基座目录>@<LoRA目录>'。一张显卡一次只跑一个生成（加锁），评测请用 --workers 1。
    robust=True（聊天前端用）：复写检测、写坏的工具调用修补、显存不够自动缩短重试、对话太长按整轮删旧的。
    评测保持 robust=False，和以前的分数可比。"""

    streams = True

    def __init__(self, spec, max_new_tokens=1024, temperature=0.0, max_context=12000, robust=False):
        t0 = time.time()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        path = spec.split(":", 1)[1] if spec.startswith("local:") else spec
        base, _, adapter = path.partition("@")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(base)
        try:                                                   # transformers 5 把 torch_dtype 改名为 dtype
            self.model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16, device_map="cuda")
        except TypeError:
            self.model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.bfloat16, device_map="cuda")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.max_new, self.temp, self.max_ctx, self.robust = max_new_tokens, temperature, max_context, robust
        self.lock = threading.Lock()
        self.messages = _Messages(self)
        self.load_secs = time.time() - t0
        print(f"[本地模型] 载入完成：{self.load_secs:.1f} 秒（{path}）", flush=True)

    def render(self, system, tools, messages):
        from .train_sft import render                          # 和训练时同一个渲染函数（Qwen3 会关掉思考模式）
        return render(self.tok, to_hf_messages(system, messages), to_hf_tools(tools), add_generation_prompt=True)

    def _encode(self, system, tools, messages, max_ctx):
        """渲染并编码。robust：太长时按“整轮”删最早的对话（保留系统说明和最新一轮），而不是从中间硬切。"""
        msgs = list(messages)
        ids = self.tok(self.render(system, tools, msgs), return_tensors="pt").input_ids
        if self.robust:
            # 每一轮从“带文字的用户消息”开始（它可能还捎带着上一轮交卷的工具结果）；只有工具结果的是轮中间的消息
            starts = [i for i, m in enumerate(msgs) if m["role"] == "user" and (isinstance(m["content"], str) or
                      any(_get(b, "type") == "text" for b in m["content"]))]
            while ids.shape[1] > max_ctx and len(starts) > 1:
                cut = starts[1]                                  # 删掉最早的一整轮（从第一句用户发言到第二句之前）
                msgs = msgs[cut:]
                if msgs and msgs[0]["role"] == "user" and not isinstance(msgs[0]["content"], str):
                    msgs[0] = dict(msgs[0], content=[b for b in msgs[0]["content"] if _get(b, "type") != "tool_result"])
                starts = [s - cut for s in starts[1:]]
                ids = self.tok(self.render(system, tools, msgs), return_tensors="pt").input_ids
        if ids.shape[1] > max_ctx:                               # 还是太长：保留开头（系统提示+工具说明）和结尾（最新的对话）
            ids = self.torch.cat([ids[:, :2000], ids[:, -(max_ctx - 2000):]], dim=1)
        return ids

    def generate(self, system, tools, messages, max_tokens, on_text=None, should_stop=None):
        try:
            return self._generate(system, tools, messages, max_tokens, self.max_ctx, on_text, should_stop)
        except Exception as e:
            if not (self.robust and "out of memory" in str(e).lower()):
                raise
            print("[本地模型] 显存不够：清理显存，用更短的对话重试一次", flush=True)
            self.torch.cuda.empty_cache()
            r = self._generate(system, tools, messages, max_tokens, max(3000, self.max_ctx // 2), on_text, should_stop)
            r.events = getattr(r, "events", []) + ["oom_retry"]
            return r

    def _generate(self, system, tools, messages, max_tokens, max_ctx, on_text, should_stop):
        ids = self._encode(system, tools, messages, max_ctx).to(self.model.device)
        kw = dict(max_new_tokens=min(max_tokens, self.max_new), pad_token_id=self.tok.eos_token_id)
        kw.update(do_sample=True, temperature=self.temp, top_p=0.95) if self.temp > 0 else kw.update(do_sample=False)
        # 每生成一个字被调用一次的“监视器”（StoppingCriteria）：
        #   记下第一个字的时间（区分读提示和逐字生成的耗时）；每 8 个字检查一次：复写了就叫停、用户点了停止就叫停、
        #   把已经写出来的回答文字回调给前端（逐字显示）
        from transformers import StoppingCriteria, StoppingCriteriaList
        tok, robust, torch_ = self.tok, self.robust, self.torch
        mark, n0 = {"loop": None, "stopped": False}, ids.shape[1]

        class _Monitor(StoppingCriteria):
            def __call__(self, input_ids, scores, **k):
                mark.setdefault("first", time.time())
                stop = False
                n = input_ids.shape[1] - n0
                if n % 8 == 0 and (robust or on_text or should_stop):
                    text = tok.decode(input_ids[0, n0:], skip_special_tokens=True)
                    if robust and _loop_tail(text) is not None:
                        mark["loop"], stop = _loop_tail(text), True
                    if should_stop and should_stop():
                        mark["stopped"], stop = True, True
                    if on_text and not stop:
                        vis = text.split("<tool_call>")[0].strip()
                        if not vis and '"final_answer"' in text:     # 回答写在交卷的 message 里
                            from .chat import partial_message
                            j = text.find('"arguments"')
                            vis = partial_message(text[text.find("{", j):]) if j >= 0 else ""
                        if vis:
                            on_text(vis)
                return torch_.full((input_ids.shape[0],), stop, dtype=torch_.bool, device=input_ids.device)

        kw["stopping_criteria"] = StoppingCriteriaList([_Monitor()])
        with self.lock, self.torch.no_grad():
            if self.model.device.type == "cuda":
                self.torch.cuda.synchronize()
            t0 = time.time()
            out = self.model.generate(ids, **kw)
            t1 = time.time()
        if robust and self.model.device.type == "cuda":
            self.torch.cuda.empty_cache()                        # 笔记本显存小：每次生成完把缓存还回去
        gen = out[0, ids.shape[1]:]
        text = self.tok.decode(gen, skip_special_tokens=True)
        events = []
        if mark["loop"] is not None:
            text, events = text[:mark["loop"]], ["degenerate"]   # 复写：只保留第一次出现的那一行
        if mark["stopped"]:
            events.append("stopped")
        n_in, n_out = int(ids.shape[1]), int(gen.shape[0])
        pre = mark.get("first", t1) - t0
        dec = t1 - mark.get("first", t1)
        timing = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "in_tok": n_in, "out_tok": n_out, "prefill_s": round(pre, 2),
                  "decode_s": round(dec, 2), "decode_tok_s": round(n_out / dec, 1) if dec > 0 else None,
                  "prefill_tok_s": round(n_in / pre, 0) if pre > 0 else None, "events": events}
        print(f"[本地模型] 读 {n_in} 字元 {pre:.1f} 秒 + 写 {n_out} 字元 {dec:.1f} 秒"
              f"（{timing['decode_tok_s']} 字元/秒）" + (f" {events}" if events else ""), flush=True)
        try:
            os.makedirs("data", exist_ok=True)
            with open("data/timing.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(timing, ensure_ascii=False) + "\n")
        except OSError:
            pass
        content = parse_output_robust(text) if robust else parse_output(text)
        if robust and getattr(content, "broken", False):
            events.append("broken_call")
        r = NS(content=content, usage=NS(input_tokens=n_in, output_tokens=n_out, cache_read_input_tokens=0,
                                         cache_creation_input_tokens=0), raw_text=text, timing=timing)
        r.events = events
        return r


class LlamaCppClient:
    """本机 llama.cpp 服务（llama-server，可以只用 Intel 集显 / CPU，不碰 NVIDIA 显卡）。
    spec：'llamacpp:<分词器目录>@<服务地址>'，例如 llamacpp:D:/models/foodmind-sft@http://127.0.0.1:8080
    - 提示词由本地分词器的聊天模板渲染（和训练时完全一致），服务只负责生成
    - cache_prompt：服务记住上一次读过的内容，下一次只读新增的部分（一轮里调好几次模型时省很多时间）
    - 流式：边生成边回调 on_text（逐字显示）；复写检测、用户点停止 → 断开连接，服务端随即停下
    - 发给服务的是字元编号（不是文字）：服务不再自己重新分词，和训练、评测时切出来的字元一模一样
    - 长度规则和评测（VLLMClient）一样：输入最多 15000，输出最多 2048，输入 + 输出不超过服务的上下文上限
      （启动时问服务 /props 的 n_ctx，问不到按 16384），放不下时输出上限自动缩小
    robust=True（网页）：保护措施（写坏的工具调用修补、对话太长先按整轮删旧的）和 LocalClient(robust=True) 一样；
    robust=False（评测）：和 VLLMClient 完全同一套规则（太长只保留开头和结尾），分数可比。"""

    streams = True

    def __init__(self, spec, max_new_tokens=2048, temperature=0.0, max_context=15000, robust=True, timeout=300, model_len=None):
        from transformers import AutoTokenizer
        body = spec.split(":", 1)[1] if spec.startswith("llamacpp:") else spec
        tok_dir, _, url = body.partition("@")
        self.tok = AutoTokenizer.from_pretrained(tok_dir)
        self.url = (url or "http://127.0.0.1:8080").rstrip("/")
        self.max_new, self.temp, self.max_ctx, self.robust, self.timeout = max_new_tokens, temperature, max_context, robust, timeout
        self.model_len = model_len                               # None = 第一次生成前问服务
        self.lock = threading.Lock()
        self.messages = _Messages(self)
        self.load_secs = 0.0

    def render(self, system, tools, messages):
        from .train_sft import render
        return render(self.tok, to_hf_messages(system, messages), to_hf_tools(tools), add_generation_prompt=True)

    def ctx_len(self):
        """服务的上下文上限（llama-server -c）：问 /props，问不到按 16384（start_local.ps1 的设置）。"""
        if self.model_len is None:
            import urllib.request
            try:
                with urllib.request.urlopen(self.url + "/props", timeout=5) as r:
                    j = json.loads(r.read())
                self.model_len = int((j.get("default_generation_settings") or {}).get("n_ctx") or j.get("n_ctx") or 16384)
            except Exception:
                return 16384                                     # 这次问不到：先按 16384，下次再问
        return self.model_len

    def _ids(self, prompt):
        return self.tok(prompt).input_ids                        # 和 VLLMClient 同一种切法

    def _prompt(self, system, tools, messages):
        """返回 (字元编号, 是否删过内容)。太长时：网页（robust）先按“整轮”删最早的对话（和 LocalClient 一样）；
        最后还太长就只保留开头 2000 和结尾（和 VLLMClient 一样）。"""
        msgs = list(messages)
        ids = self._ids(self.render(system, tools, msgs))
        cut = False
        starts = [i for i, m in enumerate(msgs) if m["role"] == "user" and (isinstance(m["content"], str) or
                  any(_get(b, "type") == "text" for b in m["content"]))]
        while self.robust and len(ids) > self.max_ctx and len(starts) > 1:
            k = starts[1]
            msgs = msgs[k:]
            if msgs and msgs[0]["role"] == "user" and not isinstance(msgs[0]["content"], str):
                msgs[0] = dict(msgs[0], content=[b for b in msgs[0]["content"] if _get(b, "type") != "tool_result"])
            starts = [x - k for x in starts[1:]]
            ids = self._ids(self.render(system, tools, msgs))
            cut = True
        if len(ids) > self.max_ctx:                              # 还是太长：保留开头（系统说明 + 工具说明）和结尾（最新的对话）
            ids = ids[:2000] + ids[-(self.max_ctx - 2000):]
            cut = True
        return ids, cut

    def _post(self, body, stream):
        import urllib.request, urllib.error
        req = urllib.request.Request(self.url + "/completion", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.URLError as e:
            raise RuntimeError(f"连不上本机的 llama.cpp 服务（{self.url}）：先运行 start_local.ps1 启动它。原因：{e}") from None

    def warmup(self, system, tools):
        """预热：把系统说明和工具说明先读一遍存在服务里，第一次提问就不用再读这几千字。"""
        ids = self._ids(self.render(system, tools, []))
        t0 = time.time()
        with self.lock, self._post({"prompt": ids, "n_predict": 1, "cache_prompt": True}, False) as r:   # 只生成 1 个字：目的是让它读一遍
            r.read()
        print(f"[本地模型] 预热完成：{time.time() - t0:.1f} 秒", flush=True)

    def generate(self, system, tools, messages, max_tokens, on_text=None, should_stop=None):
        ids, prompt_cut = self._prompt(system, tools, messages)
        n_in = len(ids)
        out_cap = max(16, min(max_tokens, self.max_new, self.ctx_len() - n_in - 8))   # 输入 + 输出不超过服务上限
        body = {"prompt": ids, "n_predict": out_cap, "temperature": self.temp, "top_p": 1.0 if not self.temp else 0.95,
                "stop": ["<|im_end|>", "<|endoftext|>"], "cache_prompt": True, "stream": True}
        text, events, timings, t0 = "", [], {}, time.time()
        first, k, limit = None, 0, False
        with self.lock:
            r = self._post(body, True)
            try:
                for raw in r:                                    # 服务端推送：每行 “data: {…}”
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    piece = ev.get("content") or ""
                    if piece and first is None:
                        first = time.time()
                    text += piece
                    timings = ev.get("timings") or timings
                    if ev.get("stop"):
                        limit = bool(ev.get("stopped_limit") or ev.get("stop_type") == "limit")   # 写到上限被截断
                        break
                    k += 1
                    if k % 4:
                        continue
                    if self.robust and _loop_tail(text) is not None:
                        text, events = text[:_loop_tail(text)], events + ["degenerate"]
                        break
                    if should_stop and should_stop():
                        events.append("stopped")
                        break
                    if on_text:
                        vis = text.split("<tool_call>")[0].strip()
                        if not vis and '"final_answer"' in text:
                            from .chat import partial_message
                            j = text.find('"arguments"')
                            vis = partial_message(text[text.find("{", j):]) if j >= 0 else ""
                        if vis:
                            on_text(vis)
            finally:
                r.close()                                        # 提前断开 = 让服务停止生成（复写 / 停止时）
        t1 = time.time()
        pre = (timings.get("prompt_ms") or ((first or t1) - t0) * 1000) / 1000
        dec = (timings.get("predicted_ms") or (t1 - (first or t1)) * 1000) / 1000
        n_out = int(timings.get("predicted_n") or len(self.tok(text).input_ids))
        n_read = int(timings.get("prompt_n") or n_in)            # 实际新读的字元（其余是复用的缓存）
        n_cache = timings.get("cache_n")                         # 新版服务会直接报告复用了多少；没有就按本地分词器估算
        timing = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "in_tok": n_in, "read_tok": n_read, "cached_tok": int(n_cache) if n_cache is not None else max(0, n_in - n_read),
                  "out_tok": n_out, "prefill_s": round(pre, 2), "decode_s": round(dec, 2),
                  "decode_tok_s": round(n_out / dec, 1) if dec > 0 else None, "prefill_tok_s": round(n_read / pre, 0) if pre > 0 else None,
                  "events": events, "backend": "llama.cpp"}
        print(f"[本地模型] 读 {n_read} 字元（复用 {timing['cached_tok']}）{pre:.1f} 秒 + 写 {n_out} 字元 {dec:.1f} 秒"
              f"（{timing['decode_tok_s']} 字元/秒）" + (f" {events}" if events else ""), flush=True)
        try:
            os.makedirs("data", exist_ok=True)
            with open("data/timing.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(timing, ensure_ascii=False) + "\n")
        except OSError:
            pass
        content = parse_output_robust(text) if self.robust else parse_output(text)
        if self.robust and getattr(content, "broken", False):
            events.append("broken_call")
        try:
            content.truncated, content.prompt_cut = limit, prompt_cut      # 和 VLLMClient 一样记下来（评测记录里用）
        except AttributeError:
            pass
        res = NS(content=content, raw_text=text, timing=timing,
                 usage=NS(input_tokens=n_in, output_tokens=n_out, cache_read_input_tokens=timing["cached_tok"], cache_creation_input_tokens=0))
        res.events = events
        return res


def model_tag(spec):
    """结果文件名用的短名字：local:D:/models/Qwen2.5-0.5B-Instruct@D:/ckpt/sft1 → local-Qwen2.5-0.5B-Instruct+sft1"""
    if spec.startswith(("vllm:", "fake:")):
        return spec.replace(":", "-", 1)
    if spec.startswith("llamacpp:"):                             # llamacpp:D:/models/foodmind-sft@http://… → llamacpp-foodmind-sft
        return "llamacpp-" + re.split(r"[\\/]", spec[9:].split("@")[0].rstrip("\\/"))[-1]
    if not spec.startswith("local:"):
        return spec
    base, _, ad = spec[6:].partition("@")
    name = lambda p: re.split(r"[\\/]", p.rstrip("\\/"))[-1]
    return "local-" + name(base) + (f"+{name(ad)}" if ad else "")


class VLLMClient:
    """云端用：vLLM 的 OpenAI 兼容服务（vllm serve …）。比 transformers 逐条生成快 10 倍以上，而且能同时跑很多题（自动拼批）。
    spec：'vllm:<服务里的模型名>'，例如 vllm:base（原模型）、vllm:sft（挂在服务上的 LoRA）。
    提示词仍由本地分词器的聊天模板渲染（和训练时完全一致），服务只负责生成。"""

    def __init__(self, spec, tokenizer, url="http://127.0.0.1:8000", max_new_tokens=1024, temperature=0.0, max_context=15000, model_len=None):
        """model_len：推理服务的上下文上限（vllm serve --max-model-len）。给了就保证 输入 + 输出 不超过它（输出上限按剩余空间缩）；
        不给 = 和以前一样（第一阶段的评测靠它复现）。"""
        from transformers import AutoTokenizer
        self.name = spec.split(":", 1)[1]
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        self.url, self.max_new, self.temp, self.max_ctx = url.rstrip("/"), max_new_tokens, temperature, max_context
        self.model_len = model_len
        self.seed_salt = None             # 采样（温度 > 0）时：每次请求的随机种子 = 提示词 + 这个值算出来的（同一道题、同一遍，种子一样）
        self.messages = _Messages(self)

    def render(self, system, tools, messages):
        from .train_sft import render                          # 和训练时同一个渲染函数（Qwen3 会关掉思考模式）
        return render(self.tok, to_hf_messages(system, messages), to_hf_tools(tools), add_generation_prompt=True)

    def generate(self, system, tools, messages, max_tokens, temperature=None, n=1):
        import urllib.request
        prompt = self.render(system, tools, messages)
        ids = self.tok(prompt).input_ids
        cut = len(ids) > self.max_ctx
        if cut:                                                  # 太长：保留开头和结尾
            ids = ids[:2000] + ids[-(self.max_ctx - 2000):]
            prompt = self.tok.decode(ids)
        out_cap = min(max_tokens, self.max_new)
        if self.model_len:
            out_cap = max(16, min(out_cap, self.model_len - len(ids) - 8))
        body = {"model": self.name, "prompt": prompt, "max_tokens": out_cap, "n": n,
                "temperature": self.temp if temperature is None else temperature, "top_p": 0.95 if (temperature or self.temp) else 1.0,
                "stop": ["<|im_end|>", "<|endoftext|>"], "skip_special_tokens": True}
        temp = self.temp if temperature is None else temperature
        if temp and self.seed_salt is not None:
            import hashlib
            body["seed"] = int(hashlib.md5((prompt + f"#{self.seed_salt}").encode()).hexdigest(), 16) % (2 ** 31)
        req = urllib.request.Request(self.url + "/v1/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        for attempt in range(2):                                 # 120 秒没回来：重试一次（可能只是排队久），再不行就报错（这道题记 0 分）
            try:
                with urllib.request.urlopen(req, timeout=int(os.environ.get("VLLM_TIMEOUT", 120))) as r:
                    out = json.loads(r.read())
                break
            except Exception as e:                               # 读超时是 TimeoutError；连接阶段超时被包成 URLError
                if attempt or "timed out" not in str(e):
                    raise
        u = out.get("usage") or {}
        res = []
        for ch in out["choices"]:
            blocks = parse_output(ch["text"])
            blocks.truncated, blocks.prompt_cut = ch.get("finish_reason") == "length", cut
            res.append(NS(content=blocks, raw_text=ch["text"],
                          usage=NS(input_tokens=u.get("prompt_tokens", len(ids)), output_tokens=u.get("completion_tokens", 0),
                                   cache_read_input_tokens=0, cache_creation_input_tokens=0)))
        return res[0] if n == 1 else res


def make_client(model, tokenizer=None, temperature=0.0):
    """按模型名造客户端：claude-* → Anthropic；local:… → 本机 transformers；vllm:… → vLLM 服务。"""
    if model.startswith("local:"):
        return LocalClient(model, temperature=temperature)
    if model.startswith("llamacpp:"):                            # 评测量化后的模型：关掉前端保护，和其它模型同一套规则
        return LlamaCppClient(model, temperature=temperature, robust=False)
    if model.startswith("fake:"):                                # 冒烟测试用：永远回答“没有合适的”，不花钱、不占显卡
        msgs = NS(create=lambda **kw: NS(content=[NS(type="tool_use", id=f"c{uuid.uuid4().hex[:6]}", name="final_answer",
                                                      input={"message": "没有合适的", "recipes": [], "no_solution": True})], usage=None))
        return NS(messages=msgs)
    if model.startswith("vllm:"):
        import os
        return VLLMClient(model, tokenizer or os.environ.get("FM_TOKENIZER"), url=os.environ.get("VLLM_URL", "http://127.0.0.1:8000"),
                          temperature=temperature)
    import anthropic
    return anthropic.Anthropic(max_retries=5)
