"""llama.cpp 客户端测试（假的流式服务，不需要真的 llama.cpp）：python -m agent.tests.test_llamacpp
覆盖：逐字回调 + 交卷解析 + 缓存计时；复写截断并断开；停止；服务没开时的提示；vLLM 类客户端不受影响；
发字元编号、长度规则（输出按剩余空间缩、问服务上下文上限）、截断标记、网页 / 评测两种删减规则。"""
import json, threading, time

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace as NS
from .. import local_llm as L

SCRIPT = {}
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"default_generation_settings": {"n_ctx": SCRIPT.get("n_ctx", 8192)}}).encode())
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        SCRIPT.setdefault("bodies", []).append(body)
        self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
        if self.path == "/tokenize":                              # 假服务的分词：每 2 个字一个编号；SCRIPT["skew"] = 故意切得不一样
            ids = list(range(len(body["content"]) // 2))
            if SCRIPT.get("skew") and ids:
                ids[-1] += 1
            self.wfile.write(json.dumps({"tokens": ids}).encode()); return
        if not body.get("stream"):
            n = len(body["prompt"]) if isinstance(body["prompt"], list) else None
            self.wfile.write(json.dumps({"content": "好的", "tokens_evaluated": n}).encode()); return
        pieces = SCRIPT["pieces"].pop(0)
        try:
            for i, p in enumerate(pieces):
                self.wfile.write(("data: " + json.dumps({"content": p, "stop": False}, ensure_ascii=False) + "\n\n").encode()); self.wfile.flush()
                time.sleep(0.002)
            self.wfile.write(("data: " + json.dumps({"content": "", "stop": True, "stopped_limit": SCRIPT.get("limit", False), "timings": {"prompt_n": 120, "prompt_ms": 150.0, "predicted_n": len(pieces), "predicted_ms": 900.0}}) + "\n\n").encode())
        except (BrokenPipeError, ConnectionResetError):
            SCRIPT["closed_early"] = True

def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"

    class Tok:
        def __call__(self, s): return NS(input_ids=list(range(len(s) // 2)))
        def decode(self, ids): return "x" * len(ids)
    c = object.__new__(L.LlamaCppClient)
    c.tok, c.url, c.max_new, c.temp, c.max_ctx, c.robust, c.timeout, c.model_len = Tok(), url, 2048, 0.0, 15000, True, 30, None
    c.lock = threading.Lock(); c.messages = L._Messages(c); c.render = lambda s, t, m: "PROMPT" * 50
    assert c.messages.supports_on_text
    # 1. 正常：先写文字再交卷
    ans = "火腿炒鸡蛋：火腿切丁，和鸡蛋一起炒。"
    call = '<tool_call>\n{"name": "final_answer", "arguments": {"message": "同上", "recipes": ["a"]}}\n</tool_call>'
    SCRIPT["pieces"] = [list(ans) + [call]]
    seen = []
    r = c.messages.create(system="s", tools=[], messages=[{"role": "user", "content": "q"}], max_tokens=512, on_text=seen.append)
    assert [b.type for b in r.content] == ["text", "tool_use"] and r.content[1].name == "final_answer", r.content
    assert seen and seen[-1].startswith("火腿炒鸡蛋"), seen[-3:]
    assert r.timing["read_tok"] == 120 and r.timing["cached_tok"] > 0 and SCRIPT["bodies"][-1]["cache_prompt"] is True
    print("1 ok", r.timing)
    # 2. 复写：同一行重复 → 截断、断开连接
    line = "- 快手饭：米饭、火腿、葱。\n"
    SCRIPT["pieces"] = [list("好的：\n") + [line] * 40]
    r = c.messages.create(system="s", tools=[], messages=[], max_tokens=512)
    assert "degenerate" in r.events and r.raw_text.count("快手饭") == 1, r.raw_text
    print("2 ok", r.events)
    # 3. 停止
    SCRIPT["pieces"] = [list("一二三四五六七八九十" * 20)]
    flag = {"n": 0}
    def stop():
        flag["n"] += 1
        return flag["n"] > 2
    r = c.messages.create(system="s", tools=[], messages=[], max_tokens=512, should_stop=stop)
    assert "stopped" in r.events and len(r.raw_text) < 100, r.raw_text
    print("3 ok")
    # 4. 服务没开：友好报错
    c.url = "http://127.0.0.1:9"
    try:
        c.messages.create(system="s", tools=[], messages=[], max_tokens=10); raise SystemExit("应该报错")
    except RuntimeError as e:
        assert "start_local.ps1" in str(e); print("4 ok")
    # 5. vLLM 那类客户端（不支持逐字）照旧能调用
    class V:
        def generate(self, system, tools, messages, max_tokens): return "vllm-ok"
    v = V(); v.messages = L._Messages(v)
    assert not v.messages.supports_on_text and v.messages.create(system="s", tools=[], messages=[], max_tokens=5, on_text=print) == "vllm-ok"
    print("5 ok")
    c.url = url
    # 6. 发的是字元编号；问到服务上限 8192 → 输出上限 = min(2048, 8192 - 150 - 8)；截断标记
    SCRIPT["pieces"], SCRIPT["limit"] = [list("答")], True
    r = c.messages.create(system="s", tools=[], messages=[], max_tokens=4096)
    b = SCRIPT["bodies"][-1]
    assert isinstance(b["prompt"], list) and all(isinstance(x, int) for x in b["prompt"]) and len(b["prompt"]) == 150, b["prompt"][:5]
    assert c.model_len == 8192 and b["n_predict"] == 2048, b["n_predict"]
    assert r.content.truncated is True and r.content.prompt_cut is False
    SCRIPT["limit"] = False
    # 7. 输入很长：输出上限按剩余空间缩；服务问不到上限 → 16384
    c.model_len = None; c.url = "http://127.0.0.1:9"
    assert c.ctx_len() == 16384 and c.model_len is None        # 问不到：这次按 16384，不记住
    c.url = url
    c.model_len = 16384
    c.render = lambda s_, t, m: "P" * 2 * 15000                 # 15000 个字元（正好是输入上限，不删）
    SCRIPT["pieces"] = [list("答")]
    c.messages.create(system="s", tools=[], messages=[], max_tokens=4096)
    assert SCRIPT["bodies"][-1]["n_predict"] == 16384 - 15000 - 8, SCRIPT["bodies"][-1]["n_predict"]
    print("6-7 ok")
    # 8. 太长：网页（robust）先按整轮删旧对话；评测（robust=False）和 VLLMClient 一样只留开头 2000 + 结尾
    msgs = [m for i in range(6) for m in ({"role": "user", "content": "问" * 6000}, {"role": "assistant", "content": "答"})]
    c.render = lambda s_, t, m: "S" * 2000 + "".join(x["content"] for x in m)
    ids, cut = c._prompt("s", [], msgs)
    assert cut and len(ids) <= 15000 and len(ids) == (2000 + 4 * 6001) // 2, len(ids)   # 删掉最早 2 轮，剩 4 轮正好放得下
    c.robust = False
    ids, cut = c._prompt("s", [], msgs)
    assert cut and len(ids) == 15000, len(ids)
    ids, cut = c._prompt("s", [], msgs[:2])
    assert not cut
    c.robust = True
    print("8 ok")

    # 9. 一次性检查脚本（check_llama）：词表一致 / 不一致能指出位置；发编号能生成；上下文上限
    from .. import check_llama as K
    rows = [{"task_id": f"t{i}", "tools": [], "messages": [{"role": "user", "content": "问" * (10 + i)},
                                                           {"role": "assistant", "content": "答"}]} for i in range(3)]
    rnd = lambda tok, m, t, add_generation_prompt=False: "".join(x["content"] for x in m) + ("<a>" if add_generation_prompt else "")
    ok, total, bad = K.check_vocab(Tok(), url, rows, rnd)
    assert ok == 3 and bad is None and total > 0
    SCRIPT["skew"] = True
    ok, _, bad = K.check_vocab(Tok(), url, rows, rnd)
    assert ok == 0 and "开始不一样" in bad, bad
    SCRIPT["skew"] = False
    text, n_in, n_eval = K.check_generate(Tok(), url, rows[0], rnd)
    assert text == "好的" and n_in == n_eval == len("问" * 10 + "<a>") // 2
    SCRIPT["n_ctx"] = 16384
    assert K.server_ctx(url) == 16384
    assert K.first_diff([1, 2], [1, 2]) is None and K.first_diff([1, 2], [1, 3]) == 1 and K.first_diff([1], [1, 2]) == 1
    print("9 ok")

    print("llama.cpp 客户端测试通过 9/9")


if __name__ == "__main__":
    main()
