"""聊天前端的保护措施测试（假的本地模型，不用显卡）：python -m agent.tests.test_chat_robust
覆盖：复写 / 写坏的工具调用 / 只交“同上” → 丢掉重答；连续失败 → 回滚历史只留一句说明；出错；点停止。"""
from types import SimpleNamespace as NS
from .. import kb as K, tools as TL
from ..chat import ChatSession, FALLBACK
from ..local_llm import Blocks, parse_output_robust
from .test_chat import valid


def tu(i, name, args):
    return NS(type="tool_use", id=i, name=name, input=args)


def blocks(items, broken=False):
    b = Blocks(items)
    b.raw, b.broken = None, broken
    return b


class FakeLocal:
    """假装是 LocalClient：支持 on_text / should_stop，按剧本返回。"""
    def __init__(self, script):
        self.messages, self.script, self.n, self.seen = self, script, 0, []
        self.supports_on_text = True

    def create(self, on_text=None, should_stop=None, **kw):
        self.seen.append([dict(m) for m in kw["messages"]])
        item = self.script[self.n]
        self.n += 1
        if isinstance(item, Exception):
            raise item
        content, events = item
        return NS(content=content, usage=NS(input_tokens=1, output_tokens=1), events=events)


def has_hint(msgs):
    return any(isinstance(b, dict) and b.get("_hint") for m in msgs if isinstance(m["content"], list) for b in m["content"])


def main():
    recs = [{"id": "a", "name": "火腿炒鸡蛋", "ingredients": [{"name": "火腿"}, {"name": "鸡蛋"}], "raw_ingredients": ["火腿", "鸡蛋"],
             "unrecognized": [], "mentioned_terms": [], "steps": ["火腿切丁", "和鸡蛋一起炒"]}]
    T = TL.ToolsV3(K.KB(recs), use_dense=False)
    ok = 0

    # 1. 只交“同上”、前面没写回答 → 丢掉、提示后重答
    c = FakeLocal([(blocks([tu("1", "final_answer", {"message": "同上", "recipes": ["a"]})]), []),
                   (blocks([NS(type="text", text="火腿炒鸡蛋：火腿切丁，和鸡蛋一起炒，两分钟出锅。"),
                            tu("2", "final_answer", {"message": "同上", "recipes": ["a"]})]), [])])
    s = ChatSession(c, T, robust=True)
    m, traj, _ = s.ask("火腿炒鸡蛋怎么做")
    assert m.startswith("火腿炒鸡蛋：") and "same_above" in s.events, (m, s.events)
    assert any(b.get("_hint") for b in c.seen[1][-1]["content"] if isinstance(b, dict)), "第二次调用应带上重答提示"
    assert not has_hint(s.msgs) and len(s.msgs) == 2, s.msgs                 # 提示用完就删；坏的那次输出没进历史
    valid(s.msgs)
    ok += 1

    # 2. 工具调用写坏（修不好）→ 重答
    c = FakeLocal([(blocks([NS(type="text", text="")], broken=True), ["broken_call"]),
                   (blocks([NS(type="text", text="可以做火腿炒鸡蛋，配冷饭就是火腿蛋炒饭。"),
                            tu("3", "final_answer", {"message": "同上", "recipes": ["a"]})]), [])])
    s = ChatSession(c, T, robust=True)
    m, traj, _ = s.ask("火腿和鸡蛋能做啥")
    assert "蛋炒饭" in m and "broken_call" in s.events and any(t["tool"] == "_guard_broken_call" for t in traj)
    valid(s.msgs)
    ok += 1

    # 3. 复写：本地模型已经截断，交卷 message 只剩第一次出现的那行 → 接受
    t = '<tool_call> {"name": "final_answer", "arguments": {"message": "好的：\\n- 火腿炒鸡蛋：快炒。'
    c = FakeLocal([(parse_output_robust(t), ["degenerate"])])
    s = ChatSession(c, T, robust=True)
    m, _, _ = s.ask("火腿鸡蛋米饭能做啥")
    assert m.startswith("好的：") and "快炒" in m and "degenerate" in s.events, (m, s.events)
    ok += 1

    # 4. 连续失败 → 回滚：历史里只剩用户这句 + 一句说明（不留垃圾）
    bad = (blocks([NS(type="text", text="")], broken=True), ["broken_call"])
    c = FakeLocal([bad, bad, bad, (blocks([NS(type="text", text="")]), [])])
    s = ChatSession(c, T, robust=True, max_turns=4)
    m, _, _ = s.ask("1")
    assert m == FALLBACK and "fallback" in s.events, (m, s.events)
    assert len(s.msgs) == 2 and s.msgs[1]["content"][0]["text"] == FALLBACK and not has_hint(s.msgs)
    valid(s.msgs)
    ok += 1

    # 5. 出错（比如显存不够两次都失败）→ 不往外抛，给一句说明；下一轮还能接着聊
    c = FakeLocal([RuntimeError("CUDA error: out of memory"),
                   (blocks([NS(type="text", text="火腿炒鸡蛋：火腿切丁，和鸡蛋一起炒。"),
                            tu("4", "final_answer", {"message": "同上", "recipes": ["a"]})]), [])])
    s = ChatSession(c, T, robust=True)
    m, _, _ = s.ask("你好")
    assert m == FALLBACK and "error" in s.events
    m2, _, _ = s.ask("火腿炒鸡蛋怎么做")
    assert m2.startswith("火腿炒鸡蛋") and len(s.msgs) == 4
    valid(s.msgs)
    ok += 1

    # 6. 点了停止 → “（已停止）”，历史回滚
    c = FakeLocal([(blocks([NS(type="text", text="火腿")]), ["stopped"])])
    s = ChatSession(c, T, robust=True)
    m, _, _ = s.ask("火腿炒鸡蛋怎么做")
    assert m == "（已停止）" and "stopped" in s.events and len(s.msgs) == 2
    ok += 1

    # 7. 非 robust（评测）行为不变：“同上”直接接受
    c = FakeLocal([(blocks([tu("5", "final_answer", {"message": "同上", "recipes": ["a"]})]), [])])
    s = ChatSession(c, T)
    m, _, _ = s.ask("火腿炒鸡蛋怎么做")
    assert m == "同上" and c.n == 1
    ok += 1
    # 8. 交卷方式 v2（第二阶段）：回答就是文字，final_answer 不带 message；只交卷不写回答 → 退回重答
    c = FakeLocal([(blocks([tu("6", "final_answer", {"recipes": ["a"]})]), []),
                   (blocks([NS(type="text", text="火腿炒鸡蛋：火腿切丁，和鸡蛋一起炒。"), tu("7", "final_answer", {"recipes": ["a"]})]), [])])
    s = ChatSession(c, T, robust=True, protocol="v2")
    m, _, final = s.ask("火腿炒鸡蛋怎么做")
    fin = [x for x in s.schemas if x["name"] == "final_answer"][0]
    assert m.startswith("火腿炒鸡蛋：") and final["recipes"] == ["a"] and "message" not in fin["input_schema"]["properties"], (m, final)
    assert "同上" not in s.system and c.n == 2
    ok += 1
    print(f"保护措施测试通过 {ok}/8（含 v2 交卷方式）")


if __name__ == "__main__":
    main()
