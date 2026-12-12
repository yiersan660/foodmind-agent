"""网页聊天流程测试（假 Gradio + 假模型，不用浏览器和显卡）：python -m agent.tests.test_app
把 app.bot 从头跑到尾：实时显示过程、打字机、过程折叠栏、卡片、追问按钮、存档、恢复。
目的：改了 app.py 之后，在交给你之前先把网页这条路走一遍（单元测试只测到 ChatSession，测不到网页这层）。"""
import json, sys, tempfile, types
from pathlib import Path
from types import SimpleNamespace as NS


def fake_gradio():
    gr = types.ModuleType("gradio")
    gr.update = lambda **kw: {"__update__": True, **kw}
    gr.skip = lambda: {"__skip__": True}
    sys.modules["gradio"] = gr


def main():
    fake_gradio()
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    import app
    from .. import tools as TL
    from ..local_llm import Blocks
    from .test_chat_robust import FakeLocal
    from .test_dialog import make_kb

    def S(*items):
        b = Blocks(list(items))
        b.raw, b.broken = None, False
        return (b, [])

    tu = lambda i, n, a: NS(type="tool_use", id=i, name=n, input=a)
    txt = lambda t: NS(type="text", text=t)
    class Streaming(FakeLocal):                                       # 像真模型一样边写边把文字回调出去（草稿）
        def create(self, on_text=None, should_stop=None, **kw):
            item = self.script[self.n] if self.n < len(self.script) else None
            if on_text and isinstance(item, tuple):
                draft = "".join(getattr(b, "text", "") for b in item[0] if getattr(b, "type", "") == "text")
                for k in range(0, len(draft) + 1, 5):
                    on_text("草稿：" + draft[:k])
            return super().create(on_text=on_text, should_stop=should_stop, **kw)

    fake = Streaming([
        S(tu("p0", "update_profile", {}), tu("s1", "search_recipes", {"include": ["火腿", "鸡蛋"]})),     # 空的“记住偏好”
        S(txt("用火腿和鸡蛋可以做这几道：\n1. **火腿炒鸡蛋**：快手。\n2. **火腿煎蛋**：外脆里嫩。"),
          tu("f1", "final_answer", {"message": "同上", "recipes": ["a", "b"], "followups": ["第 1 道怎么做"]})),
        S(tu("g1", "get_recipe", {"recipe_id": "b"})),
        S(txt("推荐这道「火腿煎蛋」，外脆里嫩。\n**👩‍🍳 做法**\n1. **煎**：火腿和鸡蛋一起煎熟。"),
          tu("f2", "final_answer", {"message": "同上", "recipes": ["b"]})),
    ])
    model = "llamacpp:fake@http://x"
    app.MODELS = {"本地：测试": model}
    app._TOOLS = TL.ToolsV3(make_kb(), use_dense=False)
    app._CLIENTS[model] = fake
    tmp = Path(tempfile.mkdtemp())
    app.CHAT_DIR, app.FAILURES = tmp / "chats", tmp / "failures.jsonl"
    sid, session, history, n = "t1", None, [], 0

    def turn(text):
        nonlocal session, history
        _, history, t = app.add_user(text, history)
        frames = list(app.bot(t, history, session, "本地：测试", sid))
        for f in frames[:-1]:                                          # 先检查好再打字：答案文字只在过程折叠栏出现之后才上屏
            h = f[0]
            last = h[-1]["content"] if h else ""
            assert "草稿：" not in str(last), ("草稿上屏了", last[:60])
            if isinstance(last, str) and last and not last.startswith(("⏳", app.THINKING)):
                assert len(h) >= 2 and "fm-trace" in str(h[-2]["content"]), ("草稿上屏了", last[:60])
        out = frames[-1]
        history, session = out[0], out[1]
        return history[-1]["content"], history[-2]["content"] if len(history) >= 2 else ""

    ans, trace = turn("hi 火腿和鸡蛋能做啥")
    assert "火腿炒鸡蛋" in ans and "fm-trace" in trace and "记下了你的偏好" not in trace and "记住偏好" not in trace, trace
    n += 1
    ans, trace = turn("2吧，家里还有冷饭")
    assert ans.startswith("推荐这道「火腿煎蛋」") and "另外，你说还有冷饭" in ans and "火腿蛋炒饭" in ans, ans
    assert "📋 目前记下" in trace and "又找了一次" in trace and "末尾补上了" in trace, trace
    n += 1
    before = fake.n
    ans, trace = turn("行谢谢")
    assert ans.startswith("不客气") and fake.n == before and "随口聊了一句" in trace, (ans, trace)
    n += 1
    ans, _ = turn("第九道")
    assert "哪一道" in ans and fake.n == before
    n += 1
    vague = S(txt("可以放，但要切大块。"), tu("f3", "final_answer", {"message": "同上", "recipes": ["b"]}))
    fake.script += [vague, vague]                                        # 没说放什么：退回一次还没说 → 末尾补一句
    session.state.last_ids = ["b"]                                       # 正在聊「火腿煎蛋」
    session.state.rec_lists.append([("b", "火腿煎蛋")])
    ans, trace = turn("能放点土豆吗？")
    assert "理解为：在问「火腿煎蛋」能不能这样改" in trace and "补充一下（关于土豆）" in ans and "原文没有用到土豆" in ans, (trace, ans)
    n += 1
    data = json.loads((tmp / "chats" / f"{sid}.json").read_text(encoding="utf-8"))   # 存档 → 恢复：状态卡还在
    ses = app.restore_session(data)
    assert ses.track and ses.state.have.get("米饭") == "冷饭" and ses.state.items(), ses.state.to_dict()
    n += 1
    logs = [json.loads(l) for l in open(app.FAILURES, encoding="utf-8")]
    assert any("append" in r.get("events", []) for r in logs), logs                    # 补了一句也记进日志
    n += 1
    print(f"网页聊天流程测试通过 {n}/{n}（实时过程、折叠栏、补一句、寒暄、反问、改菜不换菜、存档恢复、失败日志）")


if __name__ == "__main__":
    main()
