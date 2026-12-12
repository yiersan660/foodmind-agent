"""本地模型适配器测试（不需要显卡和 transformers）：python -m agent.tests.test_local_llm"""
from types import SimpleNamespace as NS
from ..local_llm import to_hf_messages, to_hf_tools, parse_output, model_tag


def main():
    msgs = [{"role": "user", "content": "我对花生过敏，想用排骨做菜"},
            {"role": "assistant", "content": [NS(type="text", text="我先查一下"),
                                              NS(type="tool_use", id="t1", name="search_recipes", input={"include": ["排骨"]})]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": '{"total": 3}'},
                                         {"type": "text", "text": "提醒：下一轮是最后一轮"}]}]
    hf = to_hf_messages("你是菜谱助手", msgs)
    assert [m["role"] for m in hf] == ["system", "user", "assistant", "tool", "user"], hf
    assert hf[2]["tool_calls"][0]["function"] == {"name": "search_recipes", "arguments": {"include": ["排骨"]}}
    assert hf[3]["content"] == '{"total": 3}'
    t = to_hf_tools([{"name": "get_recipe", "description": "读菜谱", "input_schema": {"type": "object", "properties": {"recipe_id": {"type": "string"}}}}])
    assert t[0]["function"]["parameters"]["properties"]["recipe_id"]["type"] == "string"
    # 输出解析：文字 + 两个调用；写坏的 JSON 当文字
    out = parse_output('好的\n<tool_call>\n{"name": "get_recipe", "arguments": {"recipe_id": "a"}}\n</tool_call>\n'
                       '<tool_call>{"name": "check_allergen", "arguments": "{\\"recipe_ids\\": [\\"a\\"]}"}</tool_call>'
                       '<tool_call>{"name": broken}</tool_call>')
    kinds = [b.type for b in out]
    assert kinds == ["text", "tool_use", "tool_use", "text"], kinds
    assert out[1].input == {"recipe_id": "a"} and out[2].input == {"recipe_ids": ["a"]} and "broken" in out[3].text
    assert parse_output("")[0].type == "text"
    assert model_tag("local:D:/models/Qwen2.5-0.5B-Instruct") == "local-Qwen2.5-0.5B-Instruct"
    assert model_tag("local:D:\\models\\Qwen2.5-1.5B-Instruct@D:\\ckpt\\sft1\\") == "local-Qwen2.5-1.5B-Instruct+sft1"
    assert model_tag("claude-haiku-5-5") == "claude-haiku-5-5"
    # 和评测循环接得上：假客户端按适配器的方式返回
    from .. import kb as K, tools as TL
    from ..loop import run_episode
    recs = [{"id": "a", "name": "红烧排骨", "ingredients": [{"name": "排骨"}], "raw_ingredients": ["排骨"], "unrecognized": [],
             "mentioned_terms": [], "steps": ["炖"]}]
    T = TL.ToolsV2(K.KB(recs))
    outs = iter(['<tool_call>{"name": "search_recipes", "arguments": {"include": ["排骨"], "allergens": ["花生"]}}</tool_call>',
                 '<tool_call>{"name": "final_answer", "arguments": {"recipes": ["a"], "message": "推荐红烧排骨"}}</tool_call>'])

    class C:
        class messages:
            @staticmethod
            def create(**kw):
                to_hf_messages(kw.get("system"), kw["messages"])          # 每轮都能翻译
                return NS(content=parse_output(next(outs)), usage=NS(input_tokens=1, output_tokens=1))
    r = run_episode(C, "local", T, "我对花生过敏，想用排骨做菜", TL.TOOL_SCHEMAS_V2)
    final = r[0]
    assert final and final.get("recipes") == ["a"], r
    print("本地模型适配器测试通过 5/5")


if __name__ == "__main__":
    main()


def test_mask():
    """SFT 只在助手输出上算损失：用一个字符级的假分词器 + 类 Qwen 模板验证。"""
    import json as J
    from ..train_sft import encode

    class Tok:
        def apply_chat_template(self, msgs, tools=None, tokenize=False, add_generation_prompt=False, **kw):
            s = ""
            for m in msgs:
                body = m.get("content") or ""
                for c in m.get("tool_calls") or []:
                    body += "<tool_call>" + J.dumps(c["function"], ensure_ascii=False) + "</tool_call>"
                s += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
            return s + ("<|im_start|>assistant\n" if add_generation_prompt else "")

        def __call__(self, text, return_offsets_mapping=False, add_special_tokens=False):
            return {"input_ids": [ord(c) for c in text], "offset_mapping": [(i, i + 1) for i in range(len(text))]}
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "问"},
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": {}}}]},
            {"role": "tool", "content": "结果"}, {"role": "assistant", "content": "答"}]
    e = encode(Tok(), None, msgs, 10000)
    learned = "".join(chr(t) for t, l in zip(e["input_ids"], e["labels"]) if l != -100)
    assert learned == '<tool_call>{"name": "f", "arguments": {}}</tool_call><|im_end|>答<|im_end|>', learned
    assert encode(Tok(), None, msgs, 10) is None
    # Qwen3 风格：关掉思考时每段助手输出前有空思考块——它不学
    class Tok3(Tok):
        def apply_chat_template(self, msgs, **kw):
            s = super().apply_chat_template(msgs, **kw)
            return s.replace("<|im_start|>assistant\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    e3 = encode(Tok3(), None, msgs, 10000)
    learned3 = "".join(chr(t) for t, l in zip(e3["input_ids"], e3["labels"]) if l != -100)
    assert learned3 == learned, learned3
    print("SFT 损失掩码测试通过")


if __name__ == "__main__":
    test_mask()
