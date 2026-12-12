"""把 LoRA/DoRA 合并进底座，存成普通模型（vLLM 不支持直接加载 DoRA，合并后当底座用）。
python -m agent.merge_lora <底座目录> <LoRA目录> <输出目录>"""
import sys


def main(base, adapter, out):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    m = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
    m.save_pretrained(out)
    AutoTokenizer.from_pretrained(base).save_pretrained(out)
    print("合并完成 →", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
