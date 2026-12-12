"""列出一个训练目录里每半轮/每轮的存档，输出成 vLLM --lora-modules 的格式：
  python -m agent.ckpts /root/autodl-tmp/ckpt/dv-902 d902   →   d902_e0.5=/…/checkpoint-54 d902_e1.0=/…/checkpoint-108 …
名字里的 e0.5 = 训练到第 0.5 轮的存档；画“任务得分随训练变化”的曲线时按这个解析。"""
import json, sys
from pathlib import Path


def ckpts(d):
    out = []
    for c in sorted(Path(d).glob("checkpoint-*"), key=lambda q: int(q.name.split("-")[1])):
        st = c / "trainer_state.json"
        if st.exists() and (c / "adapter_config.json").exists():
            ep = round(json.load(open(st))["epoch"] * 2) / 2               # 取到 0.5 轮
            out.append((ep, c))
    st = Path(d) / "trainer_state.json"                                  # 最后一步不一定正好存了档：用训练目录本身补上
    if st.exists() and (Path(d) / "adapter_config.json").exists():
        ep = round(json.load(open(st))["epoch"] * 2) / 2
        if ep not in {e for e, _ in out}:
            out.append((ep, Path(d)))
    return out


if __name__ == "__main__":
    d, prefix = sys.argv[1], sys.argv[2]
    cs = ckpts(d)
    if "--skip-final" in sys.argv and cs:                     # 最后一个存档 = 训练好的模型本身，它另外评 3 遍，这里不重复
        last = max(e for e, _ in cs)
        cs = [(e, c) for e, c in cs if e != last]
    print(" ".join(f"{prefix}_e{ep:.1f}={c}" for ep, c in cs))
