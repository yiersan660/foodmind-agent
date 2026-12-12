# FoodMind：中文菜谱多轮对话 Agent

用户可以按手头食材找菜、查做法、改菜并连续追问，系统在多轮对话中记录并核对用户的过敏与忌口。模型基于 Qwen2.5-1.5B 微调，用 llama.cpp 量化后可在普通电脑的集成显卡上本地运行。

![演示截图](<img width="3174" height="1896" alt="demo1" src="https://github.com/user-attachments/assets/2ecee17d-f630-4335-9a60-5e100c61e553" />
)

<details>
<summary>更多截图和演示视频</summary>

![菜谱做法](<img width="3152" height="1900" alt="demo2" src="https://github.com/user-attachments/assets/7540087b-865f-459b-aae4-6e447cb7c48e" />
)

![连续追问](<img width="3198" height="1892" alt="demo3" src="https://github.com/user-attachments/assets/de21ea74-49d1-49e5-a26a-58bf32e3d2cb" />
)


https://github.com/user-attachments/assets/98f77830-a2c2-47be-b3ae-43a3e0e7e400



</details>

## 一次请求是怎么完成的

![一次请求的流程](assets/flow.png)

核心思路是**分工**：小模型只负责理解需求、选工具、写回答；记录状态、过敏过滤、检查回答和兜底都交给程序，保证回答有出处、不碰过敏原。

## 关键结果

| 指标 | 结果 |
|---|---|
| 测试集 10 类任务 Macro-Accuracy（1182 题） | 原版 0.530 → **0.765**，达教师模型（Claude Haiku）的 88% |
| 长对话合格率（82 轮） | 77% → **93%** |
| 长对话中编造配料 | 5 轮 → **1 轮** |
| 错字查询 MRR@10 | 0.73 → **0.98** |
| 口味识别准确率 | 65% → **87%** |

## 技术方案

- **知识库与检索**：3.9 万道菜谱，其中 200 多道常见菜有精选版，检索时优先返回。BM25 与向量检索（bge-small-zh）加权 RRF 融合，加入错字纠正，用自建的 10 类 2601 条查询评测。
- **训练数据**：用 Claude 模拟用户与教师，基于 1406 棵对话树生成 2158 段多轮对话，经三层筛选保留 1492 段，连同单轮数据共 3054 轮教师回答。
- **模型训练**：对 Qwen2.5-1.5B 做 LoRA SFT，按菜谱划分验证集与测试集；模型在训练没见过的菜谱（0.766）与见过的菜谱（0.763）上表现相近。另尝试 DPO，因好回答的概率也被压低、不安全回答增多，未采用。
- **部署与迭代**：llama.cpp 8 位量化本地部署。自建长对话测试发现编造配料、误解口语两类问题，分别用"程序按原文输出"和 RBT3 输入理解小模型解决。

## 运行

```powershell
pip install -r requirements.txt
python -m agent.tests                                      # 运行测试（缺少数据的几组会自动跳过）

$env:ANTHROPIC_API_KEY="你的key"; python app.py          # 网页，用 Claude API 作答
powershell -ExecutionPolicy Bypass -File start_local.ps1   # 网页，用本地模型（llama.cpp）作答
```

菜谱原始数据、训练数据和模型权重体积较大，且菜谱涉及版权，不随仓库分发。启动网页需要先用 `prep/` 中的脚本从菜谱数据构建知识库（`data/processed/kb_merged.jsonl`）。

## 项目结构

```
app.py / ui.py     网页（Gradio）
agent/             核心代码：对话状态、工具、检索、校验、训练与评测
agent/gen/         多轮训练数据生成
agent/tests/       测试
prep/              知识库构建脚本
cloud/             云端训练脚本
data/lexicon/      食材词表、归一表、精选菜清单
data/nlu_test/     输入理解测试集
```

各文件的作用见 [代码地图](代码地图.md)。

## 局限与下一步

- DPO 未取得收益，下一步可尝试用模型自己答对的回答作为偏好数据。
- 只描述特点的查询（如"酸甜开胃的凉菜"）召回率约 51%，原因是部分菜谱简介过短，可用模型补充描述。
- 长对话测试样本较少（82 轮），结果有一定波动。
