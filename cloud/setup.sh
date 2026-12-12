#!/bin/bash
# AutoDL 新机器第一次运行：解压项目、装依赖、下载模型、预先算好检索向量、跑测试。约 20 分钟。
#   bash /root/autodl-tmp/foodmind/cloud/setup.sh
# 把上次踩过的坑都提前处理好：tmux 没装、默认 pip 镜像没有 vLLM、brotli 报错、中文乱码、没有 matplotlib。
# 可以重复运行：装过的、下载过的会跳过。
set -eo pipefail
W=/root/autodl-tmp
cd $W
if [ -f $W/foodmind_cloud.tar.gz ] && [ ! -d $W/foodmind/agent ]; then
  mkdir -p foodmind && tar -xzf $W/foodmind_cloud.tar.gz -C foodmind
fi
cd $W/foodmind
mkdir -p logs
export HF_ENDPOINT=https://hf-mirror.com          # 国内访问 HuggingFace 的镜像
export HF_HOME=$W/hf_cache
export LANG=C.UTF-8 LC_ALL=C.UTF-8                 # 中文不乱码
grep -q "LC_ALL=C.UTF-8" ~/.bashrc || echo 'export LANG=C.UTF-8 LC_ALL=C.UTF-8' >> ~/.bashrc

echo "== 1/5 系统工具（tmux、rsync）"
command -v tmux > /dev/null && command -v rsync > /dev/null || (apt-get update && apt-get install -y tmux rsync)

echo "== 2/5 Python 包（清华镜像；不行再走学术加速 + 官方源）"
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple > /dev/null
# 固定成上次验证过能用的版本（不装最新版，免得新版本带来意外的不兼容）
PKGS="vllm==0.34.0 transformers==5.22.2 peft==0.22.0 sentence-transformers anthropic huggingface_hub brotli matplotlib"
python -c "import vllm, peft, matplotlib, brotli" 2>/dev/null || \
  pip install -U $PKGS || (source /etc/network_turbo && pip install -U $PKGS -i https://pypi.org/simple)   # 显示下载进度

echo "== 3/5 下载模型（Qwen2.5 0.5B / 1.5B、Qwen3 1.7B）"
python - <<'PY'
import os
from huggingface_hub import snapshot_download
for repo in ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen3-1.7B"]:
    d = f"/root/autodl-tmp/models/{repo.split('/')[1]}"
    for k in range(3):                                   # 网络抖动：重试 3 次（断点续传）
        try:
            if not os.path.exists(os.path.join(d, "config.json")) or not any(f.endswith(".safetensors") for f in os.listdir(d)):
                snapshot_download(repo, local_dir=d)
            break
        except Exception as e:
            print("下载出错，重试：", e)
    print("模型就绪", d)
PY

echo "== 4/5 版本检查"
python -c "import torch; print('torch', torch.__version__, 'GPU', torch.cuda.get_device_name(0))"
python -c "import vllm, transformers, peft; print('vllm', vllm.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"

echo "== 5/5 检索引擎（下载 bge-small、算 3.9 万道菜的向量并缓存）+ 测试"
python - <<'PY'
from agent import tools as TL, tasks2
kb = tasks2.load_full_kb()
_ = TL.ToolsV3(kb).engine
print("检索引擎就绪", len(kb))
PY
python -m agent.tests.test_local_llm && python -m agent.tests.test_tasks2 && python -m agent.tests.test_guard
[ -d /root/autodl-fs ] && echo "文件存储可用：/root/autodl-fs（结果会自动备份到这里）" || echo "⚠ 没有文件存储 /root/autodl-fs：结果只存在本机数据盘"
echo "✅ 环境就绪。"
