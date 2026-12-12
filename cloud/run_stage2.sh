#!/bin/bash
# 第二阶段训练（多轮对话数据）。分两步，先检查、确认后再训练：
#   bash cloud/run_stage2.sh check     开训前检查（约 10 分钟）：数据、格式一致、显存和速度、硬盘 → logs/stage2_check.md
#   bash cloud/run_stage2.sh train     正式训练（tmux 里跑）：5 次训练，做完一个备份一个；断了重跑同一条命令，做完的会跳过
#   bash cloud/run_stage2.sh evalcheck 评测前试跑（约 10 分钟）：量速度、估全部评测要多久
#   bash cloud/run_stage2.sh eval      验证集上的全部评测（主对比 + 学习曲线 + 半轮存档），断了重跑会接着做
#   bash cloud/run_stage2.sh evalfix   修过状态卡程序后：s2-all 重考 card、full（结果叫 s2-all-fix），和旧结果成对比较
#   bash cloud/run_stage2.sh noise     量重考波动：s2-all 的“+ 状态卡”再考第 2、3 遍，看 3 遍之间差多少
# 训练顺序（最重要的先做，中途停了也有可用的模型）：
#   s2-all（全部数据）→ s2-250 / s2-500 / s2-1000（学习曲线）→ s2-all-seed7（换种子：量“训练运气”）
# 设置：Qwen2.5-1.5B-Instruct + LoRA 秩 16，学习率 2e-4，2 轮，训练长度 16384，留 5% 验证、每 50 步验证一次、每半轮存档
set -o pipefail
source /root/autodl-tmp/foodmind/cloud/common.sh
T=$M/Qwen2.5-1.5B-Instruct
DATA="data/train/sft2_250.jsonl,data/train/sft2_500.jsonl,data/train/sft2_1000.jsonl,data/train/sft2_all.jsonl"
COMMON="--max-len 16384 --val-frac 0.05 --val-every 50 --save-half ${CHUNK:+--loss-chunk $CHUNK}"   # CHUNK=1024 bash … = 算 loss 分块（省显存；先 check 核对）

train2 () {       # train2 <名字> <数据> [其它参数]：做过就跳过；做完马上备份
  local n=$1 data=$2; shift 2
  [ -f $C/$n/trainer_state.json ] && { echo "跳过训练 $n（已完成）"; return 0; }
  rm -rf $C/$n
  progress "开始训练 $n（$data）"
  python -m agent.train_sft --model $T --data $data $COMMON --out $C/$n "$@" > logs/train_$n.log 2>&1
  if [ -f $C/$n/trainer_state.json ]; then
    progress "✅ 训练 $n 完成（$(grep -o "train_runtime[^,}]*" logs/train_$n.log | tail -1 | tr -d "'\"")）"
    backup
    return 0
  fi
  progress "❌ 训练 $n 失败，日志最后几行："
  tail -8 logs/train_$n.log | tee -a logs/progress.md
  return 1
}

# ---------------- 多轮评测（agent/eval_mt.py；只用验证集）
# 评测程序不用显卡（模型在 vLLM 里；检索向量在 CPU 上算）：几个评测进程同时跑也不和推理服务抢显存
evalrun () {      # evalrun <端口> <模型名> <协议 v1|v2> <考法 bare,card,full> [其它参数]：做过的题会跳过（续跑）
  local port=$1 n=$2 proto=$3 cfg=$4; shift 4
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_URL=http://127.0.0.1:$port \
    python -m agent.eval_mt run --split dev --model vllm:$n --tokenizer $T --tag $n --protocol $proto --configs $cfg --workers 32 "$@" \
    >> logs/evalmt_$n.log 2>&1
  tail -3 logs/evalmt_$n.log
}
S2_LORAS () {     # 要挂进推理服务的 LoRA：第一阶段 sft + 第二阶段训好的 + s2-all 的半轮存档（训练曲线）
  local out="sft=$C/sft" n
  for n in s2-all s2-250 s2-500 s2-1000 s2-all-seed7; do [ -f $C/$n/adapter_config.json ] && out="$out $n=$C/$n"; done
  [ -d $C/s2-all ] && out="$out $(python -m agent.ckpts $C/s2-all s2all --skip-final)"
  echo $out
}

case ${1:-check} in
  check)
    python -m agent.check_stage2 --model $T --data $DATA --eval-convs data/eval_mt/dev/convs.jsonl ${CHUNK:+--loss-chunk $CHUNK} 2>&1 | tee logs/stage2_check.log
    ;;
  train)
    if ! grep -q "全部通过" logs/stage2_check.md 2>/dev/null; then
      echo "还没做开训前检查，或者检查没通过：先运行 bash cloud/run_stage2.sh check，把报告发给我确认"; exit 1
    fi
    restore
    train2 s2-all data/train/sft2_all.jsonl
    train2 s2-250 data/train/sft2_250.jsonl
    train2 s2-500 data/train/sft2_500.jsonl
    train2 s2-1000 data/train/sft2_1000.jsonl
    train2 s2-all-seed7 data/train/sft2_all.jsonl --seed 7
    progress "第二阶段训练全部结束：$(ls -d $C/s2-* 2>/dev/null | xargs -n1 basename | tr '\n' ' ')"
    backup
    ;;
  evalcheck)
    # 评测前的试跑（约 10 分钟）：老师重新打分 + s2-all 三种考法各 30 道 → 量速度、估全部评测要多久；看格式和出错
    [ -f $C/s2-all/trainer_state.json ] || { echo "s2-all 还没训完"; exit 1; }
    serve 8000 base $T 0.85 sft=$C/sft s2-all=$C/s2-all || exit 1
    python -m agent.eval_mt teacher --split dev 2>&1 | tail -3
    rm -f data/eval_mt/results/dev/s2-all__*.jsonl                  # 试跑的结果不留（正式评测重新做全部）
    t0=$(date +%s)
    evalrun 8000 s2-all v2 bare,card,full --limit 30
    t1=$(date +%s)
    grep -h '"error": "[^"]' data/eval_mt/results/dev/s2-all__*.jsonl | head -3
    python - <<PY
secs = $t1 - $t0
per = secs / 90                                   # 3 种考法 × 30 道
n_q = 972
runs = 3 * 3 + 4 + 3                              # 主对比（原版 / sft / s2-all）× 3 种考法 + 学习曲线 4 个 + s2-all 半轮存档约 3 个（只考“模型 + 状态卡”）
h = per * n_q * runs / 3600 / 3                   # 正式评测时 3 组同时跑
print(f"试跑 90 道用了 {secs} 秒（每道约 {per:.1f} 秒，32 路并发）；正式评测约 {n_q * runs} 道，3 组同时跑估计 {h:.1f} 小时")
PY
    rm -f data/eval_mt/results/dev/s2-all__*.jsonl
    unserve
    ;;
  eval)
    [ -f $C/s2-all/trainer_state.json ] || { echo "s2-all 还没训完"; exit 1; }
    serve 8000 base $T 0.85 $(S2_LORAS) || exit 1
    python -m agent.eval_mt teacher --split dev 2>&1 | tail -3
    # 主对比：原版 Qwen、第一阶段 sft（它用 v1 交卷格式训练）、第二阶段 s2-all，各 3 种考法
    runq 3 "evalrun 8000 base v2 bare,card,full" "evalrun 8000 sft v1 bare,card,full" "evalrun 8000 s2-all v2 bare,card,full"
    progress "评测：主对比完成"
    # 学习曲线 + 换种子 + s2-all 半轮存档：只考“模型 + 状态卡”（看模型本身学得怎么样）
    todo=()
    for n in s2-250 s2-500 s2-1000 s2-all-seed7; do [ -f $C/$n/adapter_config.json ] && todo+=("evalrun 8000 $n v2 card"); done
    for kv in $(python -m agent.ckpts $C/s2-all s2all --skip-final); do todo+=("evalrun 8000 ${kv%%=*} v2 card"); done
    runq 3 "${todo[@]}"
    python -m agent.eval_mt report --split dev | tee logs/evalmt_report_dev.md
    progress "评测：验证集全部完成（报告 logs/evalmt_report_dev.md）"
    backup; rsync -a data/eval_mt/results/ $FS/eval_mt_results/ 2>/dev/null || true
    unserve
    ;;
  evalfix)
    # 修过状态卡程序以后（闲聊不算追问、认出纠正、“别的做法”不算换菜），s2-all 在验证集上重考“+ 状态卡”和“+ 全部程序”。
    # 结果另存为 s2-all-fix（旧的 s2-all 留着做对比）；老师按新程序重新打分前，旧的老师分另存一份
    [ -f $C/s2-all/trainer_state.json ] || { echo "s2-all 不在 $C/s2-all"; exit 1; }
    python -m agent.tests.test_intent | tail -1 || { echo "程序测试没过，先别考"; exit 1; }
    R=data/eval_mt/results/dev
    [ -f $R/haiku-teacher__full.jsonl ] && [ ! -f $R/haiku-teacher-old__full.jsonl ] && cp $R/haiku-teacher__full.jsonl $R/haiku-teacher-old__full.jsonl
    serve 8000 base $T 0.85 s2-all=$C/s2-all || exit 1
    progress "开始：修过程序后 s2-all 重考（card、full）"
    t0=$(date +%s)
    python -m agent.eval_mt teacher --split dev 2>&1 | tail -3
    evalrun 8000 s2-all v2 card,full --tag s2-all-fix
    progress "✅ 重考完成，用时 $(( ($(date +%s) - t0) / 60 )) 分钟"
    grep -c '"error": "[^"]' $R/s2-all-fix__*.jsonl
    python -m agent.eval_mt report --split dev > logs/evalmt_report_dev_fix.md 2>&1
    { for c in card full; do python -m agent.eval_mt compare --split dev --a s2-all-fix:$c --b s2-all:$c; done
      python -m agent.eval_mt compare --split dev --a haiku-teacher:full --b haiku-teacher-old:full; } 2>&1 | tee logs/evalfix_compare.md
    backup; rsync -a data/eval_mt/results/ $FS/eval_mt_results/ 2>/dev/null || true
    unserve
    ;;
  noise)
    # 量重考波动：s2-all（修过的程序）“+ 状态卡”再考第 2、3 遍（第 1 遍是 evalfix 的 s2-all-fix），看几遍之间差多少、3 遍平均后还剩多大波动
    [ -f data/eval_mt/results/dev/s2-all-fix__card.jsonl ] || { echo "先跑 evalfix（第 1 遍）"; exit 1; }
    serve 8000 base $T 0.85 s2-all=$C/s2-all || exit 1
    progress "开始：量重考波动（s2-all 第 2、3 遍，card）"
    t0=$(date +%s)
    evalrun 8000 s2-all v2 card --tag s2-all-fix --rep 2
    evalrun 8000 s2-all v2 card --tag s2-all-fix --rep 3
    progress "✅ 重考波动量完，用时 $(( ($(date +%s) - t0) / 60 )) 分钟"
    grep -c '"error": "[^"]' data/eval_mt/results/dev/s2-all-fix@r*__card.jsonl
    python -m agent.eval_mt noise --split dev --name s2-all-fix:card 2>&1 | tee logs/noise_s2all.md
    backup; rsync -a data/eval_mt/results/ $FS/eval_mt_results/ 2>/dev/null || true
    unserve
    ;;
  *) echo "用法：bash cloud/run_stage2.sh check | train | evalcheck | eval | evalfix | noise"; exit 1 ;;
esac
