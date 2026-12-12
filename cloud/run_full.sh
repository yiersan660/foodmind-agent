#!/bin/bash
# 完整档实验（一次开机跑完，约 7.5 小时），按重要性分三批，每批“训练完马上评测、马上备份”：
#   A 批（核心）：默认配置 ×2 种子、902 / 947 数据对照、数据量 100 / 200 / 450、原版 1.5B、训练曲线
#   B 批（调参）：学习率 1e-4 / 4e-4、秩 64、NEFTune、1 轮 / 3 轮（3 轮也画训练曲线）
#   C 批（扩展）：0.5B LoRA / 全参数、Qwen3-1.7B、DoRA
#   D：按事先定好的规则选最终模型（需要时训练组合版）→ 汇总、画图、打包、备份（不自动关机）
# 出错处理：
#   - 某个训练 / 评测失败不会中断整个脚本；两个训练同时跑显存不够时自动改成单独重跑
#   - 评测有出错 / 超时的题：自动补跑一次（推理服务挂了先重启）
#   - 断点续跑：做完的训练和评测会跳过；机器挂了，换机器 → setup.sh → 再运行本脚本，从文件存储恢复后接着跑
#   - 每批结束备份到文件存储 /root/autodl-fs；进度写在 logs/progress.md（文件存储里也有一份）
# 用法（tmux 里）：bash cloud/run_full.sh 2>&1 | tee -a logs/full.log
source /root/autodl-tmp/foodmind/cloud/common.sh
T=$M/Qwen2.5-1.5B-Instruct
S=$M/Qwen2.5-0.5B-Instruct
Q=$M/Qwen3-1.7B
D947=data/train/sft.jsonl
D902=data/train/sft_902.jsonl
ts () { echo -e "\n######## $(date '+%H:%M') $*"; }

# ---------------------------------------------------------------- 工具函数
train () {        # train <名字> <底座> <数据> [其它参数]：做过就跳过；统一留 5% 验证集、每半轮存档
  local n=$1 base=$2 data=$3; shift 3
  [ -f $C/$n/trainer_state.json ] && { echo "跳过训练 $n（已完成）"; return 0; }
  rm -rf $C/$n
  echo "$(date '+%H:%M') 开始训练 $n"
  python -m agent.train_sft --model $base --data $data --max-len 8192 --val-frac 0.05 --save-half --out $C/$n "$@" \
         > logs/train_$n.log 2>&1
  if [ -f $C/$n/trainer_state.json ]; then progress "✅ 训练 $n"; return 0; fi
  return 1
}

train_pair () {   # train_pair "名字 底座 数据 [参数]" "…"：两个同时训练；失败的单独重试一次
  local fail=() p1 p2
  eval "train $1" & p1=$!
  [ -f $C/${1%% *}/trainer_state.json ] || sleep 90          # 错开模型加载的显存高峰
  eval "train $2" & p2=$!
  wait $p1 || fail+=("$1")
  wait $p2 || fail+=("$2")
  for sp in "${fail[@]}"; do
    local n=${sp%% *}
    if grep -qi "out of memory" logs/train_$n.log; then echo "$n：两个同时跑显存不够，改成单独重跑"
    else echo "$n 失败，单独重试一次（日志最后几行：）"; tail -5 logs/train_$n.log; fi
    eval "train $sp" || progress "❌ 训练 $n 失败（看 logs/train_$n.log）"
  done
}

done_eval () {    # done_eval <名字> <分词器> <遍数> [其它参数]：这组评测是否已完整做完
  python -m agent.run_eval2 --model vllm:$1 --tokenizer $2 --split dev --repeat $3 $4 --check
}

evj () {          # evj <端口> <名字> <分词器> <遍数> [其它参数]：跑一组评测（续跑：只补没做完的和出错的题）
  local port=$1 n=$2 tok=$3 r=$4; shift 4
  done_eval $n $tok $r "$*" && return 0
  # 评测进程不用显卡（模型在推理服务里；检索只需给问题算向量，CPU 就够）：6 个进程同时用显卡会和推理服务抢显存
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
  VLLM_URL=http://127.0.0.1:$port python -m agent.run_eval2 --model vllm:$n --tokenizer $tok --split dev --repeat $r "$@" \
         --workers 24 --resume >> logs/eval_$n.log 2>&1
}

group () {        # group <端口> <显存占比> <底座名字> <底座目录> "名字|LoRA目录或-|分词器|遍数|其它参数" …
  local port=$1 mem=$2 bname=$3 base=$4; shift 4         # 开一个推理服务 → 评完这些模型 → 关掉
  local pend=() loras=() n p tok r ex j
  for j in "$@"; do
    IFS='|' read -r n p tok r ex <<< "$j"
    done_eval $n $tok $r "$ex" && continue
    if [ "$p" != "-" ] && [ ! -d "$p" ]; then progress "⚠ 跳过评测 $n：找不到 $p"; continue; fi
    pend+=("$j")
    [ "$p" != "-" ] && [[ " ${loras[*]} " != *" $n="* ]] && loras+=("$n=$p")      # 同一个模型只挂一次
  done
  [ ${#pend[@]} = 0 ] && { echo "端口 $port（$bname）：评测都已完成，跳过"; return 0; }
  serve $port $bname $base $mem "${loras[@]}" || { progress "❌ 推理服务起不来：$bname（这组评测跳过）"; return 1; }
  local cmds=() again=()
  for j in "${pend[@]}"; do IFS='|' read -r n p tok r ex <<< "$j"; cmds+=("evj $port $n $tok $r $ex"); done
  runq ${PAR:-6} "${cmds[@]}"
  for j in "${pend[@]}"; do IFS='|' read -r n p tok r ex <<< "$j"; done_eval $n $tok $r "$ex" || again+=("evj $port $n $tok $r $ex"); done
  if [ ${#again[@]} -gt 0 ]; then                            # 有没做完的：服务挂了先重启，再补跑一次
    alive $port || { progress "端口 $port 推理服务挂了，重启"; serve $port $bname $base $mem "${loras[@]}"; }
    progress "补跑 ${#again[@]} 组有出错题的评测"
    runq ${PAR:-6} "${again[@]}"
  fi
  unserve $port
  for j in "${pend[@]}"; do
    IFS='|' read -r n p tok r ex <<< "$j"
    done_eval $n $tok $r "$ex" && progress "✅ 评测 $n ×$r $ex" || progress "⚠ 评测 $n 仍有出错的题（已记 0 分）"
  done
  return 0
}

curve () {        # curve <训练名>：这次训练的半轮存档（不含最后一个，最后一个就是模型本身）→ 评测任务清单
  python -m agent.ckpts $C/$1 $1 --skip-final | tr ' ' '\n' | grep . | while IFS='=' read -r k v; do echo "$k|$v|$T|1|"; done
}

# ---------------------------------------------------------------- 0. 恢复 + 冒烟测试
ts "0. 恢复 + 冒烟测试"
restore
set -eo pipefail                                             # 冒烟测试阶段：任何一步出错就停（管道里的错误也算）
if [ ! -f logs/smoke.ok ]; then
  rm -rf $C/smoke
  python -m agent.train_sft --model $S --data $D947 --limit 40 --epochs 1 --val-frac 0.1 --val-every 2 \
         --save-half --max-len 8192 --out $C/smoke 2>&1 | tee logs/smoke.log   # 完整显示，同时存一份
  python - <<EOF
import json, glob
h = json.load(open("$C/smoke/trainer_state.json"))["log_history"]
assert any("token_acc" in x for x in h), "没有记录训练准确率"
assert any("val_loss" in x for x in h), "没有记录验证集 loss"
assert glob.glob("$C/smoke/checkpoint-*/adapter_config.json"), "没有半轮存档"
print("训练记录 OK")
EOF
  rm -rf $C/smoke
  python -m agent.splits                                   # 补上多轮验证题的底子（约 1 分钟）
  python - <<'EOF'
import json
hard = {tuple(k) for k in json.load(open("data/train/hard45.json", encoding="utf-8"))}
rows = [l for l in open("data/train/sft.jsonl", encoding="utf-8") if (lambda x: (x["type"], x["task_id"]) not in hard)(json.loads(l))]
open("data/train/sft_902.jsonl", "w", encoding="utf-8").writelines(rows)
print("sft_902.jsonl:", len(rows), "条（应为 902）")
assert len(rows) == 902
EOF
  date > logs/smoke.ok
fi
progress "✅ 冒烟测试通过，开始正式实验"
echo "✅ 冒烟测试通过，可以离开了（Ctrl+B 再按 D）。跑完不会自动关机，记得手动关机。"
set +eo pipefail                                             # 正式阶段：出错也继续往下跑
trap 'ts "全部结束（不自动关机，记得在控制台手动关机）"; backup' EXIT

# ---------------------------------------------------------------- A 批：核心
ts "A 批训练"
train_pair "sft $T $D947" "sft_s7 $T $D947 --seed 7"
train_pair "sft_d902 $T $D902" "n100 $T $D947 --limit 100"
train_pair "n200 $T $D947 --limit 200" "n450 $T $D947 --limit 450"
ts "A 批评测"
mapfile -t CA < <(curve sft)
group 8000 0.85 base15 $T "base15|-|$T|1|" "sft|$C/sft|$T|3|" "sft_s7|$C/sft_s7|$T|3|" "sft_d902|$C/sft_d902|$T|3|" \
      "n100|$C/n100|$T|1|" "n200|$C/n200|$T|1|" "n450|$C/n450|$T|1|" "${CA[@]}"
backup; progress "A 批完成"

# ---------------------------------------------------------------- B 批：调参
ts "B 批训练"
train_pair "lr1e4 $T $D947 --lr 1e-4" "lr4e4 $T $D947 --lr 4e-4"
train_pair "r64 $T $D947 --rank 64" "neft $T $D947 --neftune 5"
train_pair "ep1 $T $D947 --epochs 1" "ep3 $T $D947 --epochs 3"
ts "B 批评测"
mapfile -t CB < <(curve ep3)
group 8000 0.85 base15 $T "lr1e4|$C/lr1e4|$T|3|" "lr4e4|$C/lr4e4|$T|3|" "r64|$C/r64|$T|3|" "neft|$C/neft|$T|3|" \
      "ep1|$C/ep1|$T|3|" "ep3|$C/ep3|$T|3|" "${CB[@]}"
backup; progress "B 批完成"

# ---------------------------------------------------------------- C 批：扩展
ts "C 批训练"
train_pair "sft05 $S $D947" "full05 $S $D947 --full --lr 2e-5"
train_pair "q3sft $Q $D947" "dora $T $D947 --dora"
[ -f $C/dora/trainer_state.json ] && [ ! -f $C/dora-merged/config.json ] && python -m agent.merge_lora $T $C/dora $C/dora-merged
ts "C 批评测（底座不同，一个一个来）"
group 8000 0.85 base05 $S "base05|-|$S|1|" "sft05|$C/sft05|$S|3|" "sft05|$C/sft05|$S|1|--guard"
group 8000 0.85 q3base $Q "q3base|-|$Q|1|" "q3sft|$C/q3sft|$Q|3|"
[ -f $C/full05/config.json ] && group 8000 0.85 full05 $C/full05 "full05|-|$S|3|"
[ -f $C/dora-merged/config.json ] && group 8000 0.85 dora $C/dora-merged "dora|-|$T|3|"
backup; progress "C 批完成"

# ---------------------------------------------------------------- D：选最终模型
ts "D. 选最终模型"
python -m agent.repeat_stats 2>&1 | tee logs/repeat.md
read FINAL DATA FLAGS < <(python -c "import json; d=json.load(open('data/eval/repeat_dev.json')); print(d['final'], d['data_file'], d['train_flags'])")
if [ "$FINAL" = combo ]; then
  progress "最好的超参数和最好的数据不在同一个模型上：训练组合版（$DATA $FLAGS）"
  train combo $T $DATA $FLAGS
  if [[ "$FLAGS" == *--dora* ]]; then                        # DoRA 要先合并才能评测
    [ -f $C/combo-merged/config.json ] || python -m agent.merge_lora $T $C/combo $C/combo-merged
    group 8000 0.85 combo $C/combo-merged "combo|-|$T|3|"
  else
    group 8000 0.85 base15 $T "combo|$C/combo|$T|3|"
  fi
fi
echo "${FINAL:-sft}" > logs/final_model.txt
progress "最终 SFT 模型：${FINAL:-sft}（第 2 次开机的 DPO / GRPO 从它开始）"

# ---------------------------------------------------------------- 汇总 + 画图 + 打包
ts "汇总和画图"
{
  python -m agent.repeat_stats            # 再算一次（含组合版）
  python -m agent.report
  echo -e "\n### 进度和出错记录"; cat logs/progress.md
  echo -e "\n超时/卡住记录："; ls data/eval/hang_* 2>/dev/null || echo "无"
} 2>&1 | tee logs/summary.md
python -m agent.plot_training --ckpt $C
files=$(ls -d data/plots logs/summary.md logs/progress.md logs/full.log logs/train_*.log logs/final_model.txt logs/repeat.md \
         data/eval/summary.jsonl data/eval/repeat_dev.json data/eval/hang_* $C/*/trainer_state.json 2>/dev/null)
F=$(cat logs/final_model.txt)                               # 最终模型的 LoRA（几十 MB）也打进去，下载到本地就能用
[ -d $C/$F ] && cp -r $C/$F final_lora && rm -rf final_lora/checkpoint-* && files="$files final_lora"
tar -czf $W/results_full.tar.gz $files 2>/dev/null
rm -rf final_lora
[ -d /root/autodl-fs ] && cp $W/results_full.tar.gz $FS/
ls -la $W/results_full.tar.gz
