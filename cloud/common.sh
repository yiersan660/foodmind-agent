#!/bin/bash
# 公共设置：路径 + 启动/停止 vLLM 服务的函数（被其它脚本 source）
W=/root/autodl-tmp
M=$W/models
C=$W/ckpt
cd $W/foodmind
export HF_ENDPOINT=https://hf-mirror.com HF_HOME=$W/hf_cache
mkdir -p $C logs

start_vllm () {   # 用法：start_vllm <底座在服务里的名字> <底座目录> <显存占比> [名字=LoRA目录 ...]
  local bname=$1 base=$2 mem=$3; shift 3
  local loras=""
  [ $# -gt 0 ] && loras="--enable-lora --max-lora-rank 64 --max-loras 8 --lora-modules $*"
  stop_vllm
  nohup vllm serve $base --served-model-name $bname --gpu-memory-utilization $mem --max-model-len 16384 \
        --dtype bfloat16 $loras > logs/vllm.log 2>&1 &
  for i in $(seq 1 120); do
    curl -s localhost:8000/v1/models > /dev/null && { echo "vLLM 就绪：$base $*"; return 0; }
    sleep 5
  done
  echo "vLLM 启动失败，看 logs/vllm.log"; tail -20 logs/vllm.log; return 1
}
stop_vllm () { pkill -f "vllm serve" 2>/dev/null || true; sleep 5; }   # 没有在跑的服务时 pkill 返回 1，加 || true 免得 set -e 让脚本悄悄退出

evalm () {        # 用法：evalm <vLLM 里的模型名> <分词器目录> <划分> [题型] [其它参数，如 --guard]
  python -m agent.run_eval2 --model vllm:$1 --tokenizer $2 --split $3 --types ${4:-recommend,howto,mt} --workers 48 ${@:5} \
    2>&1 | tee -a logs/eval_$1_$3.log | tail -8
}

# ======== 新版（run_full.sh 用）：按端口开多个推理服务、并行队列、备份 ========
export LANG=C.UTF-8 LC_ALL=C.UTF-8
FS=/root/autodl-fs/foodmind_bk                     # 文件存储：和机器无关，同一地区换机器也能读到

serve () {        # 用法：serve <端口> <底座名字> <底座目录> <显存占比> [名字=LoRA目录 ...]；成功返回 0
  local port=$1 bname=$2 base=$3 mem=$4; shift 4
  local loras=""
  [ $# -gt 0 ] && loras="--enable-lora --max-lora-rank 64 --max-loras 12 --lora-modules $*"
  unserve $port
  nohup vllm serve $base --port $port --served-model-name $bname --gpu-memory-utilization $mem --max-model-len 16384 \
        --dtype bfloat16 $loras > logs/vllm_$port.log 2>&1 &
  local pid=$!
  disown $pid                                        # 不算作脚本的“后台任务”，否则后面的 wait 会一直等它
  for i in $(seq 1 120); do
    curl -s localhost:$port/v1/models > /dev/null && { echo "推理服务就绪（端口 $port）：$bname $*"; return 0; }
    kill -0 $pid 2>/dev/null || break                # 进程已经退出：不用再等
    sleep 5
  done
  echo "推理服务启动失败（端口 $port），日志最后 15 行："; tail -15 logs/vllm_$port.log; unserve $port; return 1
}
unserve () {      # 用法：unserve [端口]；不给端口 = 全部关掉
  if [ -n "$1" ]; then pkill -f "vllm serve.*--port $1 " 2>/dev/null || true
  else pkill -f "vllm serve" 2>/dev/null || true; fi
  sleep 8
}
alive () { curl -s localhost:$1/v1/models > /dev/null; }

runq () {         # 用法：runq <最多同时几个> "命令1" "命令2" …：排队并行执行，只等自己启动的这些
  local k=$1; shift
  local pids=() job
  for job in "$@"; do
    while [ $(nrun "${pids[@]}") -ge $k ]; do sleep 3; done
    eval "$job" & pids+=($!)
  done
  [ ${#pids[@]} -gt 0 ] && wait "${pids[@]}"
  return 0
}
nrun () { local c=0 p; for p in "$@"; do kill -0 $p 2>/dev/null && c=$((c+1)); done; echo $c; }

progress () {     # 用法：progress "文字"：记到 logs/progress.md（也复制到文件存储，机器挂了也能看到）
  echo "- $(date '+%m-%d %H:%M') $*" | tee -a logs/progress.md
  [ -d /root/autodl-fs ] && mkdir -p $FS && cp logs/progress.md $FS/ 2>/dev/null || true
}

backup () {       # 训练结果（最终模型，不含中间存档）+ 评测明细 + 日志 + 图 → 文件存储
  [ -d /root/autodl-fs ] || return 0
  mkdir -p $FS/ckpt $FS/eval $FS/logs $FS/plots
  for d in $C/*/; do
    n=$(basename $d)
    [ -f $d/trainer_state.json ] || continue
    case $n in smoke|*-merged) continue;; esac
    rsync -a --exclude 'checkpoint-*' $d $FS/ckpt/$n/
  done
  rsync -a data/eval/ $FS/eval/; rsync -a logs/ $FS/logs/
  [ -d data/plots ] && rsync -a data/plots/ $FS/plots/
  cp data/train/splits.json $FS/ 2>/dev/null || true
  echo "已备份到 $FS（$(du -sh $FS | cut -f1)）"
}

restore () {      # 新机器上：把文件存储里已有的结果拷回来（不覆盖本机已有的）
  [ -d $FS/ckpt ] || return 0
  echo "从文件存储恢复上次的结果…"
  mkdir -p $C data/eval
  for d in $FS/ckpt/*/; do [ -d "$d" ] || continue; n=$(basename "$d"); [ -d "$C/$n" ] || cp -r "$d" "$C/$n"; done
  rsync -a --ignore-existing $FS/eval/ data/eval/
  [ -f $FS/splits.json ] && cp $FS/splits.json data/train/splits.json
  [ -f $FS/progress.md ] && cp $FS/progress.md logs/progress.md
  echo "恢复完成：$(ls $C | tr '\n' ' ')"
}
