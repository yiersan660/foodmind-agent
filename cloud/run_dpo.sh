#!/bin/bash
# DPO（在 s2-all 的基础上）。题目 = 训练数据里“老师答对、模型学过”的 3054 轮（data/eval_mt/train，agent/gen/dpo_split.py 导出，本地上传）。
#   bash cloud/run_dpo.sh try      试跑（约 5 分钟）：60 道题 × 2 遍 → 量速度、估全部要多久；看存下的消息、截断、配对能不能跑通
#   bash cloud/run_dpo.sh sample   让 s2-all 自己答题：每题 4 遍，随机性 0.8，“+ 状态卡”考法（tmux 里跑；断了重跑同一条命令，做完的会跳过）
#   bash cloud/run_dpo.sh pairs    配对（“好”= 老师的回答，“差”= 模型答错的）→ data/train/dpo3.jsonl + dpo3_summary.md
#                                  + dpo3_audit.jsonl.xz（全部配对的这一轮问答，下载到本地给 Haiku 评审：python -m agent.dpo_judge run …）
#   bash cloud/run_dpo.sh filter   上传 Haiku 评审结果 data/train/dpo3_judged.jsonl 后：只留 Haiku 也选“好”的 → data/train/dpo3f.jsonl（训练用）
#   bash cloud/run_dpo.sh check    开训前检查（约 15 分钟）→ logs/dpo_check.md：格式、开头差距≈0、显存、速度和总时间、损失方向
#   bash cloud/run_dpo.sh train    训练：DPO 种子 0、种子 1，对照组（只学“好”的回答）；做完一个备份一个；断了重跑同一条命令，做完的会跳过
#   bash cloud/run_dpo.sh select   验证集：初选（DPO 8 个存档、对照组 4 个存档各考 1 遍“+ 状态卡”）→ 关卡（s2-all / 最好的 DPO / 最好的对照组
#                                  在同一个推理服务里：“+ 状态卡”各 3 遍、“+ 全部程序”各 1 遍）→ logs/dpo_gate.md
#   bash cloud/run_dpo.sh v2       改进实验：普通训练损失权重 0.2 → 1.0、只训 1 轮（训练 → 初选 2 个存档 → 关卡，同一套标准）→ logs/dpo_gate_v2.md
#   bash cloud/run_dpo.sh test     测试集正式考试（只考一次，--final）：原版、sft、s2-all、s2-all 换种子、DPO、对照组挂在同一个推理服务里
#                                  → logs/evalmt_report_test.md、logs/test_compare.md、给 Sonnet 评的 data/eval_mt/judge_test_in.jsonl.xz
# 训练：在 s2-all 的 LoRA 上接着训（关掉 dropout），DPO 强度 0.1，学习率 2e-5，保留 0.2 的普通训练损失，2 轮，每半轮存档，长度 16384
set -o pipefail
source /root/autodl-tmp/foodmind/cloud/common.sh
T=$M/Qwen2.5-1.5B-Instruct
TAG=s2-all-t08
DATA=data/train/dpo3f.jsonl                                  # 训练用的配对（过滤后）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True     # 训练长短不一的序列：减少显存碎片（第二阶段训练时见过碎片导致的显存告警）

sample_rep () {   # sample_rep <名字> <第几遍> [其它参数]：s2-all 答训练题（评测程序不用显卡，模型在 vLLM 里）
  local tag=$1 rep=$2; shift 2
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_URL=http://127.0.0.1:8000 \
    python -m agent.eval_mt run --split train --model vllm:s2-all --tokenizer $T --tag $tag --protocol v2 --configs card \
      --workers 32 --temperature 0.8 --save-msgs --rep $rep "$@" >> logs/dpo_sample_$tag.log 2>&1
  tail -2 logs/dpo_sample_$tag.log
}

evaldev () {      # evaldev <推理服务里的模型名> <考法> [其它参数]：验证集评测（和 run_stage2.sh 的 evalrun 一样的设置：32 路并发、v2、做过的题跳过）
  local n=$1 cfg=$2; shift 2
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_URL=http://127.0.0.1:8000 \
    python -m agent.eval_mt run --split dev --model vllm:$n --tokenizer $T --tag $n --protocol v2 --configs $cfg --workers 32 "$@" \
    >> logs/evalmt_$n.log 2>&1
  tail -1 logs/evalmt_$n.log
}

evaltest () {     # evaltest <推理服务里的模型名> <协议 v1|v2> <考法> [其它参数]：测试集（--final：每次都记到 data/eval_mt/test_runs.log）
  local n=$1 proto=$2 cfg=$3; shift 3
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false VLLM_URL=http://127.0.0.1:8000 \
    python -m agent.eval_mt run --split test --final --model vllm:$n --tokenizer $T --tag $n --protocol $proto --configs $cfg --workers 32 "$@" \
    >> logs/evaltest_$n.log 2>&1
  tail -1 logs/evaltest_$n.log
}

pick_path () {    # pick_path <dpo|ctrl|v2>：初选挑出的存档目录
  python -c "import json;print(json.load(open('logs/dpo_pick_$1.json'))['path'])"
}

need () {
  [ -f $C/s2-all/trainer_state.json ] || { echo "s2-all 不在 $C/s2-all"; exit 1; }
  [ -f data/eval_mt/train/questions.jsonl ] || { echo "没有训练题目：先上传解压 foodmind_dpo_data.tar.xz"; exit 1; }
}

case ${1:-try} in
  try)
    need
    python -m agent.tests.test_dpo | tail -1 || { echo "DPO 数据流程测试没过"; exit 1; }
    R=data/eval_mt/results/train
    rm -f $R/dpotry*__card.jsonl
    serve 8000 base $T 0.85 s2-all=$C/s2-all || exit 1
    t0=$(date +%s)
    runq 2 "sample_rep dpotry 1 --limit 60" "sample_rep dpotry 2 --limit 60"
    t1=$(date +%s)
    unserve
    python - <<PY
import json, glob
rows = [json.loads(l) for p in sorted(glob.glob("$R/dpotry*__card.jsonl")) for l in open(p, encoding="utf-8")]
n = len(rows)
err = sum(bool(r.get("error")) for r in rows)
secs = $t1 - $t0
print(f"试跑 {n} 次回答用了 {secs} 秒（2 遍同时跑，每遍 32 路并发）；出错 {err}；截断 {sum(bool(r.get('truncated')) for r in rows)}；"
      f"提示词被删 {sum(bool(r.get('prompt_cut')) for r in rows)}；答对 {sum(bool(r['ok']) for r in rows)}")
print(f"全部 3054 道 × 4 遍 = 12216 次，估计 {secs / max(1, n) * 12216 / 3600:.1f} 小时")
ok = [r for r in rows if not r.get("error")]
r = ok[0] if ok else rows[0]
print("存下的字段：", sorted(k for k in r if k in ("user_msgs", "turn_msgs", "truncated", "prompt_cut", "rep", "temperature", "sent")))
print("第一条回答的开头：", (r.get("turn_msgs") or [{}])[0].get("content", "")[:120].replace("\n", " "))
same = sum(1 for a in rows if a["rep"] == 1 for b in rows if b["rep"] == 2 and b["qid"] == a["qid"] and a.get("answer") == b.get("answer"))
print(f"同一道题两遍回答完全一样的：{same} / {n // 2}（随机性 0.8 下应该很少）")
PY
    python -m agent.dpo_pairs --tag dpotry --tokenizer $T --out dpotry --audit 5 --cls-cap 1 --teacher-cap 1 2>&1 | tail -25   # 试跑只看流程通不通（题少，不限额）
    ;;
  sample)
    need
    serve 8000 base $T 0.85 s2-all=$C/s2-all || exit 1
    progress "开始：s2-all 答训练题（4 遍，随机性 0.8）"
    t0=$(date +%s)
    runq 2 "sample_rep $TAG 1" "sample_rep $TAG 2" "sample_rep $TAG 3" "sample_rep $TAG 4"
    progress "✅ 答题完成，用时 $(( ($(date +%s) - t0) / 60 )) 分钟"
    grep -c '"error": "[^"]' data/eval_mt/results/train/$TAG*__card.jsonl
    unserve
    bash cloud/run_dpo.sh pairs
    ;;
  pairs)
    python -m agent.eval_mt teacher --split train 2>&1 | tail -3        # 老师的回答按现在的规则打分（老师当“好”的前提：它要是对的）
    python -m agent.dpo_pairs --tag $TAG --tokenizer $T --chosen teacher --audit 0 --out dpo3 2>&1 | tee logs/dpo_pairs.md
    progress "配对完成：$(grep -o '\*\*[0-9]* 对\*\*' logs/dpo_pairs.md)"
    xz -9 -T4 -kf data/train/dpo3_audit.jsonl
    ls -la data/train/dpo3*
    backup; mkdir -p $FS && cp data/train/dpo3.jsonl data/train/dpo3_summary.md data/train/dpo3_audit.jsonl.xz $FS/ 2>/dev/null || true
    ;;
  filter)
    [ -f data/train/dpo3_judged.jsonl ] || { echo "先把本地的 Haiku 评审结果 dpo3_judged.jsonl 上传到 data/train/"; exit 1; }
    python -m agent.dpo_judge filter --pairs data/train/dpo3.jsonl --judged data/train/dpo3_judged.jsonl --out $DATA 2>&1 | tee logs/dpo_filter.md
    progress "过滤完成：$(head -1 logs/dpo_filter.md)"
    ;;
  check)
    D=${CHECK_DATA:-$DATA}                                     # 过滤前也可以先查：CHECK_DATA=data/train/dpo2.jsonl bash cloud/run_dpo.sh check
    [ -f $D ] || { echo "还没有 $D（先 pairs / filter）"; exit 1; }
    python -m agent.check_dpo --model $T --init $C/s2-all --data $D 2>&1 | tee logs/dpo_check.log
    ;;
  train)
    grep -q "全部通过" logs/dpo_check.md 2>/dev/null || { echo "还没做开训前检查，或者没通过：先 bash cloud/run_dpo.sh check，把报告发给我确认"; exit 1; }
    grep -q "数据：$DATA" logs/dpo_check.md || { echo "开训前检查查的不是 $DATA（换了数据要重新 check）"; exit 1; }
    for job in "dpo-s0 --mode dpo --seed 0" "dpo-s1 --mode dpo --seed 1" "dpo-ctrl --mode sft --seed 0"; do
      set -- $job; n=$1; shift
      if [ -f $C/$n/trainer_state.json ]; then echo "跳过 $n（已完成）"; continue; fi
      rm -rf $C/$n
      progress "开始训练 $n（$*）"
      python -m agent.train_dpo2 --model $T --init $C/s2-all --data $DATA --ref-cache ${DATA%.jsonl}_ref.json --out $C/$n "$@" > logs/train_$n.log 2>&1
      if [ -f $C/$n/trainer_state.json ]; then
        progress "✅ $n 完成（$(grep -o '完成.*' logs/train_$n.log | tail -1)）"; backup
      else
        progress "❌ $n 失败，日志最后几行："; tail -8 logs/train_$n.log | tee -a logs/progress.md
      fi
    done
    mkdir -p $FS && cp ${DATA%.jsonl}_ref.json $FS/ 2>/dev/null || true
    ;;
  select)
    for n in dpo-s0 dpo-s1 dpo-ctrl; do [ -f $C/$n/trainer_state.json ] || { echo "$n 还没训完"; exit 1; }; done
    DPO_KV="$(python -m agent.ckpts $C/dpo-s0 dpos0) $(python -m agent.ckpts $C/dpo-s1 dpos1)"
    CTRL_KV="$(python -m agent.ckpts $C/dpo-ctrl ctrl)"
    progress "开始：DPO 验证集初选"
    # ① 初选：DPO 两个种子各 4 个存档、对照组 4 个存档，各考 1 遍“+ 状态卡”（各自在一个推理服务里）
    for fam in dpo ctrl; do
      [ $fam = dpo ] && KV="$DPO_KV" || KV="$CTRL_KV"
      serve 8000 base $T 0.85 $KV || exit 1
      todo=(); for kv in $KV; do todo+=("evaldev ${kv%%=*} card"); done
      runq 3 "${todo[@]}"
      unserve
      python -m agent.dpo_select pick --kv "$KV" --label $fam | tee -a logs/dpo_select.log
    done
    BD=$(python -c "import json;d=json.load(open('logs/dpo_pick_dpo.json'));print(d['best']+'='+d['path'])")
    BC=$(python -c "import json;d=json.load(open('logs/dpo_pick_ctrl.json'));print(d['best']+'='+d['path'])")
    progress "初选：DPO 最好的 ${BD%%=*}，对照组最好的 ${BC%%=*}"
    # ② 关卡：三个模型挂在同一个推理服务里，每一批三个同时考（设置对称）
    serve 8000 base $T 0.85 s2-all=$C/s2-all $BD $BC || exit 1
    for rep in 1 2 3; do
      runq 3 "evaldev s2-all card --tag g-s2-all --rep $rep" "evaldev ${BD%%=*} card --tag g-dpo --rep $rep" "evaldev ${BC%%=*} card --tag g-ctrl --rep $rep"
    done
    runq 3 "evaldev s2-all full --tag g-s2-all" "evaldev ${BD%%=*} full --tag g-dpo" "evaldev ${BC%%=*} full --tag g-ctrl"
    unserve
    python -m agent.dpo_select gate | tee -a logs/dpo_select.log
    progress "DPO 关卡（规则部分）完成（logs/dpo_gate.md）：$(grep -o '结论：[^*]*' logs/dpo_gate.md)"
    python -m agent.dpo_judge gate-export && xz -9 -kf data/eval_mt/judge_gate_in.jsonl     # 关卡的 Haiku 评审：下载到本地跑
    ls -la data/eval_mt/judge_gate_in.jsonl.xz
    backup; rsync -a data/eval_mt/results/ $FS/eval_mt_results/ 2>/dev/null || true; cp logs/dpo_gate.md logs/dpo_pick_*.json $FS/ 2>/dev/null || true
    ;;
  v2)
    # 改进实验：针对“好回答的概率也被一起压低”（似然位移）和“学得太快”，只改两处：普通训练损失权重 1.0、只训 1 轮
    grep -q "数据：$DATA" logs/dpo_check.md && grep -q "全部通过" logs/dpo_check.md || { echo "先在 $DATA 上做开训前检查"; exit 1; }
    for n in s2-all dpo-ctrl; do [ -d $C/$n ] || { echo "$C/$n 不在"; exit 1; }; done
    if [ ! -f $C/dpo-v2/trainer_state.json ]; then
      rm -rf $C/dpo-v2
      progress "开始训练 dpo-v2（普通训练损失权重 1.0，1 轮）"
      python -m agent.train_dpo2 --model $T --init $C/s2-all --data $DATA --ref-cache ${DATA%.jsonl}_ref.json --out $C/dpo-v2 \
        --sft-alpha 1.0 --epochs 1 --seed 0 > logs/train_dpo-v2.log 2>&1
      [ -f $C/dpo-v2/trainer_state.json ] || { progress "❌ dpo-v2 失败"; tail -8 logs/train_dpo-v2.log | tee -a logs/progress.md; exit 1; }
      progress "✅ dpo-v2 完成（$(grep -o '完成.*' logs/train_dpo-v2.log | tail -1)）"; backup
    fi
    cat $C/dpo-v2/val.jsonl
    # 初选：2 个存档（0.5 轮、1 轮）各考 1 遍“+ 状态卡”
    V2_KV="$(python -m agent.ckpts $C/dpo-v2 dpov2)"
    serve 8000 base $T 0.85 $V2_KV || exit 1
    todo=(); for kv in $V2_KV; do todo+=("evaldev ${kv%%=*} card"); done
    runq 3 "${todo[@]}"
    unserve
    python -m agent.dpo_select pick --kv "$V2_KV" --label v2 | tee -a logs/dpo_select.log
    BV=$(python -c "import json;d=json.load(open('logs/dpo_pick_v2.json'));print(d['best']+'='+d['path'])")
    BC="ctrl=$(pick_path ctrl)"
    progress "dpo-v2 初选：${BV%%=*}"
    # 关卡：s2-all、dpo-v2、对照组挂在同一个推理服务里（新的名字 g2-*，不和上一次的 g-* 混）
    serve 8000 base $T 0.85 s2-all=$C/s2-all $BV $BC || exit 1
    for rep in 1 2 3; do
      runq 3 "evaldev s2-all card --tag g2-s2-all --rep $rep" "evaldev ${BV%%=*} card --tag g2-dpo --rep $rep" "evaldev ctrl card --tag g2-ctrl --rep $rep"
    done
    runq 3 "evaldev s2-all full --tag g2-s2-all" "evaldev ${BV%%=*} full --tag g2-dpo" "evaldev ctrl full --tag g2-ctrl"
    unserve
    python -m agent.dpo_select gate --base g2-s2-all --dpo g2-dpo --ctrl g2-ctrl --out logs/dpo_gate_v2.md --val $(dirname ${BV#*=})/val.jsonl | tee -a logs/dpo_select.log
    progress "dpo-v2 关卡完成（logs/dpo_gate_v2.md）：$(grep -o '结论：[^*]*' logs/dpo_gate_v2.md)"
    python -m agent.dpo_judge gate-export --dpo g2-dpo --base g2-s2-all --out data/eval_mt/judge_gate_v2_in.jsonl && xz -9 -kf data/eval_mt/judge_gate_v2_in.jsonl
    backup; rsync -a data/eval_mt/results/ $FS/eval_mt_results/ 2>/dev/null || true; cp logs/dpo_gate_v2.md logs/dpo_pick_v2.json $FS/ 2>/dev/null || true
    ;;
  test)
    # 测试集正式考试（只考一次）。DPO 按事先定好的规则：改进版过了关卡就用改进版，否则用第一版的最好存档
    if grep -q "DPO 过关" logs/dpo_gate_v2.md 2>/dev/null; then DPO=$(pick_path v2); DPO_WHO="改进版 dpo-v2"
    else DPO=$(pick_path dpo); DPO_WHO="第一版（改进版没过关或没做）"; fi
    CTRL=$(pick_path ctrl)
    for d in $C/sft $C/s2-all $C/s2-all-seed7 $DPO $CTRL; do [ -f $d/adapter_config.json ] || { echo "$d 没有 LoRA"; exit 1; }; done
    progress "开始：测试集正式考试（DPO 用 $DPO_WHO：$DPO）"
    t0=$(date +%s)
    serve 8000 base $T 0.85 sft=$C/sft s2-all=$C/s2-all s2-all-seed7=$C/s2-all-seed7 dpo=$DPO ctrl=$CTRL || exit 1
    python -m agent.eval_mt teacher --split test --final 2>&1 | tail -3
    # 每一批三个同时考；主结论要比的放在同一批：s2-all 和 DPO 的“+ 状态卡”3 遍、s2-all / sft / 原版的“+ 全部程序”
    runq 3 "evaltest s2-all v2 card --rep 1" "evaltest dpo v2 card --rep 1" "evaltest base v2 card"
    runq 3 "evaltest s2-all v2 card --rep 2" "evaltest dpo v2 card --rep 2" "evaltest sft v1 card"
    runq 3 "evaltest s2-all v2 card --rep 3" "evaltest dpo v2 card --rep 3" "evaltest s2-all-seed7 v2 card"
    runq 3 "evaltest s2-all v2 full" "evaltest sft v1 full" "evaltest base v2 full"
    runq 3 "evaltest dpo v2 full" "evaltest ctrl v2 full" "evaltest s2-all-seed7 v2 full"
    runq 3 "evaltest ctrl v2 card" "evaltest base v2 bare" "evaltest sft v1 bare"
    runq 3 "evaltest s2-all v2 bare"
    unserve
    progress "✅ 测试集考完，用时 $(( ($(date +%s) - t0) / 60 )) 分钟"
    grep -c '"error": "[^"]' data/eval_mt/results/test/*.jsonl
    python -m agent.eval_mt report --split test > logs/evalmt_report_test.md 2>&1
    { echo "# 测试集：事先写定的三条主结论"; echo
      echo "## ① s2-all vs sft（+ 全部程序）"; python -m agent.eval_mt compare --split test --a s2-all:full --b sft:full; echo
      echo "## ② s2-all vs 原版（+ 全部程序）"; python -m agent.eval_mt compare --split test --a s2-all:full --b base:full; echo
      echo "## ③ DPO（$DPO_WHO）vs s2-all（+ 状态卡，3 遍平均）"; python -m agent.eval_mt compare --split test --a dpo:card --b s2-all:card --avg; echo
      echo "# 参考比较（不算主结论）"; echo
      for pair in "ctrl:card s2-all:card" "ctrl:full s2-all:full" "dpo:full s2-all:full" "s2-all-seed7:card s2-all:card" "s2-all:card sft:card" "s2-all:bare sft:bare"; do
        set -- $pair; python -m agent.eval_mt compare --split test --a $1 --b $2; echo
      done; } 2>&1 | tee logs/test_compare.md
    python -m agent.dpo_judge gate-export --split test --dpo s2-all --base sft --out data/eval_mt/judge_test_in.jsonl && xz -9 -kf data/eval_mt/judge_test_in.jsonl
    backup; rsync -a data/eval_mt/results/ $FS/eval_mt_results/ 2>/dev/null || true; cp logs/evalmt_report_test.md logs/test_compare.md data/eval_mt/test_runs.log $FS/ 2>/dev/null || true
    ;;
  *) echo "用法：bash cloud/run_dpo.sh try | sample | pairs | filter | check | train | select | v2 | test"; exit 1 ;;
esac
