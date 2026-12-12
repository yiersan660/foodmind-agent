# 本机部署检查（约 35～45 分钟，不花钱）：本机量化后的 s2-all 考验证集里抽好的 50 道（“+ 全部程序”），
# 和服务器上考过的 3 次（s2-all-fix、g-s2-all、g2-s2-all）逐题对照：对错不同的比例和“正常波动”差不多 = 部署没问题
# 先运行 start_local.ps1 把 llama.cpp 服务开着（网页开不开都行；考试时别在网页里聊天，会抢同一个服务）
#   powershell -ExecutionPolicy Bypass -File eval_local.ps1
# 中途停了：重新运行会接着考（做过的题跳过）。结果：logs\local_agree.md
param(
  [string]$Tok = "D:\models\foodmind-s2",
  [int]$Port = 8080,
  [string]$Tag = "local-s2q8"
)
$ErrorActionPreference = "Continue"   # 外部程序往错误输出里打日志很常见，不当成失败；失败靠退出码判断
Set-Location $PSScriptRoot
$py = "D:\venvs\ft\Scripts\python.exe"
$env:CUDA_VISIBLE_DEVICES = "-1"        # 检索用的向量模型也不碰 NVIDIA 显卡
$env:TOKENIZERS_PARALLELISM = "false"

try { Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 -ErrorAction Stop | Out-Null }
catch { throw "llama.cpp 服务没开：先运行 start_local.ps1" }
$R = "data\eval_mt\results\dev"
foreach ($n in "s2-all-fix", "g-s2-all", "g2-s2-all") {
  if (-not (Test-Path "$R\$($n)__full.jsonl")) { throw "缺少服务器上的结果 $R\$($n)__full.jsonl：先把 dev_full.tar.gz 解压到项目文件夹" }
}

Write-Host "== 1/2 本机模型考 50 道（一道一道考，约 35～45 分钟）"
& $py -m agent.eval_mt run --split dev --quick --model "llamacpp:$($Tok)@http://127.0.0.1:$($Port)" --tag $Tag --protocol v2 --configs full --workers 1
if ($LASTEXITCODE) { throw "考试中断：重新运行本脚本会接着考" }

Write-Host "`n== 2/2 和服务器上的 3 次逐题对照"
& $py -m agent.eval_mt agree --split dev --quick --ref "s2-all-fix:full,g-s2-all:full,g2-s2-all:full" --new "$($Tag):full" --out logs\local_agree.md
Write-Host "`n结果存在 logs\local_agree.md"
