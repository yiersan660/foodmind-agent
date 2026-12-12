# 一键启动本地 FoodMind：llama.cpp 服务只用 Intel 集显（不碰 NVIDIA 显卡，避免死机重启），再打开网页
#   powershell -ExecutionPolicy Bypass -File start_local.ps1
# 默认用第二阶段的 s2-all（交卷格式 v2）。换回第一阶段的 sft：
#   powershell -ExecutionPolicy Bypass -File start_local.ps1 -Model D:\llama\foodmind-sft-q8.gguf -Tok D:\models\foodmind-sft -Protocol v1
# 关闭：网页窗口按 Ctrl+C；llama.cpp 服务在另一个（最小化的）窗口里，关掉那个窗口即可
param(
  [string]$Model = "D:\llama\foodmind-s2-q8.gguf",
  [string]$Tok = "D:\models\foodmind-s2",
  [ValidateSet("v1", "v2")][string]$Protocol = "v2",   # 交卷格式：第二阶段的模型 v2，第一阶段的 sft 是 v1（格式选错，模型交不了卷）
  [string]$Nlu = "models\nlu_v1",                      # 输入理解小模型（规则 + 模型）；-Nlu "" 只用规则
  [int]$Port = 8080,
  [string]$Gpu = "Intel"                 # 用哪块显卡：Intel（默认）/ CPU
)
$ErrorActionPreference = "Continue"   # 外部程序往错误输出里打日志很常见，不当成失败；失败靠退出码判断
$server = if ($Gpu -eq "CPU") { "D:\llama\cpu\llama-server.exe" } else { "D:\llama\vulkan\llama-server.exe" }
if (-not (Test-Path $Model)) { throw "找不到模型 $Model：先运行 convert_local.ps1" }

if ($Gpu -ne "CPU") {
  # 按名字找 Intel 显卡的编号（不写死 0 号），只让 llama.cpp 看到这一块
  $list = & D:\llama\vulkan\llama-cli.exe --list-devices 2>&1 | Out-String
  $m = [regex]::Match($list, "Vulkan(\d+):\s*Intel")
  if (-not $m.Success) { throw "没找到 Intel 显卡：`n$list`n可以用 -Gpu CPU 改用 CPU" }
  $env:GGML_VK_VISIBLE_DEVICES = $m.Groups[1].Value
  Write-Host "使用 Intel 显卡：Vulkan$($m.Groups[1].Value)（NVIDIA 显卡对 llama.cpp 不可见）"
}

$up = $false
try { Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 -ErrorAction Stop | Out-Null; $up = $true } catch {}
if ($up) {
  Write-Host "llama.cpp 服务已经在运行（端口 $Port），直接用"
  # 已经在运行的服务载入的是不是这次要的模型？（换模型时最容易忘；问不到就不查）
  $loaded = $null
  try { $loaded = (Invoke-RestMethod "http://127.0.0.1:$Port/props" -TimeoutSec 2 -ErrorAction Stop).model_path } catch {}
  if ($loaded -and ((Split-Path $loaded -Leaf) -ne (Split-Path $Model -Leaf))) {
    throw "正在运行的服务载入的是 $($loaded)，不是 $($Model)：先关掉那个最小化的 llama.cpp 窗口，再重新运行本脚本"
  }
}
else {
  Write-Host "启动 llama.cpp 服务（窗口已最小化，里面能看到它的日志）…"
  Start-Process -FilePath $server -WindowStyle Minimized -ArgumentList @("-m", "`"$Model`"", "-c", "16384", "-np", "1", "-ngl", "99", "--port", "$Port")
  for ($i = 0; $i -lt 90; $i++) {
    try { Invoke-RestMethod "http://127.0.0.1:$Port/health" -TimeoutSec 2 -ErrorAction Stop | Out-Null; $up = $true; break } catch { Start-Sleep 1 }
    if ($i % 10 -eq 9) { Write-Host "  还在载入模型…（$($i + 1) 秒）" }
  }
  if (-not $up) { throw "llama.cpp 服务 90 秒没启动起来：看最小化的那个窗口里的报错" }
}
Write-Host "llama.cpp 服务就绪：http://127.0.0.1:$Port"

$env:FM_LLAMA = "$Tok@http://127.0.0.1:$Port"
$env:FM_PROTOCOL = $Protocol
if ($Nlu -and (Test-Path (Join-Path $PSScriptRoot $Nlu))) { $env:FM_NLU = $Nlu; Write-Host "输入理解：规则 + 小模型（$($Nlu)）" }
else { Remove-Item Env:FM_NLU -ErrorAction SilentlyContinue; Write-Host "输入理解：只用规则" }
Write-Host "模型：$($Model)；分词器：$($Tok)；交卷格式：$($Protocol)"
Remove-Item Env:FM_LOCAL -ErrorAction SilentlyContinue   # 不显示用 NVIDIA 跑的那个选项（这里已经禁用了 NVIDIA，选了也跑不了）
$env:CUDA_VISIBLE_DEVICES = "-1"           # 网页程序本身（检索用的向量模型）也不碰 NVIDIA 显卡
Set-Location $PSScriptRoot
Write-Host "打开网页后，在右侧「模型」里选：本地自研小模型（Intel 显卡，免费）"
& "D:\venvs\ft\Scripts\python.exe" app.py
