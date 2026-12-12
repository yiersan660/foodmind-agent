# 第一次用（只需做一次）：把自己训练的模型转换成 llama.cpp 能用的格式（全程只用 CPU，不碰 NVIDIA 显卡）
#   powershell -ExecutionPolicy Bypass -File convert_local.ps1
# 需要事先准备：
#   D:\llama\src     llama.cpp 源代码（发布页面的 Source code (zip) 解压到这里，里面有转换脚本）
#   D:\ckpt\s2-all   训练好的补丁（LoRA）；默认转第二阶段的 s2-all。转第一阶段的 sft：
#     … convert_local.ps1 -Lora D:\ckpt\sft -Merged D:\models\foodmind-sft -Out D:\llama\foodmind-sft-q8.gguf
param(
  [string]$Base = "D:\models\Qwen2.5-1.5B-Instruct",
  [string]$Lora = "D:\ckpt\s2-all",
  [string]$Merged = "D:\models\foodmind-s2",
  [string]$Out = "D:\llama\foodmind-s2-q8.gguf"
)
$ErrorActionPreference = "Continue"   # 外部程序往错误输出里打日志很常见，不当成失败；失败靠退出码判断
$py = "D:\venvs\ft\Scripts\python.exe"
$env:CUDA_VISIBLE_DEVICES = "-1"        # 只用 CPU（PowerShell 里设成空字符串等于删掉这个变量，所以用 -1）
Set-Location $PSScriptRoot

$conv = Get-ChildItem D:\llama\src -Recurse -Filter convert_hf_to_gguf.py | Select-Object -First 1
if (-not $conv) { throw "D:\llama\src 里找不到 convert_hf_to_gguf.py：先把 llama.cpp 源代码压缩包解压到 D:\llama\src" }
$src = $conv.DirectoryName
Write-Host "转换脚本：$($conv.FullName)"

Write-Host "`n== 1/3 合并补丁（约 2 分钟）"
if (Test-Path "$Merged\config.json") { Write-Host "已经合并过，跳过：$Merged" }
else { & $py -m agent.merge_lora $Base $Lora $Merged; if ($LASTEXITCODE) { throw "合并失败" } }
# 分词器文件直接用原模型的（保证和训练时一字不差；转换脚本也靠它识别分词方式）
Copy-Item "$Base\tokenizer.json", "$Base\tokenizer_config.json", "$Base\vocab.json", "$Base\merges.txt" -Destination $Merged -Force

Write-Host "`n== 2/3 安装转换需要的 Python 包（gguf 用源代码里自带的版本，保证和这个 llama.cpp 匹配）"
& $py -m pip install "$src\gguf-py" sentencepiece protobuf
if ($LASTEXITCODE) { throw "安装失败" }

Write-Host "`n== 3/3 转换并压缩成 8 位（约 1.6GB，几乎不损失质量）"
& $py $conv.FullName $Merged --outfile $Out --outtype q8_0
if ($LASTEXITCODE) { throw "转换失败" }
Get-Item $Out | Select-Object FullName, @{n="大小(GB)"; e={[math]::Round($_.Length / 1GB, 2)}}
Write-Host "`n完成。以后启动：powershell -ExecutionPolicy Bypass -File start_local.ps1"
Write-Host "第一次启动后检查一次词表（约 1 分钟）：& $py -m agent.check_llama --tok $Merged"
