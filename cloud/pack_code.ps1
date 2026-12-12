# 只打包代码 + 训练数据（不含知识库），几 MB，用于更新云端：
#   powershell -ExecutionPolicy Bypass -File cloud\pack_code.ps1
# 服务器上：cd /root/autodl-tmp/foodmind && tar -xzf ../foodmind_code.tar.gz
$ErrorActionPreference = "Stop"
$root = Get-Location
$zip = Join-Path $root "foodmind_code.tar.gz"
if (Test-Path $zip) { Remove-Item $zip }
tar -czf $zip --exclude=__pycache__ agent cloud data/train/sft.jsonl data/train/splits.json data/lexicon
"{0:N1} MB -> {1}" -f ((Get-Item $zip).Length / 1MB), $zip
