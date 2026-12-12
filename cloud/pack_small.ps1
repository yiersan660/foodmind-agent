# 只打包改过的代码（几百 KB），网页上直接拖进 JupyterLab 就行，不用网盘：
#   powershell -ExecutionPolicy Bypass -File cloud\pack_small.ps1
# 服务器上：cd /root/autodl-tmp/foodmind && tar -xzf ../foodmind_small.tar.gz
$ErrorActionPreference = "Stop"
$root = Get-Location
$zip = Join-Path $root "foodmind_small.tar.gz"
if (Test-Path $zip) { Remove-Item $zip }
tar -czf $zip --exclude=__pycache__ agent cloud data/train/hard45.json
"{0:N0} KB -> {1}" -f ((Get-Item $zip).Length / 1KB), $zip
