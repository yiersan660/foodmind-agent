# 在你自己的电脑上运行（项目根目录）：把云端需要的代码和数据打成一个压缩包，传到 AutoDL。
#   powershell -ExecutionPolicy Bypass -File cloud\pack.ps1
$ErrorActionPreference = "Stop"
$root = Get-Location
$tmp = Join-Path $env:TEMP "foodmind_pack"
if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force }
New-Item -ItemType Directory $tmp | Out-Null
$items = @("agent", "cloud", "data\lexicon", "data\train",
           "data\processed\kb_merged.jsonl", "data\processed\curated_recipes.jsonl")
foreach ($it in $items) {
    $src = Join-Path $root $it
    if (-not (Test-Path $src)) { Write-Host "跳过（不存在）：$it"; continue }
    $dst = Join-Path $tmp $it
    New-Item -ItemType Directory (Split-Path $dst) -Force | Out-Null
    Copy-Item $src $dst -Recurse -Force
}
Get-ChildItem $tmp -Recurse -Include "__pycache__" -Directory | Remove-Item -Recurse -Force
# 用 Windows 自带的 tar 打包（PowerShell 自带的 Compress-Archive 打出的 zip 路径用反斜杠，Linux 解压会出错）
$zip = Join-Path $root "foodmind_cloud.tar.gz"
if (Test-Path $zip) { Remove-Item $zip }
tar -czf $zip -C $tmp agent cloud data
"{0:N1} MB -> {1}" -f ((Get-Item $zip).Length / 1MB), $zip
