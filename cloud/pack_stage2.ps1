# 第二阶段：打包代码 + 第二阶段训练数据 + 多轮评测集（验证集、测试集），用于更新云端（服务器上已有知识库和模型）：
#   powershell -ExecutionPolicy Bypass -File cloud\pack_stage2.ps1
# 服务器上：cd /root/autodl-tmp/foodmind && tar -xzf ../foodmind_stage2.tar.gz
$ErrorActionPreference = "Stop"
$root = Get-Location
$zip = Join-Path $root "foodmind_stage2.tar.gz"
if (Test-Path $zip) { Remove-Item $zip }
$files = @("agent", "cloud", "data/lexicon", "data/train/splits.json",
           "data/train/sft2_250.jsonl", "data/train/sft2_500.jsonl", "data/train/sft2_1000.jsonl", "data/train/sft2_all.jsonl")
foreach ($s in @("dev", "test")) {
  foreach ($f in @("convs.jsonl", "questions.jsonl", "meta.json", "summary.md", "quick.json")) {
    $p = "data/eval_mt/$s/$f"
    if (Test-Path $p) { $files += $p }
  }
}
foreach ($f in $files) { if (-not (Test-Path $f)) { throw "Missing: $f (run this from the project root folder)" } }
tar -czf $zip --exclude=__pycache__ @files
"{0:N1} MB -> {1}" -f ((Get-Item $zip).Length / 1MB), $zip
