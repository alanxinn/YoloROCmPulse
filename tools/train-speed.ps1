# train-speed.ps1 — yolov8n 训练速度验证：prefetch=True 与 prefetch=False 两组对比
# 逻辑：从 datasets\coco\train2017.txt 取前 64 张图片，在 COCO 根目录下生成带时间戳的
#       独立临时清单与 YAML（不触碰已有数据），然后依次运行两组 yolov8n 训练，
#       最后读取两份 results.csv 打印每轮与总耗时对比。
# 用法：
#   .\tools\train-speed.ps1                默认 build-windows-rocm-10.2.0，输出 runs\prefetch-test
#   .\tools\train-speed.ps1 -BuildDir build-windows-rocm-10.2.0 -OutDir runs\prefetch-test
# 建议在 VS 开发环境 PowerShell 中运行；普通 PowerShell 需先自行加载 vcvars 或
# WindowsEnvironment.ps1（脚本开头也会尝试加载构建目录中的 WindowsEnvironment.ps1）。
param(
    [string]$BuildDir = 'build-windows-rocm-10.2.0',
    [string]$OutDir = 'runs\prefetch-test',
    [int]$Images = 64
)

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
# 相对路径基于项目根解析；绝对路径原样使用（与 verify-n-train-win.ps1 一致）
$buildRoot = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $root $BuildDir }
$out = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $root $OutDir }

# ROCm/HIP DLL 环境（由构建生成；跟随所选构建目录）
$envFile = Join-Path $buildRoot 'WindowsEnvironment.ps1'
if (Test-Path $envFile) {
    . $envFile
} else {
    Write-Host "提示：未找到环境脚本 $envFile，假设当前终端已加载 ROCm 环境（或 VS 开发环境）。"
}

# yolo.exe 只取所选构建目录（与 SDK 运行时同目录，避免混用旧版本）
$yolo = Join-Path $buildRoot 'yolo.exe'
if (-not (Test-Path $yolo)) {
    Write-Host "缺少 yolo.exe：$yolo。请先构建所选目录：cmake --preset windows -B `"$BuildDir`"; cmake --build `"$BuildDir`" --target yolo"
    exit 1
}
$yolo = (Resolve-Path $yolo).Path

$weight = Join-Path $root 'weights\yolov8n.pt'
if (-not (Test-Path $weight)) { Write-Host "缺少预训练权重：$weight"; exit 1 }

$cocoRoot = Join-Path $root 'datasets\coco'
$srcList = Join-Path $cocoRoot 'train2017.txt'
if (-not (Test-Path $srcList)) { Write-Host "缺少数据清单：$srcList"; exit 1 }

# 时间戳临时目录：每次运行独立，带时间戳，不覆盖已有数据；放在 COCO 根目录内，
# 清单行用 ../images/train2017/xxx.jpg 形式。原因：程序把清单中的相对路径按
# 清单文件所在目录解析（scan: p.parent_path()/line），若写成 ./xxx.jpg 且清单在
# 独立目录，图片与标签都会解析到临时目录而找不到文件；../images/... 形式下
# 图片解析为 datasets\coco\images\train2017\*.jpg，标签经 labelPath 的 images→labels
# 替换解析为 datasets\coco\labels\train2017\*.txt，均正确。
$ts = Get-Date -Format 'yyyyMMdd-HHmmss'
$tmp = Join-Path $cocoRoot "speed64-$ts"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
Write-Host "临时目录：$tmp"

# 取前 N 行并改写为 ../images/train2017/xxx.jpg 形式（train/val 共用：val=False 不做验证，
# 但数据集加载要求 val 非空）
$lines = Get-Content $srcList -TotalCount $Images | Where-Object { $_.Trim() -ne '' }
if ($lines.Count -lt $Images) { Write-Host "清单行数不足：$($lines.Count) < $Images"; exit 1 }
$tmpLines = $lines | ForEach-Object { '../images/train2017/' + (Split-Path $_ -Leaf) }
[System.IO.File]::WriteAllLines((Join-Path $tmp 'train.txt'), $tmpLines)
[System.IO.File]::WriteAllLines((Join-Path $tmp 'val.txt'), $tmpLines)

# 生成 YAML：path 指向 COCO 根目录（绝对），train/val 指向临时清单绝对路径
$cocoNames = @('person','bicycle','car','motorcycle','airplane','bus','train','truck','boat',
    'traffic light','fire hydrant','stop sign','parking meter','bench','bird','cat','dog','horse',
    'sheep','cow','elephant','bear','zebra','giraffe','backpack','umbrella','handbag','tie',
    'suitcase','frisbee','skis','snowboard','sports ball','kite','baseball bat','baseball glove',
    'skateboard','surfboard','tennis racket','bottle','wine glass','cup','fork','knife','spoon',
    'bowl','banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut',
    'cake','chair','couch','potted plant','bed','dining table','toilet','tv','laptop','mouse',
    'remote','keyboard','cell phone','microwave','oven','toaster','sink','refrigerator','book',
    'clock','vase','scissors','teddy bear','hair drier','toothbrush')
$yamlPath = Join-Path $tmp 'coco-speed64.yaml'
$yaml = @(
    "# 由 tools\train-speed.ps1 生成（$ts），仅用于 64 图训练速度对比",
    "path: $($cocoRoot -replace '\\', '/')",
    "train: $((Join-Path $tmp 'train.txt') -replace '\\', '/')",
    "val: $((Join-Path $tmp 'val.txt') -replace '\\', '/')",
    'nc: 80',
    'names:'
) + ($cocoNames | ForEach-Object { "  - $_" })
[System.IO.File]::WriteAllLines($yamlPath, $yaml)

# 输出目录：runs\prefetch-test\<时间戳>\prefetch-on\prefetch-on / prefetch-off\prefetch-off
# （训练器按 project/name 建目录，见 src/train/engine.hpp：dir = project / name）
$runRoot = Join-Path $out $ts
$common = @('detect', 'train', "model=weights\yolov8n.pt", "data=$yamlPath",
    'epochs=3', 'batch=4', 'imgsz=640', 'device=0', 'seed=42',
    'optimizer=AdamW', 'lr0=0.0001', 'amp=True', 'augment=True',
    'mosaic=1', 'mixup=0', 'close_mosaic=0', 'val=False', 'save=False', 'workers=8',
    'exist_ok=True')

function Invoke-Train([string]$name, [bool]$prefetch) {
    $proj = Join-Path $runRoot $name
    $log = Join-Path $runRoot "$name.log"
    Write-Host "`n==== 训练 $name (prefetch=$prefetch) 输出: $proj ===="
    # 注意：不能用 ">" 重定向（Windows PowerShell 5.1 会写成 UTF-16）；数组参数必须 @splatting
    $args2 = $common + @("project=$proj", "name=$name", "prefetch=$($prefetch.ToString())")
    $outLines = & $yolo @args2 2>&1
    $rc = $LASTEXITCODE
    [System.IO.File]::WriteAllLines($log, @($outLines | ForEach-Object { "$_" }), (New-Object System.Text.UTF8Encoding($false)))
    if ($rc -ne 0) {
        Write-Host "$name 训练失败（退出码 $rc），日志尾部：$log"
        Get-Content $log -Tail 5 | ForEach-Object { Write-Host $_ }
        exit 1
    }
    # 训练器实际写入 <project>/<name>/results.csv（engine.hpp: dir = project / name），
    # 此处传入了 project 与 name，故读取路径需再拼一层 $name
    # （PowerShell 5.1 的 Join-Path 只支持两个路径参数，需嵌套拼接）
    return (Join-Path (Join-Path $proj $name) 'results.csv')
}

$csvOn = Invoke-Train 'prefetch-on' $true
$csvOff = Invoke-Train 'prefetch-off' $false

# 读取两份 results.csv 打印耗时对比（按列名 seconds 精确定位；results.csv 表头由
# src/train/engine.hpp 生成，固定含 seconds 列。脚本设置了 ErrorActionPreference=Continue，
# throw 不会终止执行，故缺列时用 exit 1 直接退出，避免误取其他列或继续输出对比）
function Get-TrainTimes([string]$csv) {
    $rows = @(Import-Csv -Path $csv)
    if ($rows.Count -eq 0) { return @() }
    $col = $rows[0].PSObject.Properties.Name | Where-Object { $_ -eq 'seconds' } | Select-Object -First 1
    if (-not $col) { Write-Host "results.csv 缺少 seconds 列：$csv"; exit 1 }
    return @($rows | ForEach-Object { [double]($_.$col) })
}

$tOn = Get-TrainTimes $csvOn
$tOff = Get-TrainTimes $csvOff
if ($tOn.Count -eq 0 -or $tOff.Count -eq 0) { Write-Host 'results.csv 缺失或为空，无法对比'; exit 1 }

Write-Host "`n==== 耗时对比（秒/轮）===="
Write-Host ('{0,-8} {1,12} {2,12} {3,10}' -f 'epoch', 'prefetch-on', 'prefetch-off', 'diff')
$n = [Math]::Min($tOn.Count, $tOff.Count)
for ($i = 0; $i -lt $n; $i++) {
    Write-Host ('{0,-8} {1,12:F3} {2,12:F3} {3,10:F3}' -f ($i + 1), $tOn[$i], $tOff[$i], ($tOn[$i] - $tOff[$i]))
}
$sumOn = ($tOn | Measure-Object -Sum).Sum
$sumOff = ($tOff | Measure-Object -Sum).Sum
Write-Host ('{0,-8} {1,12:F3} {2,12:F3} {3,10:F3}' -f 'total', $sumOn, $sumOff, ($sumOn - $sumOff))
Write-Host ("prefetch 提速：{0:P1}（on 相对 off）" -f (($sumOff - $sumOn) / $sumOff))
Write-Host "临时清单/YAML 保留在 $tmp，可自行删除。"
