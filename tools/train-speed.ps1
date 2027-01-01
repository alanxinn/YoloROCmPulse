# COCO Detect training benchmark. Use -CheckData separately from final timings.
# .\tools\train-speed.ps1 -Compare all -Batch 8 -Images 256 -Repeat 3 -ProfileStages
param(
    [string]$BuildDir = 'build-windows-rocm-10.2.0',
    [string]$OutDir = 'runs\prefetch-test',
    [ValidateRange(1,1000000)][int]$Images = 64,
    [string]$Model = 'weights\yolov8n.pt',
    [ValidateRange(1,65536)][int]$Batch = 4,
    [ValidateSet('fp16','fp32','bf16')][string]$Amp = 'fp16',
    [ValidateRange(1,100000)][int]$Epochs = 3,
    [ValidateRange(0,99999)][int]$SkipEpochs = 1,
    [ValidateRange(1,1000)][int]$Repeat = 1,
    [ValidateSet('prefetch','gemm','tal','both','all','loader','pipeline','gpu','split','tune','stages','native','graph','hotspots','weightgrad','features','phase2','wmma','optimized')][string]$Compare = 'prefetch',
    [ValidateRange(1,1000000)][int]$SplitKBudget = 64,
    [ValidateRange(0,1000000)][int]$LayerInterval = 0,
    [ValidateRange(1,1024)][int[]]$BatchSizes = @(4,8,16,24,32,48,64),
    [ValidateRange(1,1024)][int[]]$ThreadCounts = @(4,6,8),
    [ValidateRange(1,1024)][int]$LoaderWorkers = 8,
    [switch]$ProfileStages,
    [switch]$CheckData
)
$overrideLoaderWorkers = $PSBoundParameters.ContainsKey('LoaderWorkers')
if ($Compare -eq 'wmma' -and $Amp -ne 'fp16') { throw 'WMMA comparison requires -Amp fp16' }
if ($SkipEpochs -ge $Epochs) { throw 'SkipEpochs must be smaller than Epochs' }
if ($Compare -eq 'tune' -and $CheckData) { throw 'Compare fingerprints at fixed batch size only' }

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
if ($Model -like '*.pt' -and -not (Test-Path -LiteralPath $Model -PathType Leaf)) {
    if ([IO.Path]::IsPathRooted($Model) -or -not (Test-Path -LiteralPath (Join-Path 'weights' $Model) -PathType Leaf)) {
        throw "Missing weights: $Model"
    }
}

$cocoRoot = Join-Path $root 'datasets\coco'
$srcList = Join-Path $cocoRoot 'train2017.txt'
if (-not (Test-Path $srcList)) { Write-Host "缺少数据清单：$srcList"; exit 1 }

# 时间戳临时目录：每次运行独立，带时间戳，不覆盖已有数据；放在 COCO 根目录内，
# 清单行用 ../images/train2017/xxx.jpg 形式。原因：程序把清单中的相对路径按
# 清单文件所在目录解析（scan: p.parent_path()/line），若写成 ./xxx.jpg 且清单在
# 独立目录，图片与标签都会解析到临时目录而找不到文件；../images/... 形式下
# 图片解析为 datasets\coco\images\train2017\*.jpg，标签经 labelPath 的 images→labels
# 替换解析为 datasets\coco\labels\train2017\*.txt，均正确。
$ts = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$tmp = Join-Path $cocoRoot "speed$Images-$ts"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
Write-Host "临时目录：$tmp"

# 取前 N 行并改写为 ../images/train2017/xxx.jpg 形式（train/val 共用：val=False 不做验证，
# 但数据集加载要求 val 非空）
$lines = Get-Content $srcList -TotalCount $Images | Where-Object { $_.Trim() -ne '' }
if ($lines.Count -lt $Images) { Write-Host "清单行数不足：$($lines.Count) < $Images"; exit 1 }
$tmpLines = [string[]]@($lines | ForEach-Object { '../images/train2017/' + (Split-Path $_ -Leaf) })
if (($tmpLines | Sort-Object -Unique).Count -ne $Images) { throw 'Duplicate training images in manifest' }
foreach ($path in $tmpLines) {
    if (-not [IO.File]::Exists((Join-Path $tmp $path))) { throw "Missing training image: $path" }
}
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
$yamlPath = Join-Path $tmp "coco-speed$Images.yaml"
$yaml = @(
    "# 由 tools\train-speed.ps1 生成（$ts），仅用于 $Images 图训练速度对比",
    "path: $($cocoRoot -replace '\\', '/')",
    "train: $((Join-Path $tmp 'train.txt') -replace '\\', '/')",
    "val: $((Join-Path $tmp 'val.txt') -replace '\\', '/')",
    'nc: 80',
    'names:'
) + ($cocoNames | ForEach-Object { "  - $_" })
[System.IO.File]::WriteAllLines($yamlPath, $yaml)

$runRoot = Join-Path $out $ts
New-Item -ItemType Directory -Path $runRoot -ErrorAction Stop | Out-Null
$common = @('detect','train',"model=$Model","data=$yamlPath","epochs=$Epochs",
    'imgsz=640','device=0','seed=42','optimizer=AdamW','lr0=0.0001',"amp=$Amp",'augment=True',
    'mosaic=1','mixup=0','close_mosaic=0','val=False','save=False','workers=8','exist_ok=True',
    "project=$runRoot","profile=$($ProfileStages.IsPresent)","check_data=$($CheckData.IsPresent)")

$cases = switch ($Compare) {
    'prefetch' { 'serial'; 'baseline' }
    'gemm'     { 'baseline'; 'gemm' }
    'tal'      { 'baseline'; 'tal' }
    'both'     { 'baseline'; 'both' }
    'all'      { 'serial'; 'baseline'; 'gemm'; 'tal'; 'both' }
    'loader'   { 'gemm'; 'loaded' }
    'pipeline' { 'gemm'; 'parallel'; 'loaded'; 'loaded-tal' }
    'gpu'      { 'loaded-tal'; 'bn'; 'backward'; 'bn-backward' }
    'split'    { 'loaded-tal'; 'bn'; 'bn-split'; 'bn-split-amp' }
    'stages'   { 'bn-split'; 'input'; 'kernels'; 'graph' }
    'hotspots' { 'kernels'; 'workspace'; 'spatial' }
    'weightgrad' { 'spatial'; 'grouped'; 'budget' }
    'features' { 'grouped'; 'gather'; 'compact'; 'shared'; 'combined' }
    'phase2' { 'grouped'; 'gt'; 'reports'; 'transfers'; 'wave'; 'dx'; 'phase2-all' }
    'wmma'     { 'phase2-all'; 'wmma-forward'; 'wmma-backward'; 'wmma-direct'; 'wmma-tuned' }
    'optimized' { 'grouped'; 'defaults' }
    'native'   { 'kernels'; 'native' }
    'graph'    { 'kernels'; 'graph' }
}
function Invoke-Train([string]$CaseName, [int]$Round, [int]$Size = $Batch, [int]$Loaders = $LoaderWorkers) {
    $name = "$CaseName-$Round"
    if ($Compare -eq 'tune') { $name = "b$Size-w$Loaders-$Round" }
    $dir = Join-Path $runRoot $name
    $log = Join-Path $runRoot "$name.log"
    $grouped = $Compare -in @('phase2','wmma') -or $CaseName -in @('grouped','budget','gather','compact','shared','combined')
    $spatial = $grouped -or $CaseName -eq 'spatial'
    $workspace = $spatial -or $CaseName -eq 'workspace'
    $stageTwo = $workspace -or $CaseName -in @('kernels','native','graph')
    $stageOne = $stageTwo -or $CaseName -eq 'input'
    $split = $stageOne -or $CaseName -in @('bn-split','bn-split-amp')
    $gpuCase = $split -or $CaseName -in @('loaded-tal','bn','backward','bn-backward')
    $threads = if ($gpuCase -or $CaseName -in @('parallel','loaded')) { $Loaders } else { 0 }
    $waveForward = $CaseName -like 'wmma-*'
    $waveBackward = $CaseName -in @('wmma-backward','wmma-direct','wmma-tuned')
    $tuned = $CaseName -eq 'wmma-tuned'
    $args2 = $common + @("name=$name", "batch=$Size", 'nano_defaults=False', "prefetch=$($CaseName -ne 'serial')",
        "batched_gemm=$($gpuCase -or $CaseName -in @('gemm','both','parallel','loaded'))",
        "parallel_tal=$($gpuCase -or $CaseName -in @('tal','both'))",
        "loader_workers=$threads", "cache_labels=$($gpuCase -or $CaseName -eq 'loaded')",
        "parallel_bn=$($split -or $CaseName -in @('bn','bn-backward'))", "split_k=$split",
        "wave_forward=$waveForward", "wave_dx=$waveBackward", "wave_dw=$waveBackward",
        "amp_backward=$($waveBackward -or $CaseName -in @('backward','bn-backward','bn-split-amp'))")
    # Pin both enabled and disabled options so earlier baselines stay comparable.
    $budget = if ($CaseName -eq 'budget' -or $tuned) { $SplitKBudget } else { 0 }
    $args2 += @("hsv_lut=$stageOne","uint8_input=$stageOne","cache_weights=$stageOne",
        "async_upload=$stageTwo","direct_grad=$stageTwo","conv3x3=$stageTwo",
        "miopen_conv=$($CaseName -eq 'native')","hip_graph=$($CaseName -eq 'graph')",
        "reuse_workspace=$workspace","spatial3x3=$spatial","grouped_split_k=$grouped",
        "split_k_budget=$budget")
    if ($Compare -eq 'features') {
        $args2 += @("gather_upsample=$($CaseName -in @('gather','combined'))",
            "compact_c2f=$($CaseName -in @('compact','combined'))",
            "share_head_cols=$($CaseName -in @('shared','combined'))")
    }
    $phaseTwo = $waveForward -or $CaseName -eq 'phase2-all'
    $args2 += @("async_gt=$($phaseTwo -or $CaseName -in @('gt','transfers'))",
        "defer_loss=$($phaseTwo -or $CaseName -in @('reports','transfers'))",
        "wave_bn=$($phaseTwo -or $CaseName -eq 'wave')",
        "direct_dx3x3=$($CaseName -in @('dx','phase2-all','wmma-forward','wmma-direct','wmma-tuned'))",
        "fused_bn=$tuned", "wave_stride2=$tuned", "padded3x3=$tuned", "transpose_dx=$tuned", "small_dx=$tuned",
        'dx_max_channels=80', 'cache_images_mib=0')
    if ($CaseName -eq 'defaults') {
        $args2 = $common + @("name=$name", "batch=$Size")
        if ($overrideLoaderWorkers) { $args2 += "loader_workers=$Loaders" }
    }
    if ($LayerInterval -gt 0) { $args2 += "profile_layers=$LayerInterval" }
    Write-Host "==== $name  $Model  batch=$Size  amp=$Amp ===="
    $lines = & $yolo @args2 2>&1
    $rc = $LASTEXITCODE
    [IO.File]::WriteAllLines($log, [string[]]$lines, [Text.UTF8Encoding]::new($false))
    if ($rc -ne 0) {
        if ($Compare -eq 'tune' -and ($lines -match 'out of memory|hipErrorOutOfMemory|memory allocation|memory_error')) {
            Write-Warning "Out of memory at batch=$Size. See $log"
            return
        }
        throw "Training failed ($rc). See $log"
    }
    if ($CaseName -eq 'defaults') {
        $loader = Select-String -LiteralPath (Join-Path $dir 'args.yaml') -Pattern '^loader_workers: (\d+)$'
        if (!$loader) { throw "Missing resolved loader_workers in $dir" }
        $threads = [int]$loader.Matches[0].Groups[1].Value
        $setting = Select-String -LiteralPath (Join-Path $dir 'args.yaml') -Pattern '^split_k_budget: (\d+)$'
        if ($setting) { $budget = [int]$setting.Matches[0].Groups[1].Value }
    }
    $rows = @(Import-Csv (Join-Path $dir 'results.csv') -ErrorAction Stop)
    if ($rows.Count -ne $Epochs) { throw "Incomplete results in $dir" }
    $seconds = 0.0
    foreach ($row in ($rows | Select-Object -Skip $SkipEpochs)) {
        $seconds += [double]::Parse($row.seconds, [Globalization.CultureInfo]::InvariantCulture)
    }
    if ($seconds -le 0) { throw "Invalid timings in $dir" }
    [pscustomobject]@{
        CaseName = $CaseName
        Batch = $Size
        LoaderWorkers = $threads
        Round = $Round
        Seconds = $seconds
        ImagesPerSec = $Images * ($Epochs - $SkipEpochs) / $seconds
        Loss = $rows[-1].train_loss
        GradNorm = $rows[-1].grad_norm
        Positives = $rows[-1].positives
        Steps = $rows[-1].steps
        Retries = @($lines | Where-Object { "$_" -match 'AMP overflow, retrying' }).Count
        Overflows = @($lines | Where-Object { "$_" -match 'AMP overflow, step skipped' }).Count
        NativeFallbacks = @($lines | Where-Object { "$_" -match 'MIOpen fallback' }).Count
        GroupedFallbacks = @($lines | Where-Object { "$_" -match 'Grouped Split-K fallback' }).Count
        SplitKBudget = $budget
        UsedMiB = $rows[-1].used_MiB
    }
}

if ($Compare -eq 'tune') {
    # First vary batch size, then tune the number of image workers at the fastest size.
    $csv = Join-Path $runRoot 'tuning.csv'
    function Measure-Setting([int]$Size, [int]$Loaders) {
        $runs = @()
        for ($i = 1; $i -le $Repeat; ++$i) {
            $r = Invoke-Train 'bn-split' $i $Size $Loaders
            if ($null -eq $r) { return }
            $r | Export-Csv $csv -NoTypeInformation -Append -Encoding UTF8
            Write-Host ('{0:F2} images/s, {1} MiB, steps={2}, retries={3}, skipped={4}' -f
                        $r.ImagesPerSec,$r.UsedMiB,$r.Steps,$r.Retries,$r.Overflows)
            if ($r.Overflows -or $r.NativeFallbacks -or $r.GroupedFallbacks) { return }
            if ($i -eq 1) { $expectedSteps = $r.Steps }
            if ($r.Steps -ne $expectedSteps) { return }
            $runs += $r.ImagesPerSec
        }
        $rates = @($runs | Sort-Object)
        $median = ($rates[[int][math]::Floor(($Repeat-1)/2)] + $rates[[int][math]::Floor($Repeat/2)]) / 2
        [pscustomobject]@{Batch=$Size; LoaderWorkers=$Loaders; ImagesPerSec=$median}
    }
    $rank = @(foreach ($size in ($BatchSizes | Sort-Object -Unique)) {
        if ($size -le $Images) { Measure-Setting $size ([math]::Min($size,$LoaderWorkers)) }
    })
    if (!$rank.Count) { throw 'No comparable setting without overflow or fallback' }
    $best = $rank | Sort-Object ImagesPerSec -Descending | Select-Object -First 1
    foreach ($w in ($ThreadCounts | Sort-Object -Unique)) {
        if ($w -le $best.Batch -and $w -ne $best.LoaderWorkers) {
            $rank += @(Measure-Setting $best.Batch $w)
        }
    }
    $rank | Sort-Object ImagesPerSec -Descending | Export-Csv (Join-Path $runRoot 'ranking.csv') -NoTypeInformation -Encoding UTF8
    $rank | Sort-Object ImagesPerSec -Descending | Format-Table -AutoSize
    Write-Host "Results in $runRoot"
    return
}

$results = @()
$reference = $null
for ($round = 1; $round -le $Repeat; $round++) {
    $order = $cases.Clone()
    if ($round % 2 -eq 0) { [array]::Reverse($order) }
    foreach ($caseName in $order) {
        $result = Invoke-Train $caseName $round
        $results += $result
        if ($CheckData) {
            $file = Join-Path $runRoot "$caseName-$round\batches.csv"
            $current = @(Get-Content -LiteralPath $file -ErrorAction Stop)
            if ($current.Count -ne (1 + $Epochs * [math]::Ceiling($Images / $Batch))) {
                throw "Incomplete batch data in $file"
            }
            if ($null -eq $reference) { $reference = $current }
            for ($i = 1; $i -lt $current.Count; $i++) {
                if ($current[$i] -cne $reference[$i]) {
                    throw "Input mismatch in $file at line $($i + 1)"
                }
            }
        }
    }
}
$results | Export-Csv (Join-Path $runRoot 'summary.csv') -NoTypeInformation -Encoding UTF8
$results | Format-Table -AutoSize
if (@($results | Where-Object { $_.Overflows -or $_.NativeFallbacks -or $_.GroupedFallbacks -or
                               $_.Steps -ne $results[0].Steps }).Count) {
    throw "Cannot compare runs with AMP overflow, kernel fallback or different update counts. See $runRoot"
}
$baseRate = 0
foreach ($caseName in $cases) {
    $rates = @($results | Where-Object CaseName -eq $caseName | Select-Object -ExpandProperty ImagesPerSec | Sort-Object)
    $median = ($rates[[int][math]::Floor(($Repeat-1)/2)] + $rates[[int][math]::Floor($Repeat/2)]) / 2
    if ($baseRate -eq 0) { $baseRate = $median }
    Write-Host ('{0,-10} median {1,8:F2} images/s ({2:P2} vs {3})' -f $caseName,$median,($median/$baseRate-1),$cases[0])
}
if ($CheckData) { Write-Host 'All augmented batch fingerprints match. Hashing affects timings.' }
Write-Host "Results in $runRoot"
