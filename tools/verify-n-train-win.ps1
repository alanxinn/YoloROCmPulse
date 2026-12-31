# verify-n-train-win.ps1 — Windows 版 nano 12 模型串行验证训练（对应 Linux tools/verify-n-train.sh）
# 逻辑：每组先用原始权重在完整验证集算基线，然后训练最多 5 轮；
#       验证指标达到基线减 3 个百分点（深度类任务不适用）即早停切换；
#       断点从 last.ckpt 续训，OOM 自动 batch 减半重试，完成/失败写 control 标记。
# 用法：
#   .\tools\verify-n-train-win.ps1 plan     仅生成 control/plan
#   .\tools\verify-n-train-win.ps1          前台运行队列
#   .\tools\verify-n-train-win.ps1 status   查看队列状态
# 构建/输出目录可用 -BuildDir/-OutDir 或环境变量 YOLO_BUILD_DIR/YOLO_VERIFY_OUT 选择：
#   默认 10.2.0 新构建 build-windows-rocm-10.2.0 与隔离输出 runs\verify5-rocm-10.2.0；
#   旧用法（7.2.1 基线队列）需显式 -BuildDir build-windows -OutDir runs\verify5
# 运行模式只使用 -BuildDir 所选目录中配对的 WindowsEnvironment.ps1 与 yolo.exe，不兜底 bin
# （bin 可能残留旧版本，混用新旧运行时会出错）；缺少时按提示先构建该目录。
# plan/status 不接触 GPU，无需环境脚本、yolo.exe 或 Python，可在任意终端独立运行。
# 后台不间断运行（等效 nohup；路径含空格时参数已加引号）：
#   Start-Process powershell -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','"tools\verify-n-train-win.ps1"' -WindowStyle Hidden
param(
    [Parameter(Position = 0)][string]$Mode = "",
    [string]$BuildDir = $env:YOLO_BUILD_DIR,
    [string]$OutDir = $env:YOLO_VERIFY_OUT
)
if (-not $BuildDir) { $BuildDir = 'build-windows-rocm-10.2.0' }
if (-not $OutDir) { $OutDir = 'runs\verify5-rocm-10.2.0' }

$ErrorActionPreference = 'Continue'
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
# 相对路径基于项目根解析；绝对路径原样使用
$buildRoot = if ([System.IO.Path]::IsPathRooted($BuildDir)) { $BuildDir } else { Join-Path $root $BuildDir }
# 输出目录可配置，默认与旧 runs\verify5 完全隔离（control/logs/baseline/results 全部在新目录）
$out = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $root $OutDir }
$ctrl = Join-Path $out 'control'
$logs = Join-Path $out 'logs'
$baseDir = Join-Path $out 'baseline'

# 输出目录规范化（绝对、折叠点段、去尾分隔符、大写）：用于单实例锁名称，
# 相对/绝对/大小写/点段等常用写法指向同一目录时得到同一锁名
function normPath([string]$p) {
    $full = if ([System.IO.Path]::IsPathRooted($p)) { $p } else { Join-Path (Get-Location).Path $p }
    return [System.IO.Path]::GetFullPath($full).TrimEnd('\', '/').ToUpperInvariant()
}

# 计划：与 verify-n-train.sh 相同顺序（detect/segment/pose/obb × v8/11/26），n 规格 batch
$planLines = @(
    'yolov8n detect coco.yaml 640 32',
    'yolo11n detect coco.yaml 640 32',
    'yolo26n detect coco.yaml 640 32',
    'yolov8n-seg segment coco.yaml 640 24',
    'yolo11n-seg segment coco.yaml 640 24',
    'yolo26n-seg segment coco.yaml 640 24',
    'yolov8n-pose pose coco-pose.yaml 640 32',
    'yolo11n-pose pose coco-pose.yaml 640 32',
    'yolo26n-pose pose coco-pose.yaml 640 32',
    'yolov8n-obb obb DOTAv1.yaml 640 32',
    'yolo11n-obb obb DOTAv1.yaml 640 32',
    'yolo26n-obb obb DOTAv1.yaml 640 32'
)

if ($Mode -eq 'plan') {
    New-Item -ItemType Directory -Force -Path $ctrl | Out-Null
    # plan 写入同样持锁（名称按规范化输出路径的 SHA-256，见运行模式段）；plan 不依赖 SDK/exe/Python
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try { $outKey = [BitConverter]::ToString($sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes((normPath $out)))).Replace('-', '') } finally { $sha.Dispose() }
    $mutex = New-Object System.Threading.Mutex($false, ('Global\YoloROCmPulse-VerifyNWin-' + $outKey.Substring(0, 32)))
    if (-not $mutex.WaitOne(0)) { Write-Host '另一个队列进程正在运行，退出。'; exit 0 }
    try {
        [System.IO.File]::WriteAllLines((Join-Path $ctrl 'plan'), $planLines)
        Write-Host "plan written: $ctrl\plan (12 entries)"
    } finally {
        $mutex.ReleaseMutex()
        $mutex.Dispose()
    }
    exit 0
}

# status：打印队列与标记
if ($Mode -eq 'status') {
    foreach ($entry in (Get-Content (Join-Path $ctrl 'plan') -ErrorAction SilentlyContinue)) {
        $p = $entry -split '\s+'
        $id = $p[0]
        $state = 'pending'
        foreach ($m in 'done', 'failed', 'stopped', 'skipped') {
            if (Test-Path (Join-Path $ctrl "$id.$m")) { $state = $m; break }
        }
        $cur = Join-Path $ctrl 'current'
        if ($state -eq 'pending' -and (Test-Path $cur)) {
            if (((Get-Content $cur -ErrorAction SilentlyContinue) -split '\s+')[0] -eq $id) { $state = 'running' }
        }
        $epochs = ''
        $csv = Join-Path $out "$id\results.csv"
        if (Test-Path $csv) { $epochs = (Get-Content $csv | Select-Object -Last 1) }
        '{0,-14} {1,-8} epochs-line: {2}' -f $id, $state, $epochs
    }
    exit 0
}

# —— 以下为运行模式（会启动 GPU 训练）——

# 单实例锁（等效 flock -n）：同一时刻只允许一个队列进程。名称按规范化绝对输出路径的
# SHA-256 生成（哈希仅作路径标识）：相对/绝对、大小写、点段等常用写法指向同一目录时
# 得到同一名称，同一实际输出不会并发；不同输出目录互不影响。持锁先于写计划与 DLL 复制，
# 队列结束时（含异常）在 finally 中释放。plan 模式同样在锁内写 plan；status 仅读，无需持锁。
$outNorm = normPath $out
$sha = [System.Security.Cryptography.SHA256]::Create()
try { $outKey = [BitConverter]::ToString($sha.ComputeHash([System.Text.Encoding]::UTF8.GetBytes($outNorm))).Replace('-', '') } finally { $sha.Dispose() }
$mutexName = 'Global\YoloROCmPulse-VerifyNWin-' + $outKey.Substring(0, 32)
$mutex = New-Object System.Threading.Mutex($false, $mutexName)
if (-not $mutex.WaitOne(0)) { Write-Host '另一个队列进程正在运行，退出。'; exit 0 }
try {

# 全新输出目录首次运行时 $ctrl 尚不存在，写 plan 前先确保目录存在（已持锁，finally 释放）
New-Item -ItemType Directory -Force -Path $ctrl | Out-Null

# 共同 plan 写入在锁内（与 plan 模式同一互斥），先于 DLL 复制与队列启动
if (-not (Test-Path (Join-Path $ctrl 'plan'))) {
    [System.IO.File]::WriteAllLines((Join-Path $ctrl 'plan'), $planLines)
}

# ROCm/HIP DLL 环境（与 bin\WindowsEnvironment.ps1 相同内容，由构建生成；跟随所选构建目录）
$envFile = Join-Path $buildRoot 'WindowsEnvironment.ps1'
if (-not (Test-Path $envFile)) {
    Write-Host "缺少环境脚本：$envFile。请先构建所选目录：cmake --preset windows -B `"$BuildDir`"; cmake --build `"$BuildDir`" --target yolo"
    exit 1
}
. $envFile

# yolo.exe 只取所选构建目录（与 SDK 运行时同目录，保证应用目录优先加载新 amdhip64_7.dll）；不兜底 bin\yolo.exe：bin 可能残留旧版本，混用会导致运行时错配
$yolo = Join-Path $buildRoot 'yolo.exe'
if (-not (Test-Path $yolo)) {
    Write-Host "缺少 yolo.exe：$yolo。请先构建所选目录：cmake --preset windows -B `"$BuildDir`"; cmake --build `"$BuildDir`" --target yolo"
    exit 1
}
$yolo = (Resolve-Path $yolo).Path

# Python 解析：依次探测 py/python3/python，跳过无法执行的 Store 别名（退出码 9009）
$py = $null
foreach ($cand in @('py', 'python3', 'python')) {
    $cmd = Get-Command $cand -ErrorAction SilentlyContinue
    if (-not $cmd) { continue }
    & $cmd.Source --version *> $null
    if ($LASTEXITCODE -eq 0) { $py = $cmd.Source; break }
}
if (-not $py) { Write-Host "未找到可用的 Python（py/python3/python）"; exit 1 }

New-Item -ItemType Directory -Force -Path $ctrl, $logs, $baseDir | Out-Null
$queueLog = Join-Path $logs 'queue.log'

function Write-Queue([string]$msg) {
    $line = '{0} {1}' -f (Get-Date -Format s), $msg
    Add-Content -Path $queueLog -Value $line -Encoding UTF8
    Write-Host $line
}

# DLL 遮蔽绕过（详见 runs/rocm-10.2.0/ACCEPTANCE-10.2.0.md 第 0 节）：
# System32 驱动自带 amdhip64_7.dll（10.0.3679）低于 SDK 版本（10.0.3686）时会被优先加载，
# 导致 rocBLAS 报 hipErrorInvalidDeviceFunction:98；把 SDK 运行时复制到可执行文件目录，
# 借应用目录优先的 DLL 搜索顺序生效。已存在的目标 DLL 必须与所选 SDK 源 DLL 的 SHA-256
# 一致（仅用作标识，非加密用途）：不一致说明残留旧版本，先尝试替换为 SDK 版本；
# 源/目标无法读取、复制失败或最终复核不一致均停止，不得继续混用。
# 只有最终复核一致才报告成功；复核前不输出成功消息。
$dllDir = Split-Path $yolo
$dllDst = Join-Path $dllDir 'amdhip64_7.dll'
$dllSrc = Join-Path $env:HIP_PATH 'bin\amdhip64_7.dll'
if (-not (Test-Path -LiteralPath $dllSrc)) {
    Write-Host "缺少 SDK 运行时源 DLL：$dllSrc，无法保证 GPU 计算使用正确版本（hipErrorInvalidDeviceFunction），停止。"
    exit 1
}
try { $srcHash = (Get-FileHash -LiteralPath $dllSrc -Algorithm SHA256 -ErrorAction Stop).Hash } catch {
    Write-Host "无法读取 SDK 源 DLL $dllSrc：$_（停止）"
    exit 1
}
if (-not $srcHash) { Write-Host "SDK 源 DLL 哈希为空：$dllSrc（停止）"; exit 1 }
$needCopy = $true
if (Test-Path -LiteralPath $dllDst) {
    $dstHash = $null
    try { $dstHash = (Get-FileHash -LiteralPath $dllDst -Algorithm SHA256 -ErrorAction Stop).Hash } catch { $dstHash = $null }
    if ($dstHash -and ($dstHash -eq $srcHash)) {
        $needCopy = $false
    } else {
        # 目标与源不一致或目标无法读取：尝试替换；替换失败即停止
        try { Copy-Item -LiteralPath $dllSrc -Destination $dllDst -Force -ErrorAction Stop } catch {
            Write-Host "$dllDst 与所选 SDK 版本不一致（或无法读取）且替换失败：$_（停止，不继续混用）"
            exit 1
        }
    }
} else {
    try { Copy-Item -LiteralPath $dllSrc -Destination $dllDst -Force -ErrorAction Stop } catch {
        Write-Host "复制 SDK amdhip64_7.dll 到 $dllDir 失败：$_（停止，不继续混用）"
        exit 1
    }
}
if ($needCopy) {
    # 最终复核：复制/替换后必须与源一致才继续；复核失败即停止，不报告成功
    $finalHash = $null
    try { $finalHash = (Get-FileHash -LiteralPath $dllDst -Algorithm SHA256 -ErrorAction Stop).Hash } catch { $finalHash = $null }
    if (-not $finalHash -or ($finalHash -ne $srcHash)) {
        Write-Host "$dllDst 最终复核与 SDK 源 DLL 不一致或无法读取，停止（不继续混用）"
        exit 1
    }
    Write-Host "amdhip64_7.dll 已复制/替换并通过最终 SHA-256 复核：$dllDst（DLL 遮蔽绕过）"
}

Set-Content -Path (Join-Path $ctrl 'queue.pid') -Value $PID -Encoding ascii

$oomPattern = 'out of memory|hipErrorOutOfMemory|memory allocation|alloc_failed|memory_error'

# 数据集就绪检查（等效 Linux 的 control/*.ready；缺失时队列等待并提示）
function Test-DatasetReady([string]$task) {
    switch ($task) {
        'detect' {
            foreach ($f in 'train2017.txt', 'val2017.txt') {
                $p = Join-Path $root "datasets\coco\$f"
                if (-not (Test-Path $p)) { return $false }
            }
            return (Test-Path (Join-Path $root 'datasets\coco\images\train2017')) -and
                   (Test-Path (Join-Path $root 'datasets\coco\images\val2017')) -and
                   (Test-Path (Join-Path $root 'datasets\coco\labels\train2017'))
        }
        'segment' { return Test-DatasetReady 'detect' }
        'pose' {
            foreach ($f in 'train2017.txt', 'val2017.txt') {
                $p = Join-Path $root "datasets\coco-pose\$f"
                if (-not (Test-Path $p)) { return $false }
            }
            return (Test-Path (Join-Path $root 'datasets\coco-pose\labels\train2017')) -and
                   (Test-Path (Join-Path $root 'datasets\coco-pose\labels\val2017'))
        }
        'obb' {
            return (Test-Path (Join-Path $root 'datasets\DOTAv1\images\train')) -and
                   (Test-Path (Join-Path $root 'datasets\DOTAv1\images\val')) -and
                   (Test-Path (Join-Path $root 'datasets\DOTAv1\labels\train')) -and
                   (Test-Path (Join-Path $root 'datasets\DOTAv1\labels\val'))
        }
    }
    return $false
}

# 权重兜底下载（等效 full-weights.sh；本机 12 个权重已齐全，仅作保险）
function Get-Weights([string]$id) {
    $dst = Join-Path $root "weights\$id.pt"
    if ((Test-Path $dst) -and (Get-Item $dst).Length -gt 0) { return $true }
    $url = "https://github.com/ultralytics/assets/releases/download/v8.4.0/$id.pt"
    $tmp = "$dst.download"
    Write-Queue "fetching $id"
    & curl.exe -fLsS --connect-timeout 16 --max-time 3600 --retry 3 --retry-delay 7 -o $tmp $url 2>$null
    if ($LASTEXITCODE -ne 0) { Remove-Item $tmp -ErrorAction SilentlyContinue; return $false }
    try {
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $z = [System.IO.Compression.ZipFile]::OpenRead($tmp); $z.Dispose()
    } catch { Remove-Item $tmp -ErrorAction SilentlyContinue; return $false }
    Move-Item -Force $tmp $dst
    return $true
}

function Invoke-Yolo([string[]]$yoloArgs, [string]$logFile) {
    # 注意：不能用 ">" 重定向（Windows PowerShell 5.1 会写成 UTF-16，Python 侧按 UTF-8 读取会崩溃）
    $out = & $yolo @yoloArgs 2>&1
    $lines = @($out | ForEach-Object { "$_" })
    [System.IO.File]::WriteAllLines($logFile, $lines, (New-Object System.Text.UTF8Encoding($false)))
    return $LASTEXITCODE
}

function Train-One([string]$id, [string]$task, [string]$datafile, [int]$image, [int]$batch) {
    $run = Join-Path $out $id
    $ck = Join-Path $run 'weights\last.ckpt'
    $best = Join-Path $run 'weights\best.safetensors'
    $baseLog = Join-Path $baseDir "$id.log"
    $log = Join-Path $logs "$id.log"
    $attempt = Join-Path $logs "$id-attempt.log"
    $resultsCsv = Join-Path $run 'results.csv'
    $batchFile = Join-Path $ctrl "$id.batch"
    if (Test-Path $batchFile) { $batch = [int](Get-Content $batchFile) }

    # 已完成 5 轮则直接标记完成（等效 Linux 的 epoch>=5 检查）
    if (Test-Path $resultsCsv) {
        $lastRow = Get-Content $resultsCsv | Select-Object -Last 1
        $epochField = ($lastRow -split ',')[0]
        $n = 0
        if ([int]::TryParse($epochField, [ref]$n) -and $n -ge 5) {
            New-Item -ItemType File -Force -Path (Join-Path $ctrl "$id.done") | Out-Null
            Write-Queue "completed $id (already 5 epochs)"
            return $true
        }
    }

    while ($batch -ge 1) {
        Set-Content -Path $batchFile -Value $batch -Encoding ascii
        Set-Content -Path (Join-Path $ctrl 'current') -Value "$id $task $batch" -Encoding ascii
        $cfg = @("data=$datafile", "imgsz=$image", 'device=0', "batch=$batch")

        # 基线：原始权重完整验证集 val（日志含 val_loss= 即视为已有）
        $hasBase = $false
        if (Test-Path $baseLog) {
            $hasBase = [bool](Select-String -Path $baseLog -Pattern '^val_loss=' -Quiet -ErrorAction SilentlyContinue)
        }
        if (-not $hasBase) {
            Write-Queue "baseline $id b=$batch"
            # 与 Linux 一致：基线 val 带完整数据集配置（data/imgsz/device/batch）
            $valArgs = @($task, 'val', "model=weights\$id.pt") + $cfg
            $rc = Invoke-Yolo $valArgs $baseLog
            if ($rc -ne 0) {
                $txt = Get-Content $baseLog -Raw -ErrorAction SilentlyContinue
                if ($txt -match $oomPattern -and $batch -gt 1) { $batch = [Math]::Max(1, [int]($batch / 2)); continue }
                Get-Content $baseLog -Tail 4 -ErrorAction SilentlyContinue | ForEach-Object { Write-Queue $_ }
                return $false
            }
        }

        # 训练：新起点用原始权重；存在 last.ckpt 则续训
        # 路径不含空格，PowerShell 传参自动加引号，值本身不带引号字面量
        $opt = @("model=weights\$id.pt", "project=$out", "name=$id", 'exist_ok=True')
        if ((Test-Path $ck) -and (Get-Item $ck).Length -gt 0) {
            $opt = @("model=$ck", 'resume=True')
        }
        $trainArgs = @($task, 'train') + $opt + $cfg + @(
            'epochs=5', 'patience=0', 'amp=True', 'optimizer=AdamW', 'lr0=0.00005',
            'cos_lr=True', 'warmup_epochs=0.1', 'augment=False', 'save=True', 'seed=0'
        )
        Write-Queue "training $id b=$batch $($opt -join ' ')"
        Remove-Item $attempt -ErrorAction SilentlyContinue
        # 阈值包装器：指标达到基线-3pp 即终止训练进程（等效 verify5-threshold.py，退出码 0）
        # 注意：必须用 @splatting 传数组参数；"& $array" 会把整个数组当成一条命令名导致 CommandNotFoundException
        $wrapArgs = @((Join-Path $root 'tools\verify5-threshold.py'), $task, $baseLog, $resultsCsv, '--', $yolo) + $trainArgs
        $global:LASTEXITCODE = 1
        $wrapOut = & $py @wrapArgs 2>&1
        $rc = $LASTEXITCODE
        Set-Content -Path $attempt -Value $wrapOut -Encoding UTF8
        Add-Content -Path $log -Value $wrapOut -Encoding UTF8
        if ($rc -eq 0 -and (Test-Path $ck) -and (Get-Item $ck).Length -gt 0 -and
            (Test-Path $best) -and (Get-Item $best).Length -gt 0) {
            New-Item -ItemType File -Force -Path (Join-Path $ctrl "$id.done") | Out-Null
            Write-Queue "completed $id"
            return $true
        }
        $txt = Get-Content $attempt -Raw -ErrorAction SilentlyContinue
        if ($txt -match $oomPattern -and $batch -gt 1) {
            Write-Queue "OOM $id batch=$batch, retry on GPU"
            $batch = [Math]::Max(1, [int]($batch / 2))
        } else {
            Get-Content $attempt -Tail 5 -ErrorAction SilentlyContinue | ForEach-Object { Write-Queue $_ }
            return $false
        }
    }
    return $false
}

Write-Queue 'queue started (pid ' + $PID + ')'
while ($true) {
    $pending = 0
    foreach ($entry in (Get-Content (Join-Path $ctrl 'plan'))) {
        $p = $entry -split '\s+'
        if ($p.Count -lt 5) { continue }
        $id = $p[0]; $task = $p[1]; $datafile = $p[2]; $image = [int]$p[3]; $batch = [int]$p[4]
        foreach ($m in 'done', 'failed', 'stopped', 'skipped') {
            if (Test-Path (Join-Path $ctrl "$id.$m")) { $id = $null; break }
        }
        if (-not $id) { continue }
        if (-not (Test-DatasetReady $task) -or -not (Get-Weights $id)) { $pending++; continue }
        if (-not (Train-One $id $task $datafile $image $batch)) {
            Write-Queue "failed $id"
            Set-Content -Path (Join-Path $ctrl "$id.failed") -Value (Get-Date -Format s) -Encoding ascii
        }
        Remove-Item (Join-Path $ctrl 'current') -ErrorAction SilentlyContinue
    }
    if ($pending -eq 0) { break }
    Write-Queue "$pending inputs pending (dataset or weights missing)"
    Start-Sleep -Seconds 90
}
Write-Queue 'queue drained; check .failed markers'
} finally {
    $mutex.ReleaseMutex()
    $mutex.Dispose()
}
