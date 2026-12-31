# verify-n-run-win.ps1 — 后台启动 12 模型串行验证队列（隐藏窗口，不中断运行）
# 停止：先结束 yolo.exe 子进程，再结束 queue.pid 中的队列进程；
#       或直接在任务管理器结束 powershell 进程后重新运行本脚本续跑（断点续训）。
# 构建/输出目录与 verify-n-train-win.ps1 一致：-BuildDir/-OutDir 或环境变量
# YOLO_BUILD_DIR/YOLO_VERIFY_OUT；默认 10.2.0 新构建与 runs\verify5-rocm-10.2.0 隔离输出。
# 手动运行方式：在项目根执行 powershell -ExecutionPolicy Bypass -File tools\verify-n-run-win.ps1
# 后台启动队列；查看状态用 powershell -File tools\verify-n-train-win.ps1 status；
# 队列完成或中途查看报告用 py tools\verify-n-report.py（输出 reports\verify-n-results-10.2.0.md，不覆盖旧报告）。
param(
    [string]$BuildDir = $env:YOLO_BUILD_DIR,
    [string]$OutDir = $env:YOLO_VERIFY_OUT
)
if (-not $BuildDir) { $BuildDir = 'build-windows-rocm-10.2.0' }
if (-not $OutDir) { $OutDir = 'runs\verify5-rocm-10.2.0' }
$root = Split-Path -Parent $PSScriptRoot
$queue = Join-Path $PSScriptRoot 'verify-n-train-win.ps1'
$outFull = if ([System.IO.Path]::IsPathRooted($OutDir)) { $OutDir } else { Join-Path $root $OutDir }
$ctrl = Join-Path $outFull 'control'
New-Item -ItemType Directory -Force -Path $ctrl | Out-Null

$existing = Join-Path $ctrl 'queue.pid'
if (Test-Path $existing) {
    $oldPid = [int](Get-Content $existing -ErrorAction SilentlyContinue)
    if ($oldPid -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
        Write-Host "队列已在运行（PID=$oldPid），不重复启动。查看：powershell -File tools\verify-n-train-win.ps1 status -OutDir `"$OutDir`""
        exit 0
    }
}

$argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$queue`"",
             '-BuildDir', "`"$BuildDir`"", '-OutDir', "`"$OutDir`"")
$p = Start-Process powershell -ArgumentList $argList -WindowStyle Hidden -PassThru
Write-Host "队列已后台启动，PID=$($p.Id)（构建：$BuildDir，输出：$OutDir）"
Write-Host "实时进度：Get-Content `"$outFull\logs\queue.log`" -Wait -Tail 20"
Write-Host "队列状态：powershell -File tools\verify-n-train-win.ps1 status -OutDir `"$OutDir`""
Write-Host "结果报告：py tools\verify-n-report.py --root `"$OutDir`"（输出独立报告，不覆盖旧 reports\verify-n-results.md）"
