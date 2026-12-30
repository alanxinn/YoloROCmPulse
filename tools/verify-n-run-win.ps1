# verify-n-run-win.ps1 — 后台启动 12 模型串行验证队列（隐藏窗口，不中断运行）
# 停止：先结束 yolo.exe 子进程，再结束 queue.pid 中的队列进程；
#       或直接在任务管理器结束 powershell 进程后重新运行本脚本续跑（断点续训）。
$root = Split-Path -Parent $PSScriptRoot
$queue = Join-Path $PSScriptRoot 'verify-n-train-win.ps1'
$ctrl = Join-Path $root 'runs\verify5\control'
New-Item -ItemType Directory -Force -Path $ctrl | Out-Null

$existing = Join-Path $ctrl 'queue.pid'
if (Test-Path $existing) {
    $oldPid = [int](Get-Content $existing -ErrorAction SilentlyContinue)
    if ($oldPid -and (Get-Process -Id $oldPid -ErrorAction SilentlyContinue)) {
        Write-Host "队列已在运行（PID=$oldPid），不重复启动。查看：powershell -File tools\verify-n-train-win.ps1 status"
        exit 0
    }
}

$p = Start-Process powershell -ArgumentList '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$queue`"" -WindowStyle Hidden -PassThru
Write-Host "队列已后台启动，PID=$($p.Id)"
Write-Host "实时进度：Get-Content runs\verify5\logs\queue.log -Wait -Tail 20"
Write-Host "队列状态：powershell -File tools\verify-n-train-win.ps1 status"
Write-Host "结果报告：py tools\verify-n-report.py（更新 runs/verify5 汇总表与 README 表格）"
