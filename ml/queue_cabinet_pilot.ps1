param([int]$WaitForProcess)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$run = 'runs/cabinet_pilot_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
New-Item -ItemType Directory -Path $run | Out-Null
$status = Join-Path $run 'queue_status.txt'
Set-Content $status "waiting for review queue PID $WaitForProcess"
try {
    $previous = Get-Process -Id $WaitForProcess -ErrorAction SilentlyContinue
    if ($previous) { $previous.WaitForExit() }
    Set-Content $status 'training'
    $target = (Resolve-Path $run).Path
    $python = (Resolve-Path '.venv-gpu/Scripts/python.exe').Path
    $job = Start-Process -FilePath $python -WindowStyle Hidden -Wait -PassThru -ArgumentList @(
        '-u','run_all.py','train','--stage','segmentation','--reuse-merged',
        '--merged','data/annotated/final_cabinet_seg','--seg-model','models/yolo11n-seg.pt',
        '--seg-epochs','35','--batch','4','--imgsz','640','--workers','2','--device','0',
        '--output',$run
    ) -RedirectStandardOutput "$target/stdout.log" -RedirectStandardError "$target/stderr.log"
    if ($job.ExitCode -ne 0 -or -not (Test-Path "$run/segmentation/weights/best.pt")) {
        throw "Training did not produce best.pt; Python exit code $($job.ExitCode)"
    }
    Set-Content $status 'completed'
} catch {
    Set-Content $status "failed: $($_.Exception.Message)"
    exit 1
}
