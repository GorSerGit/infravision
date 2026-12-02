$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$id = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$log = New-Item -ItemType Directory -Path "runs/overnight_$id"
$summary = Join-Path $log.FullName 'summary.csv'
$python = '.\.venv-gpu\Scripts\python.exe'
$failed = 0

function Invoke-Job($Name, [scriptblock]$Action) {
    $started = Get-Date
    $status = 'ok'
    $message = ''
    Write-Host "===== $Name ====="
    try {
        & $Action
    }
    catch {
        $status = 'failed'
        $message = $_.Exception.Message
        $script:failed++
        Write-Host "FAILED: $message"
    }
    [pscustomobject]@{
        Job = $Name
        Status = $status
        Started = $started.ToString('s')
        Finished = (Get-Date).ToString('s')
        Message = $message
    } | Export-Csv -LiteralPath $summary -NoTypeInformation -Append -Encoding UTF8
}

Start-Transcript -LiteralPath (Join-Path $log.FullName 'console.log')
try {
    while (Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
            Where-Object { $_.CommandLine -match 'run_all\.py\W+train\b.*--device\s+0\b' }) {
        Write-Host 'Waiting for existing GPU training...'
        Start-Sleep -Seconds 30
    }

    Invoke-Job 'manhole' {
        $existing = Get-ChildItem runs -Directory -Filter 'manhole_*' |
            Sort-Object Name -Descending | Where-Object {
                $csv = Join-Path $_.FullName 'segmentation/results.csv'
                (Test-Path "$($_.FullName)/segmentation/weights/best.pt") -and
                (Test-Path $csv) -and @(Import-Csv $csv).Count -ge 20
            } | Select-Object -First 1
        if (-not $existing) {
            & .\train_dataset.ps1 -Dataset manhole -ManholeState
            return
        }
        Write-Host "Using segmentation from $($existing.FullName)"
        $previousMetrics = Join-Path $existing.FullName 'classifier/metrics.jsonl'
        $completedSummary = Join-Path $existing.FullName 'classifier/training_summary.json'
        if ((Test-Path "$($existing.FullName)/classifier/best.pt") -and
            ((Test-Path $completedSummary) -or
                ((Test-Path $previousMetrics) -and @(Get-Content $previousMetrics).Count -ge 12))) {
            Write-Host 'Completed manhole classifier already exists.'
            return
        }
        $stateData = "data/annotated/local_$($existing.Name)/state_data"
        & $python run_all.py train --stage classifier --classifier-data $stateData --masked-crops --clf-epochs 12 --batch 8 --crop-size 128 --workers 2 --device 0 --output "runs/manhole_state_$id"
        if ($LASTEXITCODE -ne 0) { throw "Manhole classifier exited with code $LASTEXITCODE." }
    }

    Invoke-Job 'epri' { & .\train_dataset.ps1 -Dataset epri -Epochs 25 }
    Invoke-Job 'pd-wire' { & .\train_dataset.ps1 -Dataset pd-wire -Epochs 25 -Size 960 -Batch 4 }
    Invoke-Job 'pldu' { & .\train_dataset.ps1 -Dataset pldu -Epochs 25 -Size 960 -Batch 4 }
    Invoke-Job 'pldm' { & .\train_dataset.ps1 -Dataset pldm -Epochs 25 -Size 960 -Batch 4 }
    Invoke-Job 'substation' { & .\train_dataset.ps1 -Dataset substation -Epochs 25 }
    Invoke-Job 'crackforest' { & .\train_dataset.ps1 -Dataset crackforest -Epochs 25 }
    Invoke-Job 'insplad' { & .\train_dataset.ps1 -Dataset insplad -Epochs 8 -Batch 32 }
    Invoke-Job 'pole-lean' { & .\train_dataset.ps1 -Dataset pole-lean -Epochs 12 }
    Write-Host "Summary: $summary"
    Write-Host "Failed jobs: $failed"
}
finally {
    Stop-Transcript
}
if ($failed -gt 0) { exit 1 }
