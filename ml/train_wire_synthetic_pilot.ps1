$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = '.\.venv-gpu\Scripts\python.exe'
$data = 'data/annotated/wire_synthetic_pilot_v1'
if (-not (Test-Path "$data/provenance.json")) {
    & $python generate_wire_pilot.py $data
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
$run = 'runs/wire_synthetic_pilot_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
$failed = $false
foreach ($case in @('break','sag')) {
    Write-Host "Synthetic pilot: $case"
    & $python run_all.py train --stage classifier --classifier-data "$data/$case" --clf-epochs 15 --clf-patience 5 --batch 16 --crop-size 320 --workers 2 --device 0 --output "$run/$case"
    if ($LASTEXITCODE -ne 0) { $failed = $true; Write-Host "Training failed: $case" }
}
if ($failed) { exit 1 }
