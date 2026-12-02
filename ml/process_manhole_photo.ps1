param([Parameter(Mandatory)][string]$Photo)
$ErrorActionPreference = 'Stop'
$source = (Resolve-Path -LiteralPath $Photo).Path
Set-Location -LiteralPath $PSScriptRoot
$seg = Get-ChildItem 'runs/manhole_*/segmentation/weights/best.pt' -File |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
$clf = Get-ChildItem 'runs/manhole_*/classifier/best.pt' -File |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $seg -or -not $clf) { throw 'Manhole segmentation and classifier weights are required.' }
$output = 'runs/manhole_prediction_' + (Get-Date -Format 'yyyyMMdd_HHmmss_fff')
& .\.venv-gpu\Scripts\python.exe run_all.py predict $source --seg-weights $seg.FullName --clf-weights $clf.FullName --top-k 3 --device 0 --output $output
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Output: $output"
