param(
    [Parameter(Mandatory)]
    [ValidateSet('ttpla', 'epri', 'ohl', 'pldu', 'pldm', 'gtpld', 'pd-wire', 'substation', 'manhole', 'crackforest', 'insplad', 'pole-lean')]
    [string]$Dataset,

    [ValidateRange(1, 10000)]
    [int]$Epochs = 20,

    [ValidateRange(2, 256)]
    [int]$Batch = 8,

    [ValidateRange(64, 2048)]
    [int]$Size = 640,

    [ValidateSet('0', 'cpu')]
    [string]$Device = '0',

    [switch]$Partial,
    [switch]$ManholeState
)

$ErrorActionPreference = 'Stop'
if ($Partial -and $Dataset -notin @('ttpla', 'epri', 'manhole')) {
    throw '-Partial applies to TTPLA, EPRI and manhole only.'
}
if ($ManholeState -and $Dataset -ne 'manhole') {
    throw '-ManholeState applies to the manhole dataset only.'
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $prep = '.\.venv\Scripts\python.exe'
    $python = if ($Device -eq 'cpu') { $prep } else { '.\.venv-gpu\Scripts\python.exe' }
    $id = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
    $run = "runs/${Dataset}_$id"

    if ($Dataset -in @('insplad', 'pole-lean')) {
        $classificationData = if ($Dataset -eq 'insplad') { 'insplad_full' } else { 'pole_lean_pilot' }
        & $python run_all.py train --stage classifier --classifier-data "data/annotated/$classificationData" --clf-epochs $Epochs --batch $Batch --crop-size 160 --workers 2 --device $Device --output $run
        if ($LASTEXITCODE -ne 0) { throw 'Classifier training failed.' }
        return
    }

    $data = if ($Dataset -eq 'crackforest') { 'data/annotated/crackforest' } else { "data/annotated/local_${Dataset}_$id" }
    if ($Dataset -ne 'crackforest') {
        $options = @()
        if ($Partial) { $options += '--partial' }
        & $prep prepare_local_segmentation.py $Dataset $data @options
        if ($LASTEXITCODE -ne 0) { throw 'Dataset preparation failed. Training was not started.' }
    }

    & $python run_all.py train --stage segmentation --reuse-merged --merged $data --seg-model models/yolo11n-seg.pt --seg-epochs $Epochs --imgsz $Size --batch $Batch --workers 2 --device $Device --output $run
    if ($LASTEXITCODE -ne 0) { throw 'Segmentation training failed.' }

    if ($ManholeState) {
        & $python run_all.py train --stage classifier --classifier-data "$data/state_data" --masked-crops --clf-epochs 12 --batch $Batch --crop-size 128 --workers 2 --device $Device --output $run
        if ($LASTEXITCODE -ne 0) { throw 'Manhole classification training failed.' }
    }
    Write-Host "Dataset: $data"
    Write-Host "Run: $run"
}
finally {
    Pop-Location
}
