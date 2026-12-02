$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$id = Get-Date -Format 'yyyyMMdd_HHmmss_fff'
$run = "runs/final_pipeline_$id"
New-Item -ItemType Directory -Path $run | Out-Null
$python = '.\.venv-gpu\Scripts\python.exe'
$queue = [System.Collections.Generic.List[object]]::new()
$rows = [System.Collections.Generic.List[object]]::new()

function Add-Job($Name, $Inputs, $Command) {
    $queue.Add(@{ Name = $Name; Inputs = @($Inputs); Command = @($Command) })
}

function Add-Evaluation($Name, $Data, $Weights) {
    Add-Job $Name (@($Data) + $Weights) (
        @('evaluate_final_segmentation.py', '--data', $Data, '--weights') + $Weights +
        @('--output', "$run/$Name.json")
    )
}

Add-Evaluation 'pole-heldout' 'data/annotated/local_ohl_20261126_021942_011/data.yaml' @(
    'runs/ohl_20261126_021942_011/segmentation/weights/best.pt',
    'runs/epri_20261126_025630_419/segmentation/weights/best.pt'
)
Add-Evaluation 'wire-tower-heldout' 'data/annotated/local_ttpla_20261126_013256_643/data.yaml' @(
    'runs/ttpla_20261126_013256_643/segmentation/weights/best.pt',
    'runs/substation_20261126_035821_733/segmentation/weights/best.pt'
)
Add-Evaluation 'manhole-synthetic-heldout' 'data/annotated/local_manhole_20261126_024319_197/data.yaml' @(
    'runs/manhole_20261126_024319_197/segmentation/weights/best.pt'
)

$cabinet = 'data/annotated/final_cabinet_seg'
Add-Job 'cabinet-segmentation' @("$cabinet/data.yaml") @(
    'run_all.py','train','--stage','segmentation','--reuse-merged','--merged',$cabinet,
    '--seg-model','models/yolo11n-seg.pt','--seg-epochs','35','--batch','8',
    '--device','0','--output',"$run/cabinet"
)

foreach ($kind in @('manhole', 'pole', 'wire', 'cabinet')) {
    $base = "data/annotated/final_${kind}_states"
    Add-Job "$kind-state-classifier" @("$base/annotations.csv") @(
        'run_all.py','train','--stage','classifier','--classifier-data',$base,
        '--masked-crops','--clf-epochs','20','--batch','8','--crop-size','224',
        '--device','0','--output',"$run/$kind-state"
    )
}

Start-Transcript -Path "$run/console.log" | Out-Null
try {
    for ($i = 0; $i -lt $queue.Count; $i++) {
        $job = $queue[$i]
        $pct = [int](100 * $i / $queue.Count)
        Write-Progress -Activity 'InfraVision pipeline' -Status "Step $($i+1)/$($queue.Count): $($job.Name)" -PercentComplete $pct
        Write-Host "[$($i+1)/$($queue.Count)] $($job.Name)"
        $missing = @($job.Inputs | Where-Object { -not (Test-Path -LiteralPath $_ -PathType Leaf) })
        $status = 'ok'
        $detail = ''
        if ($missing.Count) {
            $status = 'waiting_for_data'
            $detail = $missing -join ', '
        } else {
            try {
                $command = $job.Command
                & $python @command
                if ($LASTEXITCODE -ne 0) { throw "Python exit code: $LASTEXITCODE" }
            } catch {
                $status = 'failed'
                $detail = $_.Exception.Message
            }
        }
        $rows.Add([pscustomobject]@{ Step = $job.Name; Status = $status; Detail = $detail })
        $rows | Export-Csv "$run/summary.csv" -NoTypeInformation -Encoding UTF8
        Write-Host "$status $detail"
    }
} finally {
    Write-Progress -Activity 'InfraVision pipeline' -Completed
    Stop-Transcript | Out-Null
}
$rows | Format-Table -AutoSize
Write-Host "Reports: $((Resolve-Path $run).Path)"
if ($rows.Status -contains 'failed') { exit 1 }
if ($rows.Status -contains 'waiting_for_data') { exit 2 }
