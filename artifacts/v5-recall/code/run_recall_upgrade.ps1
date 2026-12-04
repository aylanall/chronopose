param([Parameter(Mandatory=$true)][int]$PreviousPid)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $root
$previous = Join-Path $root 'data\research\pose-runs\yolo26l-pose-ad33da8a29ea\recall-v5'
$status = Join-Path $previous 'upgrade-queue.json'
function Set-Queue([string]$stage,[string]$message) {
    @{stage=$stage;message=$message;pid=$PID;updated_utc=(Get-Date).ToUniversalTime().ToString('o')} |
        ConvertTo-Json | Set-Content -LiteralPath $status -Encoding UTF8
}
try {
    $job = Get-CimInstance Win32_Process -Filter "ProcessId=$PreviousPid" -ErrorAction SilentlyContinue
    if ($job) {
        if ($job.CommandLine -notmatch 'scripts\.research_recall_v5') {
            throw 'Unexpected previous process identity'
        }
        Set-Queue 'waiting-for-v5' 'No concurrent GPU training; evaluate finished V5 first'
        Wait-Process -Id $PreviousPid
    }
    if (!(Test-Path (Join-Path $previous 'results.json'))) {
        throw 'V5 did not finish successfully; inspect its logs before proceeding'
    }
    $r=Get-Content (Join-Path $previous 'results.json') -Raw | ConvertFrom-Json
    if (($r.best.real.recall -ge 0.95) -and ($r.best.synthetic.recall -ge 0.95) -and ($r.best.real.negative_fpr -le 0.05) -and ($r.best.synthetic.negative_fpr -le 0.05)) {
        Set-Queue 'validation-target-met' 'Both validation recalls >=95%, negative clip FPR <=5%; external evaluation still required'
        exit 0
    }
    Set-Queue 'starting-x1280' 'V5 validation target not met; launch isolated uniform X1280 experiment'
    & (Join-Path $PSScriptRoot 'run_cuda_pose_experiment.ps1') -Model x -Batch 8 -ImgSz 1280 -EventAware
    $xStatus=Get-Content (Join-Path $root 'data\research\pose-runs\yolo26x-pose-08ed9e01d22a-1280\run-status.json') -Raw | ConvertFrom-Json
    if ($xStatus.stage -ne 'completed') { throw "X1280 experiment incomplete: $($xStatus.stage)" }
    Set-Queue 'completed' 'X1280 experiment finished; inspect reports; CAUCAFall remains unused'
} catch {
    Set-Queue 'failed' $_.Exception.Message
    exit 1
}
