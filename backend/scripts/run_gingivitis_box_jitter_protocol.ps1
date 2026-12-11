# Runs the pre-registered MGI crop-jitter comparison sequentially.
# A failed/thermal-stopped arm halts the queue; rerun that arm from scratch.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$backend = Split-Path -Parent $PSScriptRoot
Set-Location $backend
$python = Join-Path $backend '.venv\Scripts\python.exe'
$sharedCache = 'artifacts\gingivitis-detection\box-jitter-shared-cache-20261203'
$detector = 'artifacts\gingivitis-detection\candidate-region-recall-retrain-rerun\detector_best.pt'
$classifier = 'artifacts\gingivitis-detection\candidate-region-recall-retrain-rerun\classifier_best.pt'

$common = @(
    '-m', 'app.gingivitis_detection.two_stage_pilot',
    '--detector-checkpoint', $detector,
    '--classifier-initial-checkpoint', $classifier,
    '--detector-epochs', '0', '--classifier-epochs', '50',
    '--classifier-batch', '16', '--patience', '5', '--workers', '0',
    '--classifier-context-padding', '.30', '--classifier-context-size', '224',
    '--classifier-crop-cache-dir', $sharedCache,
    '--classifier-jitter-center-fraction', '.15',
    '--classifier-jitter-scale-fraction', '.15'
)

$arms = @(
    @{ seed = '42'; arm = 'control' }, @{ seed = '42'; arm = 'jitter' },
    @{ seed = '314'; arm = 'control' }, @{ seed = '314'; arm = 'jitter' },
    @{ seed = '2718'; arm = 'control' }, @{ seed = '2718'; arm = 'jitter' }
)

foreach ($entry in $arms) {
    $name = "box-jitter-$($entry.arm)-s$($entry.seed)-protocol-v1-20261203"
    $output = "artifacts\gingivitis-detection\$name"
    if (Test-Path $output) { throw "Refusing to overwrite existing arm: $output" }
    $arguments = $common + @('--output', $output, '--seed', $entry.seed)
    if ($entry.arm -eq 'jitter') { $arguments += '--classifier-box-jitter' }
    & $python @arguments *>&1 | Tee-Object -FilePath "artifacts\gingivitis-detection\$name.log"
    if ($LASTEXITCODE -ne 0) { throw "Arm failed: $name. Queue halted; rerun from scratch." }
}
