# Frozen Validation decoder audits for the completed trained-epoch amendment.
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$backend = Split-Path -Parent $PSScriptRoot
Set-Location $backend
$python = Join-Path $backend '.venv\Scripts\python.exe'
$arms = @(
    'box-jitter-control-s42-amendment-v1-20261204', 'box-jitter-jitter-s42-amendment-v1-20261204',
    'box-jitter-control-s314-amendment-v1-20261204', 'box-jitter-jitter-s314-amendment-v1-20261204',
    'box-jitter-control-s2718-amendment-v1-20261204', 'box-jitter-jitter-s2718-amendment-v1-20261204'
)
foreach ($name in $arms) {
    $model = "artifacts\gingivitis-detection\$name"
    $output = "artifacts\gingivitis-detection\$name-validation-audit"
    if (Test-Path $output) { throw "Refusing to overwrite existing audit: $output" }
    & $python -m app.gingivitis_detection.decoder_ablation_audit --model-dir $model --output $output --detector-threshold .80 --minimum-iou .50 --bootstrap-iterations 1000 --bootstrap-seed 20261203 *>&1 |
        Tee-Object -FilePath "artifacts\gingivitis-detection\$name-validation-audit.log"
    if ($LASTEXITCODE -ne 0) { throw "Audit failed: $name" }
}
