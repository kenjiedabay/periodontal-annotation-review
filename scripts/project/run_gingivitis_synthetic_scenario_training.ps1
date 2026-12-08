param(
  [int]$Epochs = 50,
  [int]$Patience = 8,
  [int]$Seed = 42
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$python = Join-Path $root 'backend\.venv\Scripts\python.exe'
$script = Join-Path $root 'scripts\project\train_gingivitis_synthetic_scenario_generator.py'
$output = Join-Path $root 'artifacts\gingivitis-synthetic-scenario-generator-v1'

if (Test-Path -LiteralPath $output) {
  throw "Output already exists: $output. Keep it immutable; choose a new --output path for a later run."
}

& $python $script --epochs $Epochs --patience $Patience --seed $Seed --output $output
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
