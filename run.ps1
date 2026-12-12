# Use one thread per numerical library before importing the Python packages.
$ErrorActionPreference = "Stop"
$python = $env:WALL_FLUX_PYTHON
if (-not $python) {
    $python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $python)) {
        $python = Join-Path $HOME "miniconda3\envs\math-modeling\python.exe"
    }
}
$python = (Resolve-Path -LiteralPath $python).Path
$prefix = Split-Path -Parent $python
if (Test-Path -LiteralPath "$prefix\Library\bin") {
    $env:CONDA_PREFIX = $prefix
    $env:PATH = "$prefix;$prefix\Library\bin;$prefix\Scripts;$env:PATH"
}
if ($env:WALL_FLUX_VENDOR) { $env:PYTHONPATH = (Resolve-Path -LiteralPath $env:WALL_FLUX_VENDOR).Path }
foreach ($name in 'OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS') {
    [Environment]::SetEnvironmentVariable($name, '1','Process')
}
$env:MKL_DYNAMIC = 'FALSE'
$env:OMP_DYNAMIC = 'FALSE'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLBACKEND = 'Agg'
$env:MPLCONFIGDIR = Join-Path $PSScriptRoot '.mpl'
Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -B -X utf8 -u @args
    if ($LASTEXITCODE -ne 0) { throw "Python returned $LASTEXITCODE" }
} finally { Pop-Location }
