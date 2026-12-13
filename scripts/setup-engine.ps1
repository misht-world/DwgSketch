# Создаёт окружение движка (engine\.venv), ставит зависимости (PyTorch с CUDA, если есть видеокарта NVIDIA)
# и скачивает модели (~0.9 ГБ). Нужен Python 3.11+ (python.org или py launcher).
#   powershell -ExecutionPolicy Bypass -File scripts\setup-engine.ps1 [-Cpu] [-NoModels]
param([switch]$Cpu, [switch]$NoModels)
$ErrorActionPreference = 'Stop'
$engine = Join-Path (Split-Path -Parent $PSScriptRoot) 'engine'
$venv = Join-Path $engine '.venv'
$py = Join-Path $venv 'Scripts\python.exe'

if (-not (Test-Path $py)) {
    $launcher = if (Get-Command py -ErrorAction SilentlyContinue) { 'py' } else { 'python' }
    & $launcher -3 -m venv $venv 2>$null
    if ($LASTEXITCODE -ne 0) { & python -m venv $venv }
    if (-not (Test-Path $py)) { throw 'Python 3.11+ not found. Install it from python.org and retry.' }
}
& $py -m pip install --upgrade pip
$hasGpu = (-not $Cpu) -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($hasGpu) { & $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 }
else { & $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu }
& $py -m pip install numpy scipy opencv-python-headless scikit-image ezdxf pillow shapely "transformers>=4.50,<5" accelerate huggingface_hub
if ($LASTEXITCODE -ne 0) { throw 'pip failed' }
if (-not $NoModels) {
    Push-Location $engine
    try { & $py -m dwgsketch_engine setup } finally { Pop-Location }
}
Write-Host "Engine ready: $py"
