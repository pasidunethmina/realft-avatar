# RealFT 4050 kit: one-time setup. In PowerShell, from the kit folder:
#   powershell -ExecutionPolicy Bypass -File .\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
function Assert-Ok($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE)" } }

Write-Host "== GPU and driver =="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; Assert-Ok "nvidia-smi"
py -3.11 --version; Assert-Ok "Python 3.11 (winget install -e --id Python.Python.3.11)"
if (-not (Test-Path .venv)) { py -3.11 -m venv .venv; Assert-Ok "venv" }
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install --upgrade pip setuptools wheel ninja; Assert-Ok "pip"

Write-Host "== PyTorch 2.8 + CUDA 12.8 (about 3 GB download) =="
& $py -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128; Assert-Ok "torch"
& $py -m pip install -r requirements.txt; Assert-Ok "packages"

Write-Host "== Gaussian rasterizer =="
if (Test-Path site_extras\diff_gaussian_rasterization_32d) {
  Write-Host "using the prebuilt one in site_extras\"
} else {
  Write-Host "no prebuilt one in site_extras\: compiling it (needs VS 2022 Build Tools + CUDA 12.8 toolkit, see README)"
  & powershell -ExecutionPolicy Bypass -File .\build_rasterizer.ps1; Assert-Ok "rasterizer build"
}
& $py -c "import sys; sys.path.insert(0, 'site_extras'); import torch, diff_gaussian_rasterization_32d; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0))"
Assert-Ok "import check (if it says 'DLL load failed': winget install -e --id Microsoft.VCRedist.2015+.x64)"
Write-Host "Setup done. Now:  powershell -ExecutionPolicy Bypass -File .\run.ps1"
