# Compile diff_gaussian_rasterization_32d for this laptop's GPU (RTX 40xx = sm_89).
# Needs: Visual Studio 2022 Build Tools with "Desktop development with C++", and the CUDA 12.8 toolkit.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw "Visual Studio Build Tools (C++) not found: winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override ""--quiet --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended""" }
if (-not $env:CUDA_PATH) { $d = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"; if (Test-Path "$d\bin\nvcc.exe") { $env:CUDA_PATH = $d; $env:CUDA_HOME = $d; $env:PATH = "$d\bin;$env:PATH" } }
if (-not $env:CUDA_PATH) { throw "CUDA toolkit not found (CUDA_PATH unset): install CUDA 12.8 from developer.nvidia.com/cuda-12-8-0-download-archive, then open a new PowerShell" }
$vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
$src = Resolve-Path "repo\third_party\diff-gaussian-rasterization-32d"
$py = (Resolve-Path ".venv\Scripts\python.exe").Path
# set the build variables here, not with cmd's "set X=Y && ...", which keeps the space before && in the value
# (TORCH_CUDA_ARCH_LIST="8.9 " -> "Unknown CUDA arch ()"); cmd /c inherits them
$env:DISTUTILS_USE_SDK = "1"
$env:TORCH_CUDA_ARCH_LIST = "8.9"
$env:NVCC_APPEND_FLAGS = "-allow-unsupported-compiler"
$env:MAX_JOBS = "4"
cmd /c "call ""$vcvars"" && ""$py"" -m pip install --no-build-isolation ""$src"""
if ($LASTEXITCODE -ne 0) { throw "build failed" }
Write-Host "rasterizer built and installed into .venv"
