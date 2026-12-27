# RealFT 4050 kit: the speed test. Plug the laptop in and set Windows power mode to "Best performance" first.
#   powershell -ExecutionPolicy Bypass -File .\run.ps1
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force results | Out-Null
$py = ".\.venv\Scripts\python.exe"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,power.limit --format=csv | Tee-Object results\gpu.txt
& $py bench_4050.py --frames 300 --save-frames --out results\speed.json 2>&1 | Tee-Object results\log.txt
Write-Host "Done. Send back the whole 'results' folder (or paste the table above)."
