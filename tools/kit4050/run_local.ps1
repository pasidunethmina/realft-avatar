# RealFT Call: draw the other people's faces on THIS laptop's GPU.
#   one-time:  .\.venv\Scripts\python.exe -m pip install websockets
#   then:      powershell -ExecutionPolicy Bypass -File .\run_local.ps1
# Leave this window open during the call. In another window, open the tunnel to the call server:
#   ssh -N -L 8790:127.0.0.1:8790 uni2
# and browse to http://localhost:8790 ; tick "Draw faces on this computer" on the join screen.
# (no "Stop" on errors here: Windows PowerShell 5 turns any text Python prints on stderr into a fatal error)
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
cmd /c """$py"" -c ""import websockets"" >nul 2>&1"
if ($LASTEXITCODE -ne 0) { cmd /c """$py"" -m pip install websockets" }
cmd /c """$py"" local_renderer.py $args"
