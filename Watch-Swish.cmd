@echo off
setlocal
cd /d "%~dp0"
if not exist out mkdir out
for /f %%i in ('powershell.exe -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmss"') do set "stamp=%%i"
echo Open your game on the primary monitor. Select only the video and press Enter.
echo Keep Swish outside that area. Press Q in Swish to save your session.
".venv\Scripts\python.exe" -u live.py --v7 --log "out\watch-%stamp%.json"
if not exist "out\watch-%stamp%.json" (
  echo Session ended with an error.
) else (
  echo Session saved in out\watch-%stamp%.json
)
pause
