@echo off
setlocal
cd /d "%~dp0.."
curl.exe --noproxy "*" --max-time 2 -fs http://127.0.0.1:8765/config | findstr.exe /C:"cupX" >nul
if not errorlevel 1 (
  start "" "http://127.0.0.1:8765/"
  exit /b 0
)
set "PYTHONPATH=%CD%\src"
set "SIM=%~dp0.venvs\mrbtp-demo-py312\Scripts\python.exe"
if not exist "%SIM%" (
  echo Simulation environment missing. See docs/overview.md.
  pause
  exit /b 1
)
echo SO-101 local demo: http://127.0.0.1:8765/   Ctrl+C to stop.
"%SIM%" -B -X utf8 -m first_robots.mug_demo --astra
if errorlevel 1 (
  echo Check the existing local server or Azure CLI login. To try offline press any key.
  pause
  "%SIM%" -B -X utf8 -m first_robots.mug_demo
  if errorlevel 1 pause
)
