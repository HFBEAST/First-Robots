@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src"
set "SIM=%~dp0.venvs\mrbtp-demo-py312\Scripts\python.exe"
if not exist "%SIM%" (
  echo Simulation environment missing. See docs/overview.md.
  pause
  exit /b 1
)
set "AZURE_CORE_ENABLE_BROKER_ON_WINDOWS=false"
"%SIM%" -B -X utf8 -m research.protocols.azure_sign_in
echo SO-101 local demo: checking version...   Ctrl+C to stop.
"%SIM%" -B -X utf8 -m first_robots.mug_demo --reuse --astra
if errorlevel 1 (
  echo Check the existing local server or Azure CLI login. To try offline press any key.
  pause
  "%SIM%" -B -X utf8 -m first_robots.mug_demo --reuse
  if errorlevel 1 pause
)
