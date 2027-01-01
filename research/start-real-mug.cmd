@echo off
setlocal
cd /d "%~dp0.."
set "PYTHONPATH=%CD%\src;%CD%"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "SIM=%~dp0.venvs\mrbtp-demo-py312\Scripts\python.exe"
if not exist "%SIM%" (
  echo Simulation environment missing. See docs/overview.md.
  pause
  exit /b 1
)
if not "%~1"=="--no-model" "%SIM%" -B -X utf8 -m research.protocols.azure_sign_in
echo Real photo to simulated motion. Ctrl+C to stop.
"%SIM%" -B -X utf8 -m research.protocols.real_mug_console %*
if errorlevel 1 pause
