@echo off
setlocal
cd /d "%~dp0.."
set "SIM=%~dp0.venvs\mrbtp-demo-py312\Scripts\python.exe"
if not exist "%SIM%" set "SIM=python"
"%SIM%" -B -X utf8 -m research.protocols.azure_sign_in
pause
