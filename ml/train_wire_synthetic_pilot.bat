@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0train_wire_synthetic_pilot.ps1"
set "rc=%errorlevel%"
echo Exit code: %rc%
pause
exit /b %rc%
