@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0train_overnight.ps1"
set "rc=%errorlevel%"
echo Queue exit code: %rc%
pause
exit /b %rc%
