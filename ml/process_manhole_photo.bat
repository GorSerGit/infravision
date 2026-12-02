@echo off
if "%~1"=="" (
    echo Drag a photo onto this BAT or supply its path as the first argument.
    pause
    exit /b 2
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0process_manhole_photo.ps1" "%~f1"
set "rc=%errorlevel%"
pause
exit /b %rc%
