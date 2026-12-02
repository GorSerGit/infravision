@echo off
pushd "%~dp0"
".venv-gpu\Scripts\python.exe" -u seed_defect_review.py %*
set "rc=%errorlevel%"
popd
pause
exit /b %rc%
