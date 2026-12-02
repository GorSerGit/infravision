@echo off
pushd "%~dp0"
".venv-gpu\Scripts\python.exe" -u prepare_and_train_reviewed.py %*
set "rc=%errorlevel%"
popd
echo Exit code: %rc%
pause
exit /b %rc%
