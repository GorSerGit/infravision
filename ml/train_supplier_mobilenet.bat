@echo off
pushd "%~dp0" || exit /b 1
".venv-gpu\Scripts\python.exe" -u train_supplier_mobilenet.py
set "rc=%errorlevel%"
popd
exit /b %rc%
