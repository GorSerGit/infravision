@echo off
setlocal
set "first=%~1"
set "second=%~2"
if "%first%"=="" set "first=%USERPROFILE%\Downloads\doc-1795639569.zip"
if "%second%"=="" set "second=%USERPROFILE%\Downloads\doc-1795639519.zip"
pushd "%~dp0" || exit /b 1
".venv-gpu\Scripts\python.exe" -u train_supplier_dss.py "%first%" "%second%" %3 %4 %5 %6 %7 %8 %9
set "rc=%errorlevel%"
popd
exit /b %rc%
