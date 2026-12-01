@echo off
setlocal
pushd "%~dp0" || exit /b 1
python qecnn.py
set "EXIT_CODE=%ERRORLEVEL%"
pause
popd
exit /b %EXIT_CODE%
