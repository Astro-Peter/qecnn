@echo off
setlocal
pushd "%~dp0" || exit /b 1
python -c "from model import main; main('train')"
set "EXIT_CODE=%ERRORLEVEL%"
pause
popd
exit /b %EXIT_CODE%
