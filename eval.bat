@echo off
setlocal
set "CHECKPOINT=%~f1"
pushd "%~dp0" || exit /b 1
python -c "import sys; from model import main; main('evaluate', checkpoint=sys.argv[1] or None)" "%CHECKPOINT%"
set "EXIT_CODE=%ERRORLEVEL%"
pause
popd
exit /b %EXIT_CODE%
