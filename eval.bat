@echo off
setlocal
set "CHECKPOINT=%~f1"
cd /d "%~dp0" || exit /b 1
python -c "import sys; from model import main; main('evaluate', checkpoint=sys.argv[1] or None)" "%CHECKPOINT%"
