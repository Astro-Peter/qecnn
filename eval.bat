@echo off
cd /d "%~dp0" || exit /b 1
python -c "from model import main; main('evaluate')"
