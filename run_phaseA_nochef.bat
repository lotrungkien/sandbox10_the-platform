@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
rem Control run: same as phase A, but the chef's food never gets better
python evolve.py --no-chef --out runs/phaseA_nochef
pause
