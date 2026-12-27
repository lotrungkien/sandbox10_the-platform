@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
rem Phase B: 11 runs. Running this file again skips the finished ones.
python evolve_b.py --mode control --seed 1
python evolve_b.py --mode imposed --seed 1
for %%m in (rule talk sharers) do for %%s in (1 2 3) do python evolve_b.py --mode %%m --seed %%s
python compare.py
pause
