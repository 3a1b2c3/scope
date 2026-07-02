@echo off
setlocal enableextensions
REM Run a VACE-Benchmark sample with its REAL prompt (+ ref) through memflow Wan-VACE.
REM Usage:
REM   run_vace_bench.bat --subtask depth --n 0
REM   run_vace_bench.bat --source synthetic --subtask pose --n 2 --frames 16 --height 480 --width 832
set "SCOPE=C:\workspace\world\scope"
if not exist "%SCOPE%" ( echo ERROR: scope not found & exit /b 1 )
cd /d "%SCOPE%"
uv run python run_vace_bench.py %*
