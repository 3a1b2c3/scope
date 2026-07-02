@echo off
setlocal enableextensions
REM Benchmark sample, real prompt, Self-Forcing ON (+DMD LoRA @ 0.5). Output: ..._sfon.mp4
REM Usage: run_vace_bench_sf_on.bat --subtask depth --n 0
cd /d "C:\workspace\world\scope"
uv run python run_vace_bench.py --sf_scale 0.5 --frames 16 --height 480 --width 832 %*
