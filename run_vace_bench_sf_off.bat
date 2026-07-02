@echo off
setlocal enableextensions
REM Benchmark sample, real prompt, Self-Forcing OFF (MemFlow baseline). Output: ..._sfoff.mp4
REM Usage: run_vace_bench_sf_off.bat --subtask depth --n 0
cd /d "C:\workspace\world\scope"
uv run python run_vace_bench.py --sf_scale 0 --frames 16 --height 480 --width 832 %*
