@echo off
setlocal enableextensions
REM TEST 1: VACE-Benchmark depth sample with its REAL prompt @ 832x480 (memflow Wan-VACE).
REM Downloads the sample's src_video + uses its actual en_prompt. Best quality test.
REM Output: C:\workspace\world\scope\out\bench_real_depth_<id>.mp4
cd /d "C:\workspace\world\scope"
uv run python run_vace_bench.py --source real --subtask depth --n 0 --frames 16 --height 480 --width 832
