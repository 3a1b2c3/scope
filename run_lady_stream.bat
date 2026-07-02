@echo off
setlocal enableextensions
REM ==========================================================================
REM Stream render->real: control_videos\2\blocky_left.mp4 -> "lady shopping".
REM Prompt-driven look (no coarse ref). frames=8 (lower latency; 8 is the floor).
REM Streams udp://127.0.0.1:9000 (view_stream.bat) + saves out\lady.mkv. Ctrl+C to stop.
REM Usage:  run_lady_stream.bat                 (default lady-shopping prompt)
REM         run_lady_stream.bat <your prompt>   (override)
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\coarse2real\inference\control_videos\2\blocky_left.mp4"
set "URL=udp://127.0.0.1:9000"
set "SAVE=C:\workspace\world\scope\out\lady.mkv"
set "SCALE=1.0"
set "FRAMES=8"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic young woman shopping in a city street, holding shopping bags, stylish coat, realistic face and clothing, cinematic natural lighting, sharp detail, film grain"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"

echo ============================================================
echo MemFlow + VACE  STREAM  "lady shopping"
echo   video  : %VIDEO%
echo   prompt : %PROMPT%
echo   frames : %FRAMES%   scale: %SCALE%
echo   watch  : view_stream.bat   (VLC udp://@127.0.0.1:9000)
echo   Ctrl+C to stop.
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_stream --video "%VIDEO%" --ref_image "" --prompt "%PROMPT%" --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --url "%URL%" --save "%SAVE%" --loop 0
