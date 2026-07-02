@echo off
setlocal enableextensions
REM ==========================================================================
REM Stream render->real for the control_videos\2 data (blocky_left.mp4 + blocky.jpg).
REM Streams to udp://127.0.0.1:9000 (watch with view_stream.bat) + saves out\blocky_stream.mkv.
REM Usage:  run_blocky_stream.bat                 (prompt "photorealistic")
REM         run_blocky_stream.bat a city at night
REM Ctrl+C to stop.
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\coarse2real\inference\control_videos\2\blocky_left.mp4"
set "REF=C:\workspace\world\coarse2real\inference\control_videos\2\blocky.jpg"
set "URL=udp://127.0.0.1:9000"
set "SAVE=C:\workspace\world\scope\out\blocky_stream.mkv"
set "FRAMES=12"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"

echo ============================================================
echo MemFlow + VACE  STREAM  (control_videos\2)
echo   video  : %VIDEO%
echo   ref    : %REF%
echo   prompt : %PROMPT%
echo   watch  : view_stream.bat   (VLC udp://@127.0.0.1:9000)
echo   Ctrl+C to stop.
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_stream --video "%VIDEO%" --ref_image "%REF%" --prompt "%PROMPT%" --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --url "%URL%" --save "%SAVE%" --loop 0
