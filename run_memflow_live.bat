@echo off
setlocal enableextensions
REM ==========================================================================
REM LIVE-input MemFlow + VACE: ingest a video STREAM (PyAV) -> render->real -> stream out.
REM Source can be a file (played live) or a network URL (rtsp/udp/rtmp/http).
REM Watch with view_stream.bat  (VLC udp://@127.0.0.1:9000).
REM
REM Usage:
REM   run_memflow_live.bat                       default file source, "photorealistic"
REM   run_memflow_live.bat a city at night       custom prompt
REM Ctrl+C to stop.
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "SOURCE=C:\workspace\world\coarse2real\inference\control_videos\New folder\coarse-control-video-1.mp4"
set "REF=C:\workspace\world\coarse2real\inference\control_videos\New folder\control1-81.png"
set "URL=udp://127.0.0.1:9000"
set "SAVE=C:\workspace\world\scope\out\live.mkv"
set "FRAMES=12"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"

echo ============================================================
echo MemFlow + VACE  LIVE input -> stream  (%URL%)
echo   source : %SOURCE%
echo   ref    : %REF%
echo   prompt : %PROMPT%
echo   watch  : view_stream.bat   (VLC udp://@127.0.0.1:9000)
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_live --source "%SOURCE%" --ref_image "%REF%" --prompt "%PROMPT%" --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --url "%URL%" --save "%SAVE%" --loop
