@echo off
setlocal enableextensions
REM ==========================================================================
REM STREAM MemFlow + VACE outside Scope (no UI). Pipes frames -> ffmpeg -> UDP.
REM
REM Open the live stream in another app (outside Scope):
REM   ffplay -fflags nobuffer udp://127.0.0.1:9000
REM   VLC:  Media > Open Network Stream > udp://@127.0.0.1:9000
REM   OBS:  Media Source > udp://127.0.0.1:9000
REM
REM Usage:
REM   run_memflow_stream.bat                  default "photorealistic" prompt
REM   run_memflow_stream.bat a city at night  custom prompt
REM Ctrl+C to stop (loops the control video forever).
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\LTX_LORA\New folder\coarse-control-video-1.mp4"
set "REF=C:\workspace\world\LTX_LORA\New folder\control1-81.png"
set "URL=udp://127.0.0.1:9000"
set "SAVE=C:\workspace\world\scope\out\stream.mkv"
set "FRAMES=12"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"

echo ============================================================
echo MemFlow + VACE  ^(STREAMING -> %URL%^)
echo   open it:  ffplay -fflags nobuffer %URL%
echo             VLC:  udp://@127.0.0.1:9000
echo   control : %VIDEO%
echo   ref/look: %REF%
echo   prompt  : %PROMPT%
echo   Ctrl+C to stop.
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_stream --video "%VIDEO%" --ref_image "%REF%" --prompt "%PROMPT%" --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --url "%URL%" --save "%SAVE%" --loop 0
