@echo off
setlocal enableextensions
REM Copy of run_memflow_stream.bat with FRAMES=8 (lower latency; 8 is the working floor).
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\LTX_LORA\New folder\coarse-control-video-1.mp4"
set "REF=C:\workspace\world\LTX_LORA\New folder\control1-81.png"
set "URL=udp://127.0.0.1:9000"
set "SAVE=C:\workspace\world\scope\out\stream_8f.mkv"
set "FRAMES=8"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"
echo MemFlow stream FRAMES=8  ^|  watch: view_stream.bat  ^|  Ctrl+C to stop
uv run python -m scope.core.pipelines.memflow.run_memflow_stream --video "%VIDEO%" --ref_image "%REF%" --prompt "%PROMPT%" --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --url "%URL%" --save "%SAVE%" --loop 0
