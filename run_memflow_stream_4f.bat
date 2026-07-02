@echo off
setlocal enableextensions
REM Copy of run_memflow_stream.bat with FRAMES=4.
REM WARNING: 4 frames CRASHES (temporal conv kernel=3 needs more latents). 8 is the floor.
REM Kept per request; expect a RuntimeError. Use run_memflow_stream_8f.bat instead.
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\LTX_LORA\New folder\coarse-control-video-1.mp4"
set "REF=C:\workspace\world\LTX_LORA\New folder\control1-81.png"
set "URL=udp://127.0.0.1:9000"
set "SAVE=C:\workspace\world\scope\out\stream_4f.mkv"
set "FRAMES=4"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"
echo MemFlow stream FRAMES=4  ^(WARNING: likely RuntimeError -- 8 is the floor^)
uv run python -m scope.core.pipelines.memflow.run_memflow_stream --video "%VIDEO%" --ref_image "%REF%" --prompt "%PROMPT%" --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --url "%URL%" --save "%SAVE%" --loop 0
