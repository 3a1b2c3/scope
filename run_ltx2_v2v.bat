@echo off
setlocal enableextensions
REM ==========================================================================
REM LTX-2.3 (22B FP8) + 3DREAL-light, VIDEO-DRIVEN (v2v) render->real.
REM Same conditioning files as run_memflow_stream_8f.bat:
REM   control video : coarse-control-video-1.mp4   (structure / IC-LoRA guide)
REM   ref image     : control1-81.png              (look anchor, chunk 0)
REM   prompt        : photorealistic
REM Small chunks (FRAMES=9, the 8n+1 floor) for low latency; lower res 256x448.
REM Streams udp://127.0.0.1:9000 (view_stream.bat) + saves out\ltx2_v2v.mkv.
REM Usage:
REM   run_ltx2_v2v.bat                 (default "photorealistic")
REM   run_ltx2_v2v.bat <your prompt>   (override)
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\LTX_LORA\New folder\coarse-control-video-1.mp4"
set "REF=C:\workspace\world\LTX_LORA\New folder\control1-81.png"
set "URL=udp://127.0.0.1:9000"
set "SAVE=C:\workspace\world\scope\out\ltx2_v2v.mkv"
set "SCALE=1.0"
set "STRENGTH=1.0"
set "FRAMES=9"
set "STEPS=4"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo LTX-2.3 + 3DREAL  v2v STREAM
echo   video    : %VIDEO%
echo   ref      : %REF%
echo   prompt   : %PROMPT%
echo   frames   : %FRAMES%   steps: %STEPS%   res: %HEIGHT%x%WIDTH%
echo   watch    : view_stream.bat   (VLC udp://@127.0.0.1:9000)
echo   Ctrl+C to stop.
echo ============================================================
REM Call the venv python DIRECTLY (not "uv run") -- uv re-syncs and chokes on
REM scope-ltx-2's corrupt sageattention linux wheel. Direct python skips that.
".venv\Scripts\python.exe" -m scope.core.pipelines.memflow.run_ltx2_stream --video "%VIDEO%" --ref "%REF%" --prompt "%PROMPT%" --scale %SCALE% --control_strength %STRENGTH% --frames %FRAMES% --steps %STEPS% --height %HEIGHT% --width %WIDTH% --url "%URL%" --save "%SAVE%"
