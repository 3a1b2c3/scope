@echo off
setlocal enableextensions
REM ==========================================================================
REM LTX-2.3 (22B FP8) streaming render->real with 3DREAL-light, via scope-ltx-2.
REM Streams udp://127.0.0.1:9000 (view_stream.bat) + saves out\ltx2.mkv.
REM LTX frame counts snap to 8n+1 (min chunk 9). Slower than memflow (22B).
REM Usage:
REM   run_ltx2_stream.bat                          T2V, prompt "photorealistic..."
REM   run_ltx2_stream.bat a city street at night   custom prompt (T2V)
REM (for video-driven, add --video in the command; see run_ltx2_stream.py)
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "URL=udp://127.0.0.1:9000"
set "SAVE=C:\workspace\world\scope\out\ltx2.mkv"
set "FRAMES=9"
set "STEPS=8"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic, cinematic, realistic detail"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"
echo LTX-2.3 stream ^| prompt: %PROMPT% ^| watch: view_stream.bat ^| Ctrl+C to stop
REM Call the venv python DIRECTLY (not "uv run") -- uv re-syncs the env each run and
REM chokes on scope-ltx-2's corrupt sageattention linux wheel. Direct python skips that.
".venv\Scripts\python.exe" -m scope.core.pipelines.memflow.run_ltx2_stream --prompt "%PROMPT%" --frames %FRAMES% --steps %STEPS% --height %HEIGHT% --width %WIDTH% --url "%URL%" --save "%SAVE%"
