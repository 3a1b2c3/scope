@echo off
setlocal enableextensions
REM ==========================================================================
REM VIDEO-DRIVEN MemFlow + VACE (output FOLLOWS the control video).
REM (Repointed to the v2v runner so this bat = the video-driven path.)
REM Output: C:\workspace\world\scope\out\memflow_v2v.mp4
REM
REM Usage:  run_memflow_vace.bat a panda walking, photorealistic
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\LTX_LORA\New folder\coarse-control-video-1.mp4"
set "OUT=C:\workspace\world\scope\out\memflow_v2v.mp4"
set "CONTROL=raw"
set "SCALE=1.0"
set "FRAMES=12"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"

echo ============================================================
echo MemFlow + VACE  ^(VIDEO-DRIVEN -- follows control video^)
echo   control video : %VIDEO%
echo   prompt        : %PROMPT%
echo   output        : %OUT%
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --prompt "%PROMPT%" --control %CONTROL% --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --out "%OUT%"
