@echo off
setlocal enableextensions
REM ==========================================================================
REM VIDEO-DRIVEN MemFlow + VACE: output follows the CONTROL VIDEO (motion/pose).
REM   control video -> VACE vace_input_frames -> output follows its structure.
REM Output: C:\workspace\world\scope\out\memflow_v2v.mp4   (NOT memflow_vace.mp4)
REM
REM Usage:
REM   run_memflow_v2v.bat                         default panda prompt
REM   run_memflow_v2v.bat a panda, photorealistic custom prompt
REM
REM This is the video-driven runner (run_memflow_vace_v2v.py), NOT the
REM firstframe-image one (run_memflow_vace.bat -> memflow_vace.mp4, free motion).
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
if "%PROMPT%"=="" set "PROMPT=a panda walking toward the camera in a park, photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"

echo ============================================================
echo MemFlow + VACE  ^(VIDEO-DRIVEN^)
echo   control video : %VIDEO%
echo   control mode  : %CONTROL%   scale: %SCALE%
echo   prompt        : %PROMPT%
echo   size          : %FRAMES%f/chunk  %HEIGHT%x%WIDTH%
echo   output        : %OUT%
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --prompt "%PROMPT%" --control %CONTROL% --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --out "%OUT%"
