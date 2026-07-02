@echo off
setlocal enableextensions
REM ==========================================================================
REM Wan2.1-VACE + MemFlow, VIDEO-DRIVEN render->real WITH IMAGE conditioning.
REM   control video : long\Rob-parkour_29s.mp4   -> VACE vace_input_frames (structure)
REM   ref image     : long\image_b4c5a2e8.png    -> VACE vace_ref_images   (the LOOK)
REM Unlike LTX2 v2v (i2v first-frame gets overwritten by the control guide), VACE
REM has a dedicated reference-image slot, so the conditioning image actually applies.
REM Output: out\memflow_long.mp4
REM Usage:
REM   run_memflow_long.bat                 (default "photorealistic")
REM   run_memflow_long.bat <your prompt>   (override)
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\coarse2real\inference\control_videos\long\Rob-parkour_29s.mp4"
set "REF=C:\workspace\world\coarse2real\inference\control_videos\long\image_b4c5a2e8.png"
set "OUT=C:\workspace\world\scope\out\memflow_long.mp4"
set "CONTROL=raw"
set "SCALE=1.0"
set "REFEVERY=4"
set "FRAMES=12"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
if not exist "%VIDEO%" ( echo ERROR: control video not found: %VIDEO% & exit /b 1 )
if not exist "%REF%" ( echo ERROR: ref image not found: %REF% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo MemFlow + Wan2.1-VACE  ^(VIDEO-DRIVEN + IMAGE conditioning^)
echo   control video : %VIDEO%
echo   ref image     : %REF%
echo   control mode  : %CONTROL%   scale: %SCALE%
echo   prompt        : %PROMPT%
echo   size          : %FRAMES%f/chunk  %HEIGHT%x%WIDTH%
echo   output        : %OUT%
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --ref_image "%REF%" --prompt "%PROMPT%" --control %CONTROL% --scale %SCALE% --ref_every %REFEVERY% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --out "%OUT%"
