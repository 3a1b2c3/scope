@echo off
setlocal enableextensions
REM ==========================================================================
REM LTX-2.3 (22B FP8) + 3DREAL-light, VIDEO-DRIVEN (v2v) render->real.
REM   control video : coarse2real\...\long\Rob-parkour.mp4   (structure / IC-LoRA guide)
REM   control image : coarse2real\...\long\image_b4c5a2e8.png (look anchor + blend-correction)
REM   conditioning  : --ref_blend 0.4 continuously holds the look (counters drift).
REM Streams udp://127.0.0.1:9000 (view_stream.bat) + saves out\ltx2_long.mkv.
REM Usage:
REM   run_ltx2_long.bat                 (default "photorealistic")
REM   run_ltx2_long.bat <your prompt>   (override)
REM Tip: add  --chunks 20  to the python line for a finite file you can remux.
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\coarse2real\inference\control_videos\long\Rob-parkour.mp4"
set "REF=C:\workspace\world\coarse2real\inference\control_videos\long\image_b4c5a2e8.png"
set "URL=udp://127.0.0.1:9000"
set "SAVE=C:\workspace\world\scope\out\ltx2_long.mkv"
set "LORA=C:\workspace\world\LTX_LORA\3DREAL-strong.safetensors"
set "SCALE=1.0"
set "STRENGTH=1.0"
set "REFBLEND=0.7"
set "FRAMES=9"
set "STEPS=4"
set "HEIGHT=320"
set "WIDTH=576"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
if not exist "%VIDEO%" ( echo ERROR: control video not found: %VIDEO% & exit /b 1 )
if not exist "%REF%" ( echo ERROR: control image not found: %REF% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo LTX-2.3 + 3DREAL  v2v STREAM  (long control + image conditioning)
echo   video     : %VIDEO%
echo   ref image : %REF%
echo   prompt    : %PROMPT%
echo   ref_blend : %REFBLEND%   frames: %FRAMES%   steps: %STEPS%   res: %HEIGHT%x%WIDTH%
echo   watch     : view_stream.bat   (VLC udp://@127.0.0.1:9000)
echo   Ctrl+C to stop.
echo ============================================================
".venv\Scripts\python.exe" -m scope.core.pipelines.memflow.run_ltx2_stream --video "%VIDEO%" --ref "%REF%" --prompt "%PROMPT%" --lora "%LORA%" --scale %SCALE% --control_strength %STRENGTH% --ref_blend %REFBLEND% --frames %FRAMES% --steps %STEPS% --height %HEIGHT% --width %WIDTH% --once --url "%URL%" --save "%SAVE%"
