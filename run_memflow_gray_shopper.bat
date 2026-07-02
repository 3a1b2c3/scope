@echo off
setlocal enableextensions
REM ==========================================================================
REM MemFlow + VACE on the GRAY example ("shopper" scene), local assets, no DL.
REM Control = gray\src_video.mp4 (grayscale structural control) -> recolor to a
REM photoreal shopper. Self-Forcing off by default; set SFSCALE=0.5 to stack the
REM DMD LoRA (targets the same 1.3B base).
REM
REM Usage:
REM   run_memflow_gray_shopper.bat
REM   run_memflow_gray_shopper.bat a woman shopping for groceries, photorealistic
REM   set SFSCALE=0.5 && run_memflow_gray_shopper.bat
REM Output: out\gray_shopper_sf<scale>.mp4
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "SHOPPER=C:\workspace\world\VACE-Benchmark\assets\examples\gray\shopper"
set "VIDEO=%SHOPPER%\coarse-control-video-1.mp4"
set "REF=%SHOPPER%\control1-81.png"
set "SCALE=1.0"
set "FRAMES=16"
set "HEIGHT=480"
set "WIDTH=832"
if not defined SFSCALE set "SFSCALE=0"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=a shopper walking through a grocery store, photorealistic, cinematic lighting, realistic detailed textures and materials, natural daylight, sharp focus, high detail"

set "TAG=%SFSCALE:.=p%"
set "OUT=%SCOPE%\out\gray_shopper_sf%TAG%.mp4"

if not exist "%VIDEO%" ( echo ERROR: shopper control video not found: %VIDEO% & exit /b 1 )
if not exist "%REF%" ( echo ERROR: shopper ref image not found: %REF% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo MemFlow + VACE  gray/"shopper"  render-^>real
echo   control  : %VIDEO%
echo   ref image: %REF%
echo   prompt   : %PROMPT%
echo   size     : %FRAMES%f/chunk  %HEIGHT%x%WIDTH%   sf_scale: %SFSCALE%
echo   output   : %OUT%
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --ref_image "%REF%" --prompt "%PROMPT%" --control raw --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --sf_scale %SFSCALE% --out "%OUT%"
