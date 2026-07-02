@echo off
setlocal enableextensions
REM ==========================================================================
REM VACE-Benchmark LOCAL example (no HF download) -> render->real.
REM Self-Forcing OFF: MemFlow+VACE baseline (MemFlow's own distillation only).
REM Pairs with run_vace_example_sf_on.bat for an apples-to-apples A/B.
REM Uses local assets\examples\<EX>\src_video.mp4 as the VACE control (raw).
REM
REM Examples: depth pose gray scribble flow layout inpainting outpainting
REM           face firstframe object swap_anything reference_anything expand_anything txt2vid
REM
REM Usage:
REM   run_vace_example_sf_off.bat depth
REM   run_vace_example_sf_off.bat pose  a person running, photorealistic
REM Output: out\vace_ex_<EX>_sfoff.mp4
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "ASSETS=C:\workspace\world\VACE-Benchmark\assets\examples"
set "SCALE=1.0"
set "FRAMES=16"
set "HEIGHT=480"
set "WIDTH=832"
set "SFSCALE=0"

set "EX=%~1"
if "%EX%"=="" set "EX=depth"
set "PROMPT="
:grab
shift
if "%~1"=="" goto done
if defined PROMPT (set "PROMPT=%PROMPT% %~1") else (set "PROMPT=%~1")
goto grab
:done
if not defined PROMPT set "PROMPT=photorealistic, cinematic lighting, realistic detailed textures and materials, natural daylight, sharp focus, high detail"

set "VIDEO=%ASSETS%\%EX%\src_video.mp4"
set "OUT=%SCOPE%\out\vace_ex_%EX%_sfoff.mp4"

if not exist "%VIDEO%" ( echo ERROR: no src_video for example '%EX%': %VIDEO% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo VACE example (local) -> render-^>real   SELF-FORCING OFF (baseline)
echo   example  : %EX%
echo   control  : %VIDEO%
echo   prompt   : %PROMPT%
echo   size     : %FRAMES%f/chunk  %HEIGHT%x%WIDTH%   sf_scale: %SFSCALE%
echo   output   : %OUT%
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --ref_image "" --prompt "%PROMPT%" --control raw --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --sf_scale %SFSCALE% --out "%OUT%"
