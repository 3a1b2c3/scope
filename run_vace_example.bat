@echo off
setlocal enableextensions
REM ==========================================================================
REM Run render->real on a VACE-Benchmark example's CONTROL video (src_video.mp4)
REM via Wan2.1-VACE + MemFlow. The example's src_video is the VACE control
REM (depth map for depth/, DWPose for pose/, scribble for scribble/, etc.) so it
REM feeds straight in as --control raw (preprocessing already baked into src_video).
REM
REM Examples: depth pose gray scribble flow layout inpainting outpainting
REM           face firstframe object swap_anything reference_anything expand_anything txt2vid
REM
REM Usage:
REM   run_vace_example.bat depth
REM   run_vace_example.bat pose  a person running, photorealistic
REM Output: out\vace_<example>.mp4
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "ASSETS=C:\workspace\world\VACE-Benchmark\assets\examples"
set "SCALE=1.0"
set "FRAMES=12"
set "HEIGHT=320"
set "WIDTH=576"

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
set "OUT=%ASSETS%\%EX%\memflow_out.mp4"

if not exist "%VIDEO%" ( echo ERROR: no src_video for example '%EX%': %VIDEO% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo VACE-Benchmark example -> render-^>real  (Wan2.1-VACE + MemFlow)
echo   example  : %EX%
echo   control  : %VIDEO%
echo   prompt   : %PROMPT%
echo   size     : %FRAMES%f/chunk  %HEIGHT%x%WIDTH%
echo   output   : %OUT%
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --ref_image "" --prompt "%PROMPT%" --control raw --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --out "%OUT%"
