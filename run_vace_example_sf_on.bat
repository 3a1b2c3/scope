@echo off
setlocal enableextensions
REM ==========================================================================
REM VACE-Benchmark LOCAL example (no HF download) -> render->real.
REM Self-Forcing ON: stacks the Self-Forcing DMD LoRA (Rank32) on top of the
REM combined MemFlow+VACE at --sf_scale > 0. Additive -- the LoRA targets the
REM same Wan2.1-1.3B base that VACE plugs into, so it composes with MemFlow's
REM built-in distillation. Pairs with run_vace_example_sf_off.bat (A/B).
REM Uses local assets\examples\<EX>\src_video.mp4 as the VACE control (raw).
REM
REM Examples: depth pose gray scribble flow layout inpainting outpainting
REM           face firstframe object swap_anything reference_anything expand_anything txt2vid
REM
REM Usage:
REM   run_vace_example_sf_on.bat depth
REM   run_vace_example_sf_on.bat pose  a person running, photorealistic
REM   set SFSCALE=1.0 first to push the LoRA harder (default 0.5)
REM Output: out\vace_ex_<EX>_sfon.mp4
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "ASSETS=C:\workspace\world\VACE-Benchmark\assets\examples"
set "SFLORA=C:\workspace\world\Wan_SelfForcing\Wan2.1_T2V_1.3B_SelfForcing_DMD-FP16-LoRA-Rank32.safetensors"
set "SCALE=1.0"
set "FRAMES=16"
set "HEIGHT=480"
set "WIDTH=832"
if not defined SFSCALE set "SFSCALE=0.5"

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
set "OUT=%SCOPE%\out\vace_ex_%EX%_sfon.mp4"

if not exist "%VIDEO%" ( echo ERROR: no src_video for example '%EX%': %VIDEO% & exit /b 1 )
if not exist "%SFLORA%" ( echo ERROR: Self-Forcing LoRA not found: %SFLORA% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo VACE example (local) -> render-^>real   SELF-FORCING ON (+DMD LoRA)
echo   example  : %EX%
echo   control  : %VIDEO%
echo   prompt   : %PROMPT%
echo   size     : %FRAMES%f/chunk  %HEIGHT%x%WIDTH%   sf_scale: %SFSCALE%
echo   sf_lora  : %SFLORA%
echo   output   : %OUT%
echo ============================================================
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --ref_image "" --prompt "%PROMPT%" --control raw --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --sf_scale %SFSCALE% --sf_lora "%SFLORA%" --out "%OUT%"
