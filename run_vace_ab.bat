@echo off
setlocal enableextensions
REM ==========================================================================
REM Self-Forcing A/B SWEEP for one VACE-Benchmark LOCAL example (no HF download).
REM Runs the combined MemFlow+VACE pipeline 3x on the SAME control video, varying
REM only the Self-Forcing DMD LoRA scale:  0 (baseline) -> 0.5 -> 1.0.
REM Writes 3 distinct mp4s so you can play them side by side.
REM
REM Examples: depth pose gray scribble flow layout inpainting outpainting
REM           face firstframe object swap_anything reference_anything expand_anything txt2vid
REM
REM Usage:
REM   run_vace_ab.bat depth
REM   run_vace_ab.bat pose a person running, photorealistic
REM Outputs: out\vace_ex_<EX>_sf0.mp4  _sf0p5.mp4  _sf1p0.mp4
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "ASSETS=C:\workspace\world\VACE-Benchmark\assets\examples"
set "SFLORA=C:\workspace\world\Wan_SelfForcing\Wan2.1_T2V_1.3B_SelfForcing_DMD-FP16-LoRA-Rank32.safetensors"
set "SCALE=1.0"
set "FRAMES=16"
set "HEIGHT=480"
set "WIDTH=832"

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
if not exist "%VIDEO%" ( echo ERROR: no src_video for example '%EX%': %VIDEO% & exit /b 1 )
if not exist "%SFLORA%" ( echo ERROR: Self-Forcing LoRA not found: %SFLORA% & exit /b 1 )
cd /d "%SCOPE%"

echo ============================================================
echo VACE example A/B sweep   example=%EX%   %HEIGHT%x%WIDTH%  %FRAMES%f/chunk
echo   control : %VIDEO%
echo   prompt  : %PROMPT%
echo ============================================================

echo.
echo #### 1/3  sf_scale 0    (baseline: MemFlow distillation only) ####
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --ref_image "" --prompt "%PROMPT%" --control raw --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --sf_scale 0 --out "%SCOPE%\out\vace_ex_%EX%_sf0.mp4"

echo.
echo #### 2/3  sf_scale 0.5  (+DMD LoRA, moderate) ####
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --ref_image "" --prompt "%PROMPT%" --control raw --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --sf_scale 0.5 --sf_lora "%SFLORA%" --out "%SCOPE%\out\vace_ex_%EX%_sf0p5.mp4"

echo.
echo #### 3/3  sf_scale 1.0  (+DMD LoRA, full) ####
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "%VIDEO%" --ref_image "" --prompt "%PROMPT%" --control raw --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --sf_scale 1.0 --sf_lora "%SFLORA%" --out "%SCOPE%\out\vace_ex_%EX%_sf1p0.mp4"

echo.
echo ==== DONE. Compare side by side: ====
echo   %SCOPE%\out\vace_ex_%EX%_sf0.mp4
echo   %SCOPE%\out\vace_ex_%EX%_sf0p5.mp4
echo   %SCOPE%\out\vace_ex_%EX%_sf1p0.mp4
