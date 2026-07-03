@echo off
setlocal enableextensions enabledelayedexpansion
REM ==========================================================================
REM GENERIC depth-control render->real for ANY folder (no per-folder bat needed).
REM 1) Auto-detects the RGB source: first *.mp4 that is NOT *mask*, *_depth*, or
REM    a memflow_* output.
REM 2) Builds <src>_depth.mp4 once (cached) via Video-Depth-Anything.
REM 3) Renders with that DEPTH map as VACE structural control (CONTROL_VIDEO) ->
REM    matches the paper's depth control instead of raw RGB.
REM Ref image + prompt.txt in the folder are used automatically (NOMASK on).
REM Knobs (env):  set SCALE=0.7   set REFEVERY=1   set SFSCALE=0.5   set FRAMES=16
REM Usage:
REM   run_memflow_folder_depth.bat "C:\path\to\folder"
REM   run_memflow_folder_depth.bat "C:\path\to\folder" a fighter in a ring, photorealistic
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "FOLDER=%~1"
if "%FOLDER%"=="" ( echo ERROR: pass a folder path & exit /b 1 )
if not exist "%FOLDER%\" ( echo ERROR: folder not found: %FOLDER% & exit /b 1 )

REM collect trailing prompt words (everything after the folder arg)
set "PROMPT="
shift
:grab
if "%~1"=="" goto done
if defined PROMPT (set "PROMPT=!PROMPT! %~1") else (set "PROMPT=%~1")
shift
goto grab
:done

REM detect RGB source: first *.mp4 that isn't a mask/depth/output
set "SRC="
for %%F in ("%FOLDER%\*.mp4") do (
    set "N=%%~nxF"
    echo !N! | findstr /i /c:"mask" /c:"_depth" /c:"memflow_" >nul
    if errorlevel 1 if not defined SRC set "SRC=%%~fF"
)
if not defined SRC ( echo ERROR: no RGB source *.mp4 in %FOLDER% & exit /b 1 )

for %%I in ("%SRC%") do set "DEPTH=%%~dpnI_depth.mp4"
if not exist "!DEPTH!" (
    echo Depth map missing -- building it once from: !SRC!
    call "%SCOPE%\make_depth.bat" "!SRC!" "!DEPTH!"
    if errorlevel 1 ( echo ERROR: depth preprocess failed & exit /b 1 )
)

echo ============================================================
echo DEPTH-control render   folder=%FOLDER%
echo   source : !SRC!
echo   depth  : !DEPTH!
echo ============================================================
set "CONTROL_VIDEO=!DEPTH!"
if not defined SCALE set "SCALE=0.7"
if not defined REFEVERY set "REFEVERY=1"
set "NOMASK=1"
call "%SCOPE%\run_memflow_folder.bat" "%FOLDER%" !PROMPT!
