@echo off
setlocal enableextensions
REM ==========================================================================
REM Convert an RGB control video into a temporally-consistent DEPTH video
REM (Video-Depth-Anything). Feed the result as VACE structural control
REM (--control raw) to match the paper's depth-based control instead of raw RGB.
REM Knobs (env):  set HEIGHT=480   set WIDTH=832   set FPS=16
REM Usage:
REM   make_depth.bat                                   (default: robot example)
REM   make_depth.bat "C:\path\to\control.mp4"
REM   make_depth.bat "C:\path\to\control.mp4" "C:\path\to\out_depth.mp4"
REM Default out: <video>_depth.mp4 next to the source.
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
if not defined HEIGHT set "HEIGHT=480"
if not defined WIDTH set "WIDTH=832"
if not defined FPS set "FPS=16"

set "VIDEO=%~1"
if "%VIDEO%"=="" set "VIDEO=C:\workspace\world\VACE-Benchmark\assets\examples\gray\long\Rob-parkour_29s.mp4"
set "OUT=%~2"
set "OUTARG="
if not "%OUT%"=="" set "OUTARG=--out "%OUT%""

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
if not exist "%VIDEO%" ( echo ERROR: video not found: %VIDEO% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo Depth preprocess (Video-Depth-Anything)
echo   input : %VIDEO%
echo   size  : %HEIGHT%x%WIDTH%  @ %FPS%fps
echo ============================================================
uv run python -m scope.core.pipelines.video_depth_anything.run_depth --video "%VIDEO%" %OUTARG% --height %HEIGHT% --width %WIDTH% --fps %FPS%
