@echo off
setlocal enableextensions
REM ==========================================================================
REM Convert an RGB video into an OPTICAL FLOW visualization video (RAFT).
REM Feed the result as VACE structural control (--control raw). Flow encodes
REM MOTION only (no texture), so it leaks even less source look than depth --
REM good when a game/blocky style bleeds through with depth control.
REM Knobs (env):  set HEIGHT=480   set WIDTH=832   set FPS=16   set FLOWSIZE=large
REM Usage:
REM   make_flow.bat                                    (default: robot example)
REM   make_flow.bat "C:\path\to\control.mp4"
REM   make_flow.bat "C:\path\to\control.mp4" "C:\path\to\out_flow.mp4"
REM Default out: <video>_flow.mp4 next to the source.
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
if not defined HEIGHT set "HEIGHT=480"
if not defined WIDTH set "WIDTH=832"
if not defined FPS set "FPS=16"
if not defined FLOWSIZE set "FLOWSIZE=small"

set "VIDEO=%~1"
if "%VIDEO%"=="" set "VIDEO=C:\workspace\world\VACE-Benchmark\assets\examples\gray\long\Rob-parkour_29s.mp4"
set "OUT=%~2"
set "OUTARG="
if not "%OUT%"=="" set "OUTARG=--out "%OUT%""

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
if not exist "%VIDEO%" ( echo ERROR: video not found: %VIDEO% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo Optical-flow preprocess (RAFT %FLOWSIZE%)
echo   input : %VIDEO%
echo   size  : %HEIGHT%x%WIDTH%  @ %FPS%fps
echo ============================================================
uv run python -m scope.core.pipelines.optical_flow.run_flow --video "%VIDEO%" %OUTARG% --height %HEIGHT% --width %WIDTH% --fps %FPS% --model_size %FLOWSIZE%
