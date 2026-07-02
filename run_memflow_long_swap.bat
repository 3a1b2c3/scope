@echo off
setlocal enableextensions
REM ==========================================================================
REM CHECKPOINT-SWAP variant of run_memflow_long.bat. Routes to the _swapbase
REM runner so GENERATOR can point at an ALTERNATE causal-1.3B base.pt.
REM   set GENERATOR=C:\path\to\alt_base.pt   (unset = default MemFlow base.pt,
REM                                            i.e. identical to run_memflow_long.bat)
REM Same long control video + ref image + knobs as run_memflow_long.bat.
REM Output is NAMED AFTER THE MODEL so swaps don't overwrite each other:
REM   out\memflow_long_<modeltag>.mp4   (<modeltag> = base, or the base.pt basename)
REM Usage:
REM   run_memflow_long_swap.bat
REM   set GENERATOR=C:\path\to\alt_base.pt && run_memflow_long_swap.bat <prompt>
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "VIDEO=C:\workspace\world\coarse2real\inference\control_videos\long\Rob-parkour_29s.mp4"
set "REF=C:\workspace\world\coarse2real\inference\control_videos\long\image_b4c5a2e8.png"
set "CONTROL=raw"
set "SCALE=1.0"
set "REFEVERY=4"
set "FRAMES=12"
set "HEIGHT=320"
set "WIDTH=576"
set "GENMODULE=scope.core.pipelines.memflow.run_memflow_vace_v2v_swapbase"

REM model tag = GENERATOR checkpoint basename (no ext); "base" when unset
set "MODELTAG=base"
if defined GENERATOR for %%G in ("%GENERATOR%") do set "MODELTAG=%%~nG"
set "GENARG="
if defined GENERATOR set "GENARG=--generator "%GENERATOR%""
set "OUT=%SCOPE%\out\memflow_long_%MODELTAG%.mp4"

set "PROMPT=%*"
if "%PROMPT%"=="" set "PROMPT=photorealistic"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
if not exist "%VIDEO%" ( echo ERROR: control video not found: %VIDEO% & exit /b 1 )
if not exist "%REF%" ( echo ERROR: ref image not found: %REF% & exit /b 1 )
if defined GENERATOR if not exist "%GENERATOR%" ( echo ERROR: GENERATOR base.pt not found: %GENERATOR% & exit /b 1 )
cd /d "%SCOPE%"
echo ============================================================
echo MemFlow + Wan2.1-VACE  ^(CHECKPOINT SWAP -- long^)
echo   control video : %VIDEO%
echo   ref image     : %REF%
echo   generator     : %GENERATOR%   ^(model tag: %MODELTAG%^)
echo   control mode  : %CONTROL%   scale: %SCALE%
echo   prompt        : %PROMPT%
echo   size          : %FRAMES%f/chunk  %HEIGHT%x%WIDTH%
echo   output        : %OUT%
echo ============================================================
uv run python -m %GENMODULE% --video "%VIDEO%" %GENARG% --ref_image "%REF%" --prompt "%PROMPT%" --control %CONTROL% --scale %SCALE% --ref_every %REFEVERY% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --out "%OUT%"
