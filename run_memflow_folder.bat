@echo off
setlocal enableextensions enabledelayedexpansion
REM ==========================================================================
REM MemFlow + VACE render->real from ANY folder holding a control video + a
REM reference image (auto-detected). Local assets, no download.
REM   - a *mask*.mp4 (if present)    -> VACE spatial mask (inpaint/outpaint/swap)
REM   - first non-mask *.mp4         -> VACE structural control (--control raw)
REM   - first *.png/*.jpg/*.jpeg     -> VACE reference image (the LOOK)
REM
REM Usage:
REM   run_memflow_folder.bat                                  (default: gray\2)
REM   run_memflow_folder.bat "C:\path\to\folder"
REM   run_memflow_folder.bat "C:\path\to\folder" a blocky robot walking, photorealistic
REM Knobs (env):  set FPS=16   set SFSCALE=0.5   set FRAMES=16   set SCALE=1.5   set INVERTMASK=1
REM   SCALE = VACE conditioning strength (0-2, default 0.7; higher = follows control tighter)
REM   INVERTMASK=1 flips mask polarity (for masks using black=edit / white=keep)
REM Output: out\memflow_<foldername>_sf<scale>.mp4
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
REM Persistent torch.compile (Inductor) + Triton caches so the ~24s flex-attention
REM max-autotune compile happens ONCE and is reused across runs (no recompile per launch).
if not defined TORCHINDUCTOR_CACHE_DIR set "TORCHINDUCTOR_CACHE_DIR=%SCOPE%\.inductor_cache"
if not defined TRITON_CACHE_DIR set "TRITON_CACHE_DIR=%SCOPE%\.triton_cache"
set "TORCHINDUCTOR_FX_GRAPH_CACHE=1"
set "TORCHINDUCTOR_AUTOGRAD_CACHE=1"
REM Windows: force single-threaded inductor compile. Parallel compile workers each
REM re-load torch and can DEADLOCK on the first-chunk max-autotune benchmark (GPU
REM pinned ~100%% but no progress). Single-threaded is slightly slower once, then cached.
if not defined TORCHINDUCTOR_COMPILE_THREADS set "TORCHINDUCTOR_COMPILE_THREADS=1"
if not defined SCALE set "SCALE=0.7"
if not defined FRAMES set "FRAMES=16"
if not defined HEIGHT set "HEIGHT=480"
if not defined WIDTH set "WIDTH=832"
if not defined SFSCALE set "SFSCALE=0.5"
if not defined FPS set "FPS=16"
if not defined MAXCHUNKS set "MAXCHUNKS=0"
if not defined REFEVERY set "REFEVERY=1"
REM CONTROLMODE=raw (feed video frames) or pose (video is a pre-made pose skeleton)
if not defined CONTROLMODE set "CONTROLMODE=raw"
REM SFLORA: path to a Self-Forcing DMD LoRA to stack (only applied when SFSCALE>0)
REM GENMODULE = runner module; swap to ..._swapbase to use --generator (alt base.pt)
if not defined GENMODULE set "GENMODULE=scope.core.pipelines.memflow.run_memflow_vace_v2v"

set "FOLDER=%~1"
if "%FOLDER%"=="" set "FOLDER=C:\workspace\world\VACE-Benchmark\assets\examples\gray\2"
set "PROMPT="
:grab
shift
if "%~1"=="" goto done
if defined PROMPT (set "PROMPT=!PROMPT! %~1") else (set "PROMPT=%~1")
goto grab
:done
set "USERPROMPT=1"
if not defined PROMPT set "USERPROMPT=" & set "PROMPT=photorealistic, cinematic lighting, realistic detailed textures and materials, natural daylight, sharp focus, high detail"

if not exist "%FOLDER%\" ( echo ERROR: folder not found: %FOLDER% & exit /b 1 )
REM per-folder prompt: use <FOLDER>\prompt.txt (first line) unless a CLI prompt was given
if not defined USERPROMPT if exist "%FOLDER%\prompt.txt" set /p PROMPT=<"%FOLDER%\prompt.txt"
REM mask first (VACE inpaint/outpaint/swap): any *mask*.mp4
set "MASK="
for %%F in ("%FOLDER%\*mask*.mp4") do if not defined MASK set "MASK=%%F"
set "MASKNAME="
if defined MASK for %%I in ("!MASK!") do set "MASKNAME=%%~nxI"
REM control video = first *.mp4 that is NOT the mask (CONTROL_VIDEO overrides)
set "VIDEO="
if defined CONTROL_VIDEO set "VIDEO=%CONTROL_VIDEO%"
for %%F in ("%FOLDER%\*.mp4") do if not defined VIDEO if /i not "%%~nxF"=="!MASKNAME!" set "VIDEO=%%F"
set "REF="
for %%F in ("%FOLDER%\*.png" "%FOLDER%\*.jpg" "%FOLDER%\*.jpeg") do if not defined REF set "REF=%%F"
REM REFIMG=<path> forces a specific ref (when a folder has several images)
if defined REFIMG set "REF=%REFIMG%"
REM NOREF=1 -> prompt-only: ignore the ref image (scene comes from prompt + control only)
if defined NOREF set "REF="
if not defined VIDEO ( echo ERROR: no *.mp4 control video in %FOLDER% & exit /b 1 )
set "MASKARG="
if defined MASK if not defined NOMASK set "MASKARG=--mask "!MASK!""
REM INVERTMASK=1 flips polarity when the mask uses black=edit / white=keep
set "INVARG="
if defined INVERTMASK set "INVARG=--invert_mask"
REM GENERATOR = alternate base.pt (checkpoint swap); only valid with the _swapbase GENMODULE
set "GENARG="
if defined GENERATOR set "GENARG=--generator "%GENERATOR%""
REM NOLORA=1 -> skip the MemFlow diffusion LoRA (pure alternate-base A/B); _swapbase only
set "NOLORAARG="
if defined NOLORA set "NOLORAARG=--no_lora"
REM SFLORA = alternate Self-Forcing LoRA path (only used when SFSCALE>0)
set "SFLORAARG="
if defined SFLORA set "SFLORAARG=--sf_lora "%SFLORA%""

for %%I in ("%FOLDER%") do set "NAME=%%~nxI"
REM OUTNAME=<label> overrides the output basename (e.g. cap_manga instead of cap)
if defined OUTNAME set "NAME=%OUTNAME%"
set "TAG=%SFSCALE:.=p%"
set "STAG=%SCALE:.=p%"
REM model tag = GENERATOR checkpoint basename (no ext) so swaps don't overwrite; "base" when unset
set "MODELTAG=base"
if defined GENERATOR for %%G in ("%GENERATOR%") do set "MODELTAG=%%~nG"
set "BASE=%SCOPE%\out\memflow_%NAME%_%MODELTAG%_s%STAG%_sf%TAG%"
set "OUT=%BASE%.mp4"
REM never overwrite: auto-increment _2, _3, ... if the file already exists
set /a UNIQ=2
:uniqloop
if exist "!OUT!" ( set "OUT=%BASE%_!UNIQ!.mp4" & set /a UNIQ+=1 & goto uniqloop )

cd /d "%SCOPE%"
echo ============================================================
echo MemFlow + VACE  folder=%NAME%  render-^>real
echo   control  : !VIDEO!
echo   mask     : !MASK!  !INVARG!
echo   ref image: !REF!
echo   prompt   : !PROMPT!
echo   size     : %FRAMES%f/chunk  %HEIGHT%x%WIDTH%   fps: %FPS%   sf_scale: %SFSCALE%
echo   output   : !OUT!
echo ============================================================
"%SCOPE%\.venv\Scripts\python.exe" -m %GENMODULE% --video "!VIDEO!" !MASKARG! !INVARG! !GENARG! !NOLORAARG! --ref_image "!REF!" --prompt "!PROMPT!" --control %CONTROLMODE% !SFLORAARG! --scale %SCALE% --frames %FRAMES% --height %HEIGHT% --width %WIDTH% --fps %FPS% --max_chunks %MAXCHUNKS% --ref_every %REFEVERY% --sf_scale %SFSCALE% --out "!OUT!"
