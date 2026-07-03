@echo off
setlocal enableextensions
REM ==========================================================================
REM Pre-download the Video-Depth-Anything-Small checkpoint into the scope models
REM dir (~\.daydream-scope\models\Video-Depth-Anything-Small\). In-process HF
REM download (no parallel subprocesses -> Windows-safe). Reuses run_depth's
REM ensure_model() so this stays in sync with the depth preprocessor.
REM Usage:  download_depth_model.bat
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
cd /d "%SCOPE%"
echo Downloading Video-Depth-Anything-Small (if missing)...
uv run python -c "from scope.core.pipelines.video_depth_anything.run_depth import ensure_model; ensure_model()"
