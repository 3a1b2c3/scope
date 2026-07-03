@echo off
setlocal enableextensions enabledelayedexpansion
REM ==========================================================================
REM Download Krea Realtime 14B (via Scope) -- ONLY the specific files Scope needs,
REM not whole repos. Matches the krea_realtime_video schema artifact list.
REM
REM New downloads (~36-44GB): krea 14B weights + VACE-14B bf16 module + 14B config.
REM Already present (skipped): umt5 encoder, LightVAE/TAE, Wan2.1-1.3B config.
REM Target: the daydream-scope models dir so Scope finds them in its expected layout.
REM
REM VRAM: 32GB card < 40GB rec -> run with quantization=fp8 + dit offload in Scope.
REM Preferred alternative: just select "Krea Realtime Video" in the Scope app, which
REM auto-downloads the exact same files to the guaranteed-correct layout.
REM ==========================================================================
if not defined MODELS set "MODELS=%USERPROFILE%\.daydream-scope\models"
set "HF=C:\workspace\world\scope\.venv\Scripts\huggingface-cli.exe"

echo === 1/4 Krea 14B weights (~28GB) ===
"%HF%" download krea/krea-realtime-video krea-realtime-video-14b.safetensors --local-dir "%MODELS%\krea-realtime-video"

echo === 2/4 VACE-14B bf16 module ===
"%HF%" download Kijai/WanVideo_comfy Wan2_1-VACE_module_14B_bf16.safetensors --local-dir "%MODELS%\WanVideo_comfy"

echo === 3/4 Wan2.1-T2V-14B config.json (arch only) ===
"%HF%" download Wan-AI/Wan2.1-T2V-14B config.json --local-dir "%MODELS%\Wan2.1-T2V-14B"

echo === 4/4 umt5 encoder (safety; skipped if already present) ===
"%HF%" download Kijai/WanVideo_comfy umt5-xxl-enc-fp8_e4m3fn.safetensors --local-dir "%MODELS%\WanVideo_comfy"

echo.
echo done. Models in: %MODELS%
echo Next: launch Scope, select "Krea Realtime Video", set quantization=fp8.
