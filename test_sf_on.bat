@echo off
setlocal enableextensions
REM TEST 2b: MemFlow + VACE + Self-Forcing DMD LoRA (sf_scale 0.5) on depth control @ 832x480.
REM Same clip/prompt as test_sf_off.bat -> A/B the Self-Forcing effect.
REM Output: C:\workspace\world\scope\out\test_sf_on.mp4
cd /d "C:\workspace\world\scope"
uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v --video "C:\workspace\world\VACE-Benchmark\assets\examples\depth\src_video.mp4" --ref_image "" --prompt "photorealistic, cinematic lighting, realistic detailed textures and materials, natural daylight, sharp focus, high detail" --control raw --scale 1.0 --frames 16 --height 480 --width 832 --sf_scale 0.5 --out "C:\workspace\world\scope\out\test_sf_on.mp4"
