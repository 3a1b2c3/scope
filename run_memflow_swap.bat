@echo off
setlocal enableextensions
REM ==========================================================================
REM CHECKPOINT-SWAP folder runner: A/B the FastVideo SFWan2.1-T2V-1.3B base
REM against the default MemFlow base, using the SAME folder auto-detect as
REM run_memflow_folder.bat (control + ref + prompt.txt).
REM   GENERATOR = alternate base.pt  (default: SFWan2.1_base.pt)
REM   NOLORA=1  = skip MemFlow LoRA (pure alt-base; set NOLORA= to keep LoRA)
REM Output is model-tagged: out\memflow_<folder>_<modeltag>_s..._sf....mp4
REM Usage:  run_memflow_swap.bat "C:\path\to\folder"  [prompt override]
REM ==========================================================================
if not defined GENERATOR set "GENERATOR=C:\workspace\world\SFWan2.1_base.pt"
if not defined NOLORA set "NOLORA=1"
set "GENMODULE=scope.core.pipelines.memflow.run_memflow_vace_v2v_swapbase"
call "C:\workspace\world\scope\run_memflow_folder.bat" %*
