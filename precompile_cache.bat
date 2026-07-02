@echo off
setlocal enableextensions
REM ==========================================================================
REM PRECOMPILE + warm the torch.compile / Triton cache ONCE, single-threaded
REM (no deadlock). Runs a single 480x832 / 16f chunk so the ~flex-attention
REM max-autotune compile is cached to scope\.inductor_cache + .triton_cache.
REM After this, every run at this resolution skips the compile (chunk 0 fast),
REM INCLUDING the swapped SFWan2.1 base (kernels are shape-keyed, not weight-keyed).
REM Re-run ONLY if you change HEIGHT/WIDTH/FRAMES. GPU must be free.
REM ==========================================================================
set "TORCHINDUCTOR_COMPILE_THREADS=1"
set "MAXCHUNKS=1"
call "C:\workspace\world\scope\run_memflow_folder.bat" "C:\workspace\world\VACE-Benchmark\assets\examples\gray\cap"
