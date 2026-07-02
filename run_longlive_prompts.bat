@echo off
setlocal enableextensions
REM ==========================================================================
REM LongLive MID-GENERATION PROMPT SWITCHING (KV-recache) -- text-to-video.
REM
REM LongLive is a distilled causal 1.3B Wan2.1 streaming model (sibling to
REM MemFlow). Its signature feature is SEQUENTIAL PROMPT SWITCHING: you feed a
REM list of prompts, generate ~81 frames per prompt, and the KV cache is
REM recached across the switch so the scene morphs cleanly instead of cutting.
REM
REM HOW THE SCHEDULE IS EXPRESSED (this is the important part):
REM   - The headless entry is:  python -m scope.core.pipelines.longlive.test
REM   - It takes --prompts <JSONL>. Each LINE of the JSONL is ONE video; the
REM     "prompts" array on that line is the schedule that switches partway
REM     through. e.g.  {"prompts": ["scene A ...", "scene B ...", "scene C ..."]}
REM   - test.py generate_video() loops the prompts (test.py:37-59): it calls
REM     pipeline(prompts=[{"text": p, "weight": 100}], init_cache=<first only>)
REM     ~81 frames per prompt (max_output_frames=81, test.py:19).
REM   - init_cache=True ONLY on the very first call (test.py:35,44,46); every
REM     later call keeps the KV cache. When the prompt text changes, the
REM     conditioning embeddings change -> conditioning_embeds_updated=True
REM     (embedding_blending.py) -> RecacheFramesBlock re-writes the sliding
REM     recache_buffer window into the KV cache (recache_frames.py:135-211).
REM     That is the LongLive KV-recache prompt switch.
REM
REM TO CUSTOMIZE THE PROMPT SCHEDULE: edit longlive_prompts.jsonl (same folder).
REM   One JSON object per line; add/reorder strings in the "prompts" array to
REM   change how many switches happen and what each segment shows. Multiple
REM   lines = multiple independent videos (output_0.mp4, output_1.mp4, ...).
REM
REM OUTPUT: test.py hardcodes its output dir to the package folder
REM   src\scope\core\pipelines\longlive\output\output_<i>.mp4 (test.py:105,118).
REM   After the run this bat COPIES them into scope\out\ for consistency with
REM   the memflow bats. Resolution is hardcoded to 480x832 in test.py:96-97.
REM
REM VACE NOTE: This text-only entry does NOT take VACE control. Prompt-switch +
REM   VACE DO compose in the pipeline (pipeline() accepts prompts AND
REM   vace_* kwargs together), but the only VACE driver, test_vace.py, uses a
REM   hardcoded single-prompt CONFIG dict (test_vace.py:49-90, prompt built once
REM   at :450-467) and does NOT switch prompts. Driving VACE + a prompt SCHEDULE
REM   simultaneously requires a small new runner (feed per-chunk prompts into the
REM   per-chunk kwargs loop at test_vace.py:680-824); not provided here.
REM
REM PREREQUISITE MODEL (NOT present locally -- do NOT auto-download, C: is full):
REM   LongLive-1.3B\models\longlive_base.pt  and  LongLive-1.3B\models\lora.pt
REM   from HF repo  Efficient-Large-Model/LongLive-1.3B  into the models dir
REM   (~/.daydream-scope/models, or set DAYDREAM_SCOPE_MODELS_DIR).
REM
REM Usage:
REM   run_longlive_prompts.bat
REM   run_longlive_prompts.bat C:\path\to\my_schedule.jsonl
REM ==========================================================================
set "SCOPE=C:\workspace\world\scope"
set "PROMPTS=%~1"
if "%PROMPTS%"=="" set "PROMPTS=%SCOPE%\longlive_prompts.jsonl"
set "SRCOUT=%SCOPE%\src\scope\core\pipelines\longlive\output"
set "OUT=%SCOPE%\out"

if not exist "%SCOPE%" ( echo ERROR: scope repo not found: %SCOPE% & exit /b 1 )
if not exist "%PROMPTS%" ( echo ERROR: prompt schedule not found: %PROMPTS% & exit /b 1 )
cd /d "%SCOPE%"

echo ============================================================
echo LongLive  ^(MID-GENERATION PROMPT SWITCHING via KV-recache^)
echo   schedule : %PROMPTS%
echo   res      : 480x832  ^(hardcoded in test.py^)
echo   src out  : %SRCOUT%\output_*.mp4
echo   copied to: %OUT%
echo ============================================================
uv run python -m scope.core.pipelines.longlive.test --prompts "%PROMPTS%"

if not exist "%OUT%" mkdir "%OUT%"
copy /y "%SRCOUT%\output_*.mp4" "%OUT%\" >nul 2>&1
echo Done. Outputs in %OUT% ^(and %SRCOUT%^).
