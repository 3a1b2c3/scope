"""Run a VACE-Benchmark sample through memflow using its REAL prompt (+ ref image).

Looks up a sample in VACE-Benchmark/indices/<source>.txt by subtask, downloads its
data/ files (src_video, src_ref_images) from HF, and runs the memflow Wan-VACE v2v
pipeline with the sample's actual en_prompt. This is the apples-to-apples path vs the
benchmark (real video + real prompt), unlike the generic-prompt assets/examples runs.

Usage (from scope repo):
  run_vace_bench.bat --subtask depth --n 0
  run_vace_bench.bat --source synthetic --subtask pose --n 2 --frames 16 --height 480 --width 832
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "ali-vilab/VACE-Benchmark"
BENCH = Path(r"C:/workspace/world/VACE-Benchmark")
SCOPE = Path(__file__).parent

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")          # Windows/py3.12 xet fix
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def _dl(rel: str) -> str:
    """Download a data/ file from the benchmark to the default HF cache; return its path."""
    if not rel:
        return ""
    return hf_hub_download(REPO, filename=rel, repo_type="dataset")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="real", choices=["real", "synthetic"])
    ap.add_argument("--subtask", default="depth",
                    help="depth|pose|gray|scribble|flow|layout|inpainting|outpainting|face|object|T2V")
    ap.add_argument("--n", type=int, default=0, help="which sample of that subtask (0-based)")
    ap.add_argument("--control", choices=["raw", "pose"], default="raw")
    ap.add_argument("--frames", type=int, default=16, help="frames per chunk (16 = smoother than 8f)")
    ap.add_argument("--height", type=int, default=480)   # VACE-recommended 480p
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--sf_scale", type=float, default=0.0, help="Self-Forcing DMD LoRA scale (0=off)")
    ap.add_argument("--sf_lora", default=r"C:\workspace\world\Wan_SelfForcing\Wan2.1_T2V_1.3B_SelfForcing_DMD-FP16-LoRA-Rank32.safetensors")
    args = ap.parse_args()

    idx = BENCH / "indices" / f"{args.source}.txt"
    rows = [json.loads(l) for l in open(idx, encoding="utf-8") if l.strip()]
    matches = [r for r in rows if r.get("subtask") == args.subtask]
    if not matches:
        sys.exit(f"no '{args.subtask}' samples in {args.source}.txt")
    r = matches[args.n % len(matches)]
    print(f"sample {r['sample_id']} ({args.source}/{args.subtask})")
    print(f"prompt: {r['en_prompt']}")

    video = _dl(r.get("src_video", ""))
    ref = _dl(r["src_ref_images"][0]) if r.get("src_ref_images") else ""
    if not video:
        sys.exit(f"sample {r['sample_id']} has no src_video (ref-only task?)")

    tag = "_sfon" if args.sf_scale > 0 else "_sfoff"
    out = str(SCOPE / "out" / f"bench_{args.source}_{args.subtask}_{r['sample_id']}{tag}.mp4")
    cmd = [sys.executable, "-m", "scope.core.pipelines.memflow.run_memflow_vace_v2v",
           "--video", video, "--ref_image", ref, "--prompt", r["en_prompt"],
           "--control", args.control, "--scale", str(args.scale), "--frames", str(args.frames),
           "--height", str(args.height), "--width", str(args.width),
           "--sf_scale", str(args.sf_scale), "--sf_lora", args.sf_lora, "--out", out]
    print(f"running -> {out}\n")
    subprocess.run(cmd, cwd=str(SCOPE))


if __name__ == "__main__":
    main()
