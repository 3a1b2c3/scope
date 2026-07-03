"""Preprocess an RGB control video into a temporally-consistent DEPTH video.

Uses Video-Depth-Anything (streaming/consistent depth) so the output can be fed as
VACE structural control (--control raw) instead of raw RGB. This matches the paper's
depth-based structural control (depth/scribble/flow) and typically improves adherence.

Run from the scope repo:
  uv run python -m scope.core.pipelines.video_depth_anything.run_depth ^
    --video "C:\\...\\Rob-parkour_29s.mp4" --height 480 --width 832 --fps 16
Output (default): <video>_depth.mp4 next to the source.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf

from scope.core.config import get_models_dir

from ..video import load_video
from .pipeline import VideoDepthAnythingPipeline

_REPO = "daydreamlive/Video-Depth-Anything-Small"
_FILES = ["config.json", "video_depth_anything_vits.pth"]


def ensure_model() -> None:
    """Download the Video-Depth-Anything-Small checkpoint into the scope models dir if missing."""
    target = get_models_dir() / "Video-Depth-Anything-Small"
    if (target / "video_depth_anything_vits.pth").exists():
        return
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")       # Windows xet fix
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    target.mkdir(parents=True, exist_ok=True)
    print(f"depth model missing -- downloading {_REPO} -> {target} ...")
    for f in _FILES:
        hf_hub_download(_REPO, filename=f, local_dir=str(target))
    print("depth model ready")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="RGB control video to convert to depth")
    ap.add_argument("--out", default="", help="output depth mp4 (default: <video>_depth.mp4)")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--input_size", type=int, default=518,
                    help="model input size (divisible by patch size 14; 518 optimal)")
    args = ap.parse_args()

    vp = Path(args.video)
    if not vp.exists():
        raise FileNotFoundError(f"video not found: {vp}")
    out = args.out or str(vp.with_name(vp.stem + "_depth.mp4"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    ensure_model()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = OmegaConf.create({"metric": False, "input_size": args.input_size,
                               "fp32": False, "height": args.height, "width": args.width})
    print(f"loading Video-Depth-Anything ({args.height}x{args.width})...")
    pipeline = VideoDepthAnythingPipeline(config, device=device)

    video_tensor = load_video(str(vp), resize_hw=(args.height, args.width), normalize=False)  # [C,T,H,W]
    num_frames = video_tensor.shape[1]
    # CTHW -> list of [1,H,W,C]; pass ALL frames in one call so the model's streaming
    # cache gives temporally-consistent depth (no per-frame flicker).
    video_list = [video_tensor[:, i].permute(1, 2, 0).unsqueeze(0) for i in range(num_frames)]
    print(f"frames={num_frames} -> estimating consistent depth...")

    t0 = time.time()
    depth = pipeline(video=video_list)["video"]  # [T,H,W,3] in [0,1]
    dt = time.time() - t0
    print(f"depth done in {dt:.2f}s ({num_frames / max(dt, 1e-6):.2f} fps)")

    depths_np = np.clip(depth.cpu().numpy(), 0.0, 1.0)
    export_to_video(depths_np, out, fps=args.fps)
    print(f"saved depth control video: {out}  ({depths_np.shape[0]} frames)")


if __name__ == "__main__":
    main()
