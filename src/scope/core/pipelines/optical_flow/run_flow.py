"""Preprocess an RGB video into an OPTICAL FLOW visualization video (RAFT).

Feeds the output as VACE structural control (--control raw). Flow encodes MOTION
only (no appearance/texture), so it leaks even less of the source look (e.g. the
Roblox/blocky style) than depth -- useful when the game look bleeds through.

Run from the scope repo:
  uv run python -m scope.core.pipelines.optical_flow.run_flow ^
    --video "C:\\...\\Rob-parkour_29s.mp4" --height 480 --width 832 --fps 16
Output (default): <video>_flow.mp4 next to the source.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from diffusers.utils import export_to_video
from omegaconf import OmegaConf

from ..video import load_video
from .pipeline import OpticalFlowPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="RGB video to convert to optical flow")
    ap.add_argument("--out", default="", help="output flow mp4 (default: <video>_flow.mp4)")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=832)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--model_size", choices=["small", "large"], default="small",
                    help="RAFT model size (large = more accurate, slower)")
    args = ap.parse_args()

    vp = Path(args.video)
    if not vp.exists():
        raise FileNotFoundError(f"video not found: {vp}")
    out = args.out or str(vp.with_name(vp.stem + "_flow.mp4"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = OmegaConf.create({"model_size": args.model_size})
    print(f"loading RAFT optical-flow model ({args.model_size})...")
    pipeline = OpticalFlowPipeline(config, device=device)

    video_tensor = load_video(str(vp), resize_hw=(args.height, args.width), normalize=False)  # [C,T,H,W]
    num_frames = video_tensor.shape[1]
    video_list = [video_tensor[:, i].permute(1, 2, 0).unsqueeze(0) for i in range(num_frames)]
    print(f"frames={num_frames} -> computing optical flow...")

    t0 = time.time()
    flow = pipeline(video=video_list)["video"]  # [T,H,W,3] in [0,1] RGB flow viz
    dt = time.time() - t0
    print(f"flow done in {dt:.2f}s ({num_frames / max(dt, 1e-6):.2f} fps)")

    arr = np.clip(flow.cpu().numpy(), 0.0, 1.0)
    export_to_video(arr, out, fps=args.fps)
    print(f"saved flow control video: {out}  ({arr.shape[0]} frames)")


if __name__ == "__main__":
    main()
