"""Headless MemFlow + VACE runner (no UI / no WebRTC).

Runs the MemFlow streaming pipeline with VACE conditioning programmatically and
writes a single mp4. Image-conditioned (firstframe extension = "i2v" via VACE) or
pure text. Adapted from test_vace_extension_scale.py.

Run from the scope repo (so the package + models resolve):
  uv run python -m scope.core.pipelines.memflow.run_memflow_vace ^
    --prompt "a panda walks toward the camera in a park" ^
    --image frontend/public/assets/example.png ^
    --chunks 4 --frames 12 --height 320 --width 576 --scale 1.0 ^
    --out C:\\workspace\\world\\scope\\out\\memflow_vace.mp4

Models must already be downloaded (use the Scope UI once, or it pulls on first run).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from diffusers.utils import export_to_video
from omegaconf import OmegaConf

from scope.core.config import get_model_file_path, get_models_dir

from .pipeline import MemFlowPipeline


def build_pipeline(height: int, width: int, device: torch.device) -> MemFlowPipeline:
    script_dir = Path(__file__).parent
    cfg = OmegaConf.create(
        {
            "model_dir": str(get_models_dir()),
            "generator_path": str(get_model_file_path("MemFlow/base.pt")),
            "lora_path": str(get_model_file_path("MemFlow/lora.pt")),
            "vace_path": str(get_model_file_path("Wan2.1-VACE-1.3B/diffusion_pytorch_model.safetensors")),
            "text_encoder_path": str(get_model_file_path("WanVideo_comfy/umt5-xxl-enc-fp8_e4m3fn.safetensors")),
            "tokenizer_path": str(get_model_file_path("Wan2.1-T2V-1.3B/google/umt5-xxl")),
            "model_config": OmegaConf.load(script_dir / "model.yaml"),
            "height": height,
            "width": width,
        }
    )
    cfg.model_config.base_model_kwargs = cfg.model_config.base_model_kwargs or {}
    cfg.model_config.base_model_kwargs["vace_in_dim"] = 96  # masked encoding (32+64)
    return MemFlowPipeline(cfg, device=device, dtype=torch.bfloat16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="a panda walks toward the camera in a park on a spring day")
    ap.add_argument("--image", default="frontend/public/assets/example.png",
                    help="first-frame reference (VACE firstframe extension); '' for pure text")
    ap.add_argument("--scale", type=float, default=1.0, help="vace_context_scale (0-2)")
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--frames", type=int, default=12, help="frames per chunk (12 = 3 latent x 4)")
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--out", default=str(Path(__file__).parents[5] / "out" / "memflow_vace.mp4"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    project_root = Path(__file__).parents[5]  # scope repo root
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    use_image = bool(args.image)
    first_frame = None
    if use_image:
        p = Path(args.image)
        first_frame = str(p if p.is_absolute() else (project_root / p).resolve())
        if not Path(first_frame).exists():
            raise FileNotFoundError(f"image not found: {first_frame}")

    print(f"device={device}  image={'(none/text)' if not use_image else first_frame}")
    print(f"chunks={args.chunks} x {args.frames}f  res={args.height}x{args.width}  scale={args.scale}")
    print("initializing pipeline...")
    pipe = build_pipeline(args.height, args.width, device)
    print("pipeline ready\n")

    outputs, lat, fpss = [], [], []
    for i in range(args.chunks):
        t0 = time.time()
        kwargs = {"prompts": [{"text": args.prompt, "weight": 100}], "vace_context_scale": args.scale}
        if use_image:
            kwargs["extension_mode"] = "firstframe"
            kwargs["first_frame_image"] = first_frame
        out = pipe(**kwargs)["video"]
        n = out.shape[0]
        dt = time.time() - t0
        lat.append(dt); fpss.append(n / dt)
        outputs.append(out.detach().cpu())
        print(f"  chunk {i}/{args.chunks - 1}: {n} frames, {dt:.2f}s, {n / dt:.2f} fps")

    video = torch.concat(outputs).contiguous().numpy()
    video = np.clip(video, 0.0, 1.0)
    export_to_video(video, str(out_path), fps=args.fps)
    print(f"\nsaved: {out_path}  ({video.shape[0]} frames)")
    print(f"avg latency {sum(lat) / len(lat):.2f}s | avg {sum(fpss) / len(fpss):.2f} fps")


if __name__ == "__main__":
    main()
