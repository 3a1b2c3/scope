"""Headless Krea Realtime Video (Wan2.1-14B Self-Forcing, streaming) render->real.

DRAFT — NOT YET RUN. Blockers before this works:
  1. Weights: Krea-14B generator + Wan2.1-VACE-14B + umt5 + LightVAE must be
     downloaded (~28 GB). Disk is currently full (~2.5 GB free) -- free space first.
  2. Verify the per-chunk kwarg contract (video vs vace_input_frames vs vace_ref_images)
     against how the Scope app drives KreaRealtimeVideoPipeline; the state-block flow is
     authoritative. Paths below are CLI args -- fill real ones after download.

Model is block-causal (num_frame_per_block=3) with an INTERNAL KV cache, so streaming =
repeated __call__; the pipeline advances current_start_frame itself. H/W must be /16.

  uv run python -m scope.core.pipelines.krea_realtime_video.run_krea_stream ^
    --video "C:\\...\\gray\\dance\\Recording ....mp4" --ref "C:\\...\\dance\\manga.png" ^
    --prompt "photorealistic, cinematic" --height 320 --width 576 --save out\krea_dance.mp4
"""

import argparse
import os
import time
from pathlib import Path

# Windows: single-threaded inductor compile + persistent cache (see memflow runners).
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
# 14B fp8 quant spikes VRAM (holds bf16 + fp8 transiently); expandable_segments cuts
# fragmentation so the ~32GB card doesn't OOM by a couple hundred MB during quantize.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # torch 2.9 renamed from PYTORCH_CUDA_ALLOC_CONF

import numpy as np
import torch
from diffusers.utils import export_to_video
from omegaconf import OmegaConf
from PIL import Image

from scope.core.config import get_model_file_path, get_models_dir
from .pipeline import KreaRealtimeVideoPipeline
from ..utils import Quantization
from ..video import load_video


def build_config(height: int, width: int, generator: str, vace: str,
                 text_encoder: str, tokenizer: str, vae: str, vae_type: str) -> OmegaConf:
    script_dir = Path(__file__).parent
    return OmegaConf.create({
        "model_dir": str(get_models_dir()),
        "generator_path": generator,
        "vace_path": vace,
        "text_encoder_path": text_encoder,
        "tokenizer_path": tokenizer,
        "vae_path": vae,
        "vae_type": vae_type,
        "model_config": OmegaConf.load(script_dir / "model.yaml"),
        "height": height,
        "width": width,
    })


def load_control(video_path: str, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Control video -> (T,H,W,C) uint8 (VACE structural control, fed per block)."""
    v = load_video(video_path, num_frames=None, resize_hw=(h, w), normalize=False)
    return v.permute(1, 2, 3, 0).clamp(0, 255).to(torch.uint8).contiguous()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="", help="control video (v2v); empty = T2V")
    ap.add_argument("--ref", default="", help="look reference image (VACE vace_ref_images)")
    ap.add_argument("--prompt", default="photorealistic, cinematic, high detail")
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--frames", type=int, default=3, help="latent frames per block (model default 3)")
    ap.add_argument("--max_chunks", type=int, default=0, help="0 = whole control video")
    ap.add_argument("--reref", type=int, default=4, help="re-inject --ref every N chunks (0 = chunk 0 only)")
    ap.add_argument("--quant", default="fp8", choices=["fp8", "none"], help="14B needs fp8 to fit 32GB")
    ap.add_argument("--offload", action="store_true",
                    help="bf16 + per-block CPU offload (stream DiT from RAM). Fits 14B on 32GB "
                         "without fp8 (dodges the torchao Windows bug). Slow but streaming. Forces --quant none.")
    # Model paths -- actual downloaded locations (download_krea.bat layout).
    ap.add_argument("--generator", default=str(get_model_file_path("krea-realtime-video/krea-realtime-video-14b.safetensors")))
    ap.add_argument("--vace", default=str(get_model_file_path("WanVideo_comfy/Wan2_1-VACE_module_14B_bf16.safetensors")))
    ap.add_argument("--text_encoder", default=str(get_model_file_path("WanVideo_comfy/umt5-xxl-enc-fp8_e4m3fn.safetensors")))
    ap.add_argument("--tokenizer", default=str(get_model_file_path("Wan2.1-T2V-1.3B/google/umt5-xxl")))
    ap.add_argument("--vae", default=str(get_model_file_path("Autoencoders/lightvaew2_1.pth")))
    ap.add_argument("--vae_type", default="lightvae", choices=["wan", "lightvae", "tae", "lighttae"],
                    help="VAE architecture; must match --vae checkpoint (default lightvae = lightvaew2_1.pth)")
    ap.add_argument("--out", default=str(Path(__file__).parents[5] / "out" / "krea_stream.mp4"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cfg = build_config(args.height, args.width, args.generator, args.vace,
                       args.text_encoder, args.tokenizer, args.vae, args.vae_type)
    if args.offload:
        os.environ["SCOPE_KREA_CPU_OFFLOAD"] = "1"  # read in pipeline __init__
        args.quant = "none"
    quant = Quantization.FP8_E4M3FN if args.quant == "fp8" else None

    print(f"Krea Realtime (Wan2.1-14B SF) | {args.height}x{args.width} | quant={args.quant}")
    pipe = KreaRealtimeVideoPipeline(cfg, quantization=quant, device=device)

    ctrl = load_control(args.video, args.height, args.width, device) if args.video else None
    ref_img = Image.open(args.ref).convert("RGB").resize((args.width, args.height)) if args.ref else None

    total = ctrl.shape[0] if ctrl is not None else args.max_chunks * args.frames
    n_chunks = (total + args.frames - 1) // args.frames
    if args.max_chunks:
        n_chunks = min(n_chunks, args.max_chunks)

    all_frames = []
    for i in range(n_chunks):
        kw = {"prompts": [{"text": args.prompt, "weight": 1.0}]}
        if ctrl is not None:
            start = i * args.frames
            idxs = [min(start + j, ctrl.shape[0] - 1) for j in range(args.frames)]
            kw["vace_input_frames"] = [ctrl[k:k + 1].to(device) for k in idxs]
        if ref_img is not None and (i == 0 or (args.reref and i % args.reref == 0)):
            kw["vace_ref_images"] = [ref_img]
        t0 = time.time()
        out = pipe(**kw)                       # internal KV cache advances current_start_frame
        v = out["video"]
        v = v.detach().cpu().float().numpy() if isinstance(v, torch.Tensor) else np.asarray(v)
        all_frames.append(v)
        print(f"  chunk {i}/{n_chunks - 1}: {time.time() - t0:.2f}s")

    frames = np.concatenate(all_frames, axis=0)
    export_to_video(list(frames), args.out, fps=args.fps)
    print(f"saved: {args.out}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
