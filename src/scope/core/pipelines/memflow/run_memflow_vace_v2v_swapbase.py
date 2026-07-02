"""Headless MemFlow + VACE, VIDEO-DRIVEN (pose/structure follows a control video).

Feeds the control video's frames as VACE `vace_input_frames` (per chunk), so the
output follows the video's motion/structure -- unlike run_memflow_vace.py which only
seeds a first-frame image. Adapted from longlive/test_vace.py (depth path) for memflow.

--control raw   : feed the control video frames directly (full-frame structural control) [works now]
--control pose  : expects a PRE-MADE pose-skeleton video as --video (Scope has no DWPose;
                  generate skeletons in ComfyUI/controlnet_aux first, pass that video here)

Run from the scope repo:
  uv run python -m scope.core.pipelines.memflow.run_memflow_vace_v2v ^
    --video "C:\\workspace\\world\\LTX_LORA\\New folder\\coarse-control-video-1.mp4" ^
    --prompt "a panda walking, photorealistic" --scale 1.0 --frames 12 ^
    --height 320 --width 576 --out C:\\workspace\\world\\scope\\out\\memflow_v2v.mp4
"""

import argparse
import os
import time
from pathlib import Path

# Windows: force single-threaded inductor compile BEFORE torch is imported. Parallel
# compile workers each reload torch and can DEADLOCK on the first-chunk max-autotune
# benchmark (GPU pinned ~100%, no progress, dozens of orphaned python procs pinning
# VRAM). setdefault so an explicit TORCHINDUCTOR_COMPILE_THREADS override still wins.
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

# Persistent torch.compile caches (see run_memflow_vace_v2v.py). Kernels are keyed on
# shape + code, NOT weights -- so the swapped SFWan2.1 base reuses the SAME warm cache as
# the default MemFlow base (same Wan2.1-1.3B architecture, same 480x832/16f shapes).
_repo = Path(__file__).resolve().parents[5]
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_repo / ".inductor_cache"))
os.environ.setdefault("TRITON_CACHE_DIR", str(_repo / ".triton_cache"))
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import numpy as np
import torch
from diffusers.utils import export_to_video
from omegaconf import OmegaConf

from scope.core.config import get_model_file_path, get_models_dir

from ..video import load_video
from .pipeline import MemFlowPipeline


def build_pipeline(height: int, width: int, device: torch.device,
                   sf_lora: str = "", sf_scale: float = 0.0,
                   generator_path: str = "", no_lora: bool = False) -> MemFlowPipeline:
    # CHECKPOINT SWAP: --generator overrides the default MemFlow base.pt with a
    # different causal-1.3B checkpoint (must be in memflow native-key format; use
    # FastVideo's wan_to_diffusers.py to convert e.g. SFWan2.1-T2V-1.3B first).
    # Everything else (VACE, lora.pt, text encoder, runner, blocks) is unchanged.
    gen_path = generator_path or str(get_model_file_path("MemFlow/base.pt"))
    print(f"generator (base.pt): {gen_path}")
    script_dir = Path(__file__).parent
    cfg = OmegaConf.create(
        {
            "model_dir": str(get_models_dir()),
            "generator_path": gen_path,
            "lora_path": str(get_model_file_path("MemFlow/lora.pt")),
            "vace_path": str(get_model_file_path("Wan2.1-VACE-1.3B/diffusion_pytorch_model.safetensors")),
            "text_encoder_path": str(get_model_file_path("WanVideo_comfy/umt5-xxl-enc-fp8_e4m3fn.safetensors")),
            "tokenizer_path": str(get_model_file_path("Wan2.1-T2V-1.3B/google/umt5-xxl")),
            "model_config": OmegaConf.load(script_dir / "model.yaml"),
            "height": height,
            "width": width,
        }
    )
    if no_lora:
        # skip MemFlow's performance LoRA (it was trained for MemFlow's base, not the
        # alternate). Gives a PURE alternate-base run for a clean A/B.
        cfg.lora_path = None
        print("no_lora: skipping MemFlow performance LoRA (pure alternate base)")
    cfg.model_config.base_model_kwargs = cfg.model_config.base_model_kwargs or {}
    cfg.model_config.base_model_kwargs["vace_in_dim"] = 96
    # Optional: stack a Self-Forcing DMD LoRA on top of MemFlow's built-in distillation
    # (additive; both target the Wan2.1-1.3B base under VACE). Off unless sf_scale > 0.
    if sf_lora and sf_scale > 0:
        cfg["loras"] = [{"path": sf_lora, "scale": sf_scale}]
        print(f"+ Self-Forcing LoRA on VACE-1.3B: {sf_lora} @ scale {sf_scale}")
    return MemFlowPipeline(cfg, device=device, dtype=torch.bfloat16)


def load_control_tensor(video_path: str, h: int, w: int, device: torch.device) -> torch.Tensor:
    """Control video -> [1, 3, F, H, W] in [-1, 1] (VACE conditioning input)."""
    # load_video returns [C, T, H, W] in [0,255] when normalize=False
    v = load_video(video_path, num_frames=None, resize_hw=(h, w), normalize=False)
    v = v.float() / 255.0                      # [C,T,H,W] 0..1
    v = v * 2.0 - 1.0                          # -> [-1,1]
    v = v.unsqueeze(0)                         # [1,C,T,H,W]
    return v.to(device)


def load_mask_tensor(video_path: str, h: int, w: int, total: int,
                     device: torch.device, invert: bool = False) -> torch.Tensor:
    """Mask video -> [1, 1, F, H, W] in [0, 1] (VACE spatial control mask).

    White (1) = generate/inpaint, black (0) = preserve. Collapsed to a single
    channel and aligned to `total` control frames (truncate or pad-by-last).
    `invert` flips polarity (1-m) for sources that use black=edit/white=keep.
    """
    m = load_video(video_path, num_frames=None, resize_hw=(h, w), normalize=False)
    m = m.float() / 255.0                      # [C,T,H,W] 0..1
    m = m.mean(dim=0, keepdim=True)            # [1,T,H,W] single channel
    if invert:
        m = 1.0 - m
    if m.shape[1] > total:
        m = m[:, :total]
    elif m.shape[1] < total:
        pad = m[:, -1:].repeat(1, total - m.shape[1], 1, 1)
        m = torch.cat([m, pad], dim=1)
    m = m.unsqueeze(0)                         # [1,1,T,H,W]
    return m.to(device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=r"C:\workspace\world\LTX_LORA\New folder\coarse-control-video-1.mp4",
                    help="control video (raw frames, or a pre-made pose-skeleton video for --control pose)")
    ap.add_argument("--prompt", default="photorealistic")
    ap.add_argument("--ref_image", default=r"C:\workspace\world\LTX_LORA\New folder\control1-81.png",
                    help="reference image for the photoreal LOOK (VACE vace_ref_images); '' to disable")
    ap.add_argument("--ref_every", type=int, default=0,
                    help="re-inject --ref_image every N chunks (0 = chunk 0 only). Keeps the "
                         "conditioning image driving the look as MemFlow memory fades over long clips.")
    ap.add_argument("--control", choices=["raw", "pose"], default="raw",
                    help="raw = feed video frames as structural control; pose = video is already a pose-skeleton")
    ap.add_argument("--mask", default="",
                    help="spatial mask video for inpaint/outpaint/swap (VACE vace_input_masks): "
                         "white=generate, black=preserve. '' = full-frame (all-white).")
    ap.add_argument("--invert_mask", action="store_true",
                    help="flip mask polarity (1-mask) when the source uses black=edit/white=keep.")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--sf_lora", default=r"C:\workspace\world\Wan_SelfForcing\Wan2.1_T2V_1.3B_SelfForcing_DMD-FP16-LoRA-Rank32.safetensors",
                    help="Self-Forcing DMD LoRA to stack on MemFlow+VACE (additive). Applied only if --sf_scale > 0.")
    ap.add_argument("--sf_scale", type=float, default=0.0,
                    help="scale for the Self-Forcing LoRA (0 = off, MemFlow's own distillation only). Try 0.5-1.0.")
    ap.add_argument("--generator", default="",
                    help="path to an ALTERNATE causal-1.3B base.pt (checkpoint swap). Empty = default MemFlow base.pt. "
                         "Must be in memflow native-key format (convert FastVideo/CausVid checkpoints first).")
    ap.add_argument("--no_lora", action="store_true",
                    help="skip MemFlow's performance LoRA (use with --generator for a pure alternate-base run).")
    ap.add_argument("--kv_bias", type=float, default=1.0,
                    help="kv_cache_attention_bias: weight on the past KV cache (memory) vs current conditioning. "
                         "Default 1.0. Lower = more responsive to per-chunk conditioning (less drift lock-in); higher = more temporal consistency.")
    ap.add_argument("--frames", type=int, default=12, help="frames per chunk")
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--max_chunks", type=int, default=0, help="0 = use whole video")
    ap.add_argument("--out", default=str(Path(__file__).parents[5] / "out" / "memflow_v2v.mp4"))
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vp = Path(args.video)
    if not vp.exists():
        raise FileNotFoundError(f"control video not found: {vp}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    print(f"control={args.control}  video={vp}")
    print(f"chunks of {args.frames}f  res={args.height}x{args.width}  scale={args.scale}")
    ctrl = load_control_tensor(str(vp), args.height, args.width, device)  # [1,3,F,H,W]
    total = ctrl.shape[2]
    mask = None
    if args.mask:
        mp = Path(args.mask)
        if not mp.exists():
            raise FileNotFoundError(f"mask video not found: {mp}")
        mask = load_mask_tensor(str(mp), args.height, args.width, total, device,
                                invert=args.invert_mask)  # [1,1,F,H,W]
        print(f"mask={mp}{' (inverted)' if args.invert_mask else ''}")
    fpc = args.frames
    n_chunks = (total + fpc - 1) // fpc
    if args.max_chunks > 0:
        n_chunks = min(n_chunks, args.max_chunks)
    print(f"control frames={total} -> {n_chunks} chunks")

    print("initializing pipeline...")
    pipe = build_pipeline(args.height, args.width, device, args.sf_lora, args.sf_scale, args.generator, args.no_lora)
    if args.kv_bias != 1.0:
        pipe.state.set("kv_cache_attention_bias", args.kv_bias)
        print(f"kv_cache_attention_bias = {args.kv_bias}")
    print("pipeline ready\n")

    outs, lat = [], []
    for i in range(n_chunks):
        s = i * fpc
        chunk = ctrl[:, :, s:s + fpc]
        if chunk.shape[2] < fpc:  # pad last chunk by repeating final frame
            pad = chunk[:, :, -1:].repeat(1, 1, fpc - chunk.shape[2], 1, 1)
            chunk = torch.cat([chunk, pad], dim=2)
        t0 = time.time()
        kw = {"prompts": [{"text": args.prompt, "weight": 100}],
              "vace_context_scale": args.scale, "vace_input_frames": chunk}
        if mask is not None:
            mchunk = mask[:, :, s:s + fpc]
            if mchunk.shape[2] < fpc:  # pad last chunk to match frames
                mpad = mchunk[:, :, -1:].repeat(1, 1, fpc - mchunk.shape[2], 1, 1)
                mchunk = torch.cat([mchunk, mpad], dim=2)
            kw["vace_input_masks"] = mchunk
        # Re-inject the VACE reference on chunk 0 and every --ref_every chunks so the
        # conditioning image keeps driving the look instead of fading from MemFlow memory.
        reinject = args.ref_every and i % args.ref_every == 0
        if args.ref_image and (i == 0 or reinject):
            kw["vace_ref_images"] = [args.ref_image]
        out = pipe(**kw)["video"]
        dt = time.time() - t0
        lat.append(dt)
        outs.append(out.detach().cpu())
        print(f"  chunk {i}/{n_chunks - 1}: {out.shape[0]} frames, {dt:.2f}s, {out.shape[0] / dt:.2f} fps")

    video = np.clip(torch.concat(outs).contiguous().numpy(), 0.0, 1.0)
    export_to_video(video, args.out, fps=args.fps)
    print(f"\nsaved: {args.out}  ({video.shape[0]} frames)")
    print(f"avg {sum(lat) / len(lat):.2f}s/chunk")


if __name__ == "__main__":
    main()
