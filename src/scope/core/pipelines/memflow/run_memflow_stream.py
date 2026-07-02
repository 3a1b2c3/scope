"""Headless MemFlow + VACE that STREAMS the output (no Scope UI, no file).

Pipes each generated chunk's frames to ffmpeg -> a live MPEG-TS stream you open
OUTSIDE Scope (VLC / ffplay / OBS). Serverless (UDP) by default.

Open the stream with:
    ffplay -fflags nobuffer udp://127.0.0.1:9000
    (VLC) Media > Open Network Stream > udp://@127.0.0.1:9000

Run from the scope repo:
  uv run python -m scope.core.pipelines.memflow.run_memflow_stream ^
    --video "C:\\workspace\\world\\LTX_LORA\\New folder\\coarse-control-video-1.mp4" ^
    --ref_image "C:\\workspace\\world\\LTX_LORA\\New folder\\control1-81.png" ^
    --prompt "photorealistic" --loop 0 --url udp://127.0.0.1:9000
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

import imageio_ffmpeg

from scope.core.config import get_model_file_path, get_models_dir

from ..video import load_video
from .pipeline import MemFlowPipeline


def build_pipeline(height, width, device):
    sd = Path(__file__).parent
    cfg = OmegaConf.create({
        "model_dir": str(get_models_dir()),
        "generator_path": str(get_model_file_path("MemFlow/base.pt")),
        "lora_path": str(get_model_file_path("MemFlow/lora.pt")),
        "vace_path": str(get_model_file_path("Wan2.1-VACE-1.3B/diffusion_pytorch_model.safetensors")),
        "text_encoder_path": str(get_model_file_path("WanVideo_comfy/umt5-xxl-enc-fp8_e4m3fn.safetensors")),
        "tokenizer_path": str(get_model_file_path("Wan2.1-T2V-1.3B/google/umt5-xxl")),
        "model_config": OmegaConf.load(sd / "model.yaml"),
        "height": height, "width": width,
    })
    cfg.model_config.base_model_kwargs = cfg.model_config.base_model_kwargs or {}
    cfg.model_config.base_model_kwargs["vace_in_dim"] = 96
    return MemFlowPipeline(cfg, device=device, dtype=torch.bfloat16)


def _stream_out(url):
    if url.startswith(("udp://", "rtp://")):
        return ["-f", "mpegts", f"{url}?pkt_size=1316"]
    if url.startswith("rtmp://"):
        return ["-f", "flv", url]
    return [url]


def open_ffmpeg(url, w, h, fps, save=None):
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    enc = ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p",
           "-g", "12", "-keyint_min", "12", "-bf", "0", "-sc_threshold", "0"]  # keyframe every chunk so VLC locks on fast
    cmd = [exe, "-y", "-loglevel", "warning",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    cmd += enc + _stream_out(url)                       # output 1: live stream
    if save:
        cmd += enc + ["-f", "matroska", save]           # output 2: file (separate encode, no tee)
    print("ffmpeg:", " ".join(cmd))
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=r"C:\workspace\world\LTX_LORA\New folder\coarse-control-video-1.mp4")
    ap.add_argument("--ref_image", default=r"C:\workspace\world\LTX_LORA\New folder\control1-81.png")
    ap.add_argument("--prompt", default="photorealistic")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--url", default="udp://127.0.0.1:9000", help="udp://host:port | rtmp://... | path.m3u8")
    ap.add_argument("--save", default="", help="also save the live stream to this file (mkv), e.g. out\\stream.mkv")
    ap.add_argument("--noise_scale", type=float, default=0.5, help="LOWER = more consistent/less flicker (model default 0.7)")
    ap.add_argument("--seed", type=int, default=42, help="fixed seed = consistent look")
    ap.add_argument("--kv_bias", type=float, default=1.0, help="kv-cache attention bias (cross-chunk memory; higher = lean on past)")
    ap.add_argument("--loop", type=int, default=0, help="repeat control video N times; 0 = forever")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v = load_video(args.video, num_frames=None, resize_hw=(args.height, args.width), normalize=False)
    ctrl = (v.float() / 255.0 * 2.0 - 1.0).unsqueeze(0).to(device)   # [1,3,F,H,W] in [-1,1]
    total = ctrl.shape[2]
    fpc = args.frames
    n_chunks = (total + fpc - 1) // fpc
    print(f"streaming -> {args.url}   control frames={total}  {n_chunks} chunks/loop")

    print("initializing pipeline...")
    pipe = build_pipeline(args.height, args.width, device)
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    ff = open_ffmpeg(args.url, args.width, args.height, args.fps, save=args.save or None)
    print(f"pipeline ready -- open the stream now" + (f"  (saving to {args.save})" if args.save else "") + "\n")

    loop = 0
    try:
        while args.loop == 0 or loop < args.loop:
            for i in range(n_chunks):
                s = i * fpc
                chunk = ctrl[:, :, s:s + fpc]
                if chunk.shape[2] < fpc:
                    chunk = torch.cat([chunk, chunk[:, :, -1:].repeat(1, 1, fpc - chunk.shape[2], 1, 1)], dim=2)
                kw = {"prompts": [{"text": args.prompt, "weight": 100}],
                      "vace_context_scale": args.scale, "vace_input_frames": chunk,
                      "noise_scale": args.noise_scale, "base_seed": args.seed,
                      "kv_cache_attention_bias": args.kv_bias}
                if loop == 0 and i == 0 and args.ref_image:
                    kw["vace_ref_images"] = [args.ref_image]
                t0 = time.time()
                out = pipe(**kw)["video"]                       # [F,H,W,3] in [0,1]
                dt = time.time() - t0
                frames = (np.clip(out.detach().cpu().numpy(), 0, 1) * 255).astype(np.uint8)
                for fr in frames:
                    ff.stdin.write(fr.tobytes())
                n = frames.shape[0]
                print(f"  loop {loop} chunk {i}/{n_chunks - 1}: {n} frames, {dt:.2f}s, {n / dt:.2f} fps")
            loop += 1
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if ff.stdin:
            ff.stdin.close()
        ff.wait()


if __name__ == "__main__":
    main()
