"""LIVE-input MemFlow + VACE: ingest a video *stream* (PyAV) -> render->real -> stream out.

Unlike run_memflow_stream.py (loads the whole control video upfront), this reads frames
incrementally from --source as they arrive, so it works with:
  - a file "played live" frame-by-frame
  - a network stream URL (rtsp:// udp:// rtmp:// http(s)://...)
Buffers `--frames` frames -> VACE control chunk -> generate -> ffmpeg out (UDP + optional save).

Run from the scope repo:
  uv run python -m scope.core.pipelines.memflow.run_memflow_live ^
    --source "C:\\workspace\\world\\coarse2real\\inference\\control_videos\\New folder\\coarse-control-video-1.mp4" ^
    --ref_image "C:\\...\\control1-81.png" --prompt photorealistic ^
    --url udp://127.0.0.1:9000 --save out\\live.mkv
Watch:  view_stream.bat  (VLC udp://@127.0.0.1:9000)
"""

import argparse
import time
from pathlib import Path

import av
import numpy as np
import torch

from .run_memflow_stream import build_pipeline, open_ffmpeg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=r"C:\workspace\world\coarse2real\inference\control_videos\New folder\coarse-control-video-1.mp4",
                    help="file path OR stream URL (rtsp/udp/rtmp/http) read live via PyAV")
    ap.add_argument("--ref_image", default=r"C:\workspace\world\coarse2real\inference\control_videos\New folder\control1-81.png")
    ap.add_argument("--prompt", default="photorealistic")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--frames", type=int, default=12, help="frames buffered per VACE chunk (multiple of 4; 12 default)")
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--url", default="udp://127.0.0.1:9000")
    ap.add_argument("--save", default="")
    ap.add_argument("--noise_scale", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--kv_bias", type=float, default=1.0)
    ap.add_argument("--loop", action="store_true", help="re-open the source when it ends (file looping)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)

    print(f"live source: {args.source}\nstreaming -> {args.url}" + (f"  saving {args.save}" if args.save else ""))
    print("initializing pipeline...")
    pipe = build_pipeline(args.height, args.width, device)
    ff = open_ffmpeg(args.url, args.width, args.height, args.fps, save=args.save or None)
    print("pipeline ready -- open the stream (view_stream.bat)\n")

    fpc = args.frames
    chunk_idx = 0
    first = True

    def gen_and_stream(buf):
        nonlocal chunk_idx, first
        arr = np.stack(buf).astype(np.float32) / 255.0       # [F,H,W,3] 0..1
        t = torch.from_numpy(arr).permute(3, 0, 1, 2).unsqueeze(0)  # [1,3,F,H,W]
        t = (t * 2.0 - 1.0).to(device)                        # -> [-1,1]
        kw = {"prompts": [{"text": args.prompt, "weight": 100}],
              "vace_context_scale": args.scale, "vace_input_frames": t,
              "noise_scale": args.noise_scale, "base_seed": args.seed,
              "kv_cache_attention_bias": args.kv_bias}
        if first and args.ref_image:
            kw["vace_ref_images"] = [args.ref_image]
            first = False
        t0 = time.time()
        out = pipe(**kw)["video"]
        dt = time.time() - t0
        frames = (np.clip(out.detach().cpu().numpy(), 0, 1) * 255).astype(np.uint8)
        for fr in frames:
            ff.stdin.write(fr.tobytes())
        print(f"  chunk {chunk_idx}: in {len(buf)} -> out {frames.shape[0]} frames, {dt:.2f}s, {frames.shape[0] / dt:.2f} fps")
        chunk_idx += 1

    try:
        while True:
            container = av.open(args.source)
            vstream = container.streams.video[0]
            buf = []
            for frame in container.decode(vstream):
                rgb = frame.reformat(width=args.width, height=args.height, format="rgb24").to_ndarray()
                buf.append(rgb)
                if len(buf) == fpc:
                    gen_and_stream(buf)
                    buf = []
            if buf:  # pad + flush tail
                while len(buf) < fpc:
                    buf.append(buf[-1])
                gen_and_stream(buf)
            container.close()
            if not args.loop:
                break
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if ff.stdin:
            ff.stdin.close()
        ff.wait()


if __name__ == "__main__":
    main()
