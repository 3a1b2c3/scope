"""Headless LTX-2.3 (22B FP8) streaming via the scope-ltx-2 plugin, with 3DREAL LoRA.

Streams render->real to ffmpeg (UDP + optional save), no Scope UI. LTX VAE is 8x
temporal so frame counts snap to 8n+1 (min chunk = 9). 3DREAL-light merged at load.
--video feeds a control clip; without it, T2V (prompt-driven).

Run from the scope repo:
  uv run python -m scope.core.pipelines.memflow.run_ltx2_stream ^
    --prompt "photorealistic city street" --frames 9 --height 320 --width 576 ^
    --url udp://127.0.0.1:9000 --save out\ltx2.mkv
Watch: view_stream.bat
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import imageio_ffmpeg
from PIL import Image

from ..video import load_video
from scope_ltx_2.pipeline import LTX2Pipeline
import scope_ltx_2.weight_streaming as _ws

LORA = r"C:\workspace\world\LTX_LORA\3DREAL-light.safetensors"


def _pin_block_no_pin(self, block_idx):
    """Windows fix: stream blocks on PAGEABLE host memory, not page-locked.

    scope-ltx-2 pins ~22 GB of transformer weights as non-pageable (page-locked)
    host memory at setup. On Windows that starves later plain .cpu() allocations
    (an 8 MB alloc fails even with ~98 GB RAM free), crashing _free_blocks_for_decode.
    Pageable transfers are marginally slower but don't starve. This replaces
    BlockStreamingState.pin_block to skip the pin_memory step entirely.
    """
    block = self.blocks[block_idx]
    pinned = {}
    for name, param in block.named_parameters():
        if param.device.type != "cpu":
            param.data = param.data.cpu()
        if not param.data.is_contiguous():
            param.data = param.data.contiguous()
        pinned[name] = param.data
    self._pinned_params[block_idx] = pinned


_ws.BlockStreamingState.pin_block = _pin_block_no_pin


def open_ffmpeg(url, w, h, fps, save=None):
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    enc = ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-pix_fmt", "yuv420p",
           "-g", "9", "-keyint_min", "9", "-bf", "0", "-sc_threshold", "0"]
    cmd = [exe, "-y", "-loglevel", "warning",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    if url:
        if url.startswith(("udp://", "rtp://")):
            cmd += enc + ["-f", "mpegts", f"{url}?pkt_size=1316"]
        elif url.startswith("rtmp://"):
            cmd += enc + ["-f", "flv", url]
        else:
            cmd += enc + [url]
    if save:
        cmd += enc + ["-f", "matroska", save]
    if not url and not save:
        raise SystemExit("open_ffmpeg: need a --url or --save target")
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


def to_frames(out) -> np.ndarray:
    """LTX2 output 'video' -> uint8 [F,H,W,3]."""
    t = out["video"] if isinstance(out, dict) else out
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().float().numpy()
    t = np.asarray(t)
    if t.ndim == 5:        # [B,F,H,W,C] or [B,C,F,H,W]
        t = t[0]
    if t.shape[0] in (1, 3) and t.ndim == 4:   # [C,F,H,W] -> [F,H,W,C]
        t = np.transpose(t, (1, 2, 3, 0))
    if t.max() <= 1.01:
        t = t * 255.0
    return np.clip(t, 0, 255).astype(np.uint8)


def _save_png(src, path):
    """Save a conditioning image: a file PATH (copy) or a (H,W,C)/(1,H,W,C) uint8/float array/tensor."""
    if isinstance(src, str):
        Image.open(src).convert("RGB").save(path)
        return
    a = src
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().float().numpy()
    a = np.asarray(a)
    if a.ndim == 4:          # (1,H,W,C) -> (H,W,C)
        a = a[0]
    if a.max() <= 1.01:
        a = a * 255.0
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path)


def _save_chunk_mp4(frames, path, w, h, fps):
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    p = subprocess.Popen(
        [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
        stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    p.wait()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="photorealistic, cinematic, realistic detail")
    ap.add_argument("--video", default="", help="control video (v2v); empty = text-to-video")
    ap.add_argument("--ref", default="", help="first-frame / look reference image (anchors chunk 0)")
    ap.add_argument("--scale", type=float, default=1.0, help="LoRA scale (3DREAL-light)")
    ap.add_argument("--lora", default=LORA, help="LoRA .safetensors path (default: 3DREAL-light)")
    ap.add_argument("--control_strength", type=float, default=1.0)
    ap.add_argument("--frames", type=int, default=9, help="frames per chunk (snaps to 8n+1; min 9)")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--width", type=int, default=576)
    ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--url", default="udp://127.0.0.1:9000")
    ap.add_argument("--save", default="")
    ap.add_argument("--chunks", type=int, default=0, help="number of chunks to stream; 0 = stream forever")
    ap.add_argument("--reanchor", type=int, default=0,
                    help="re-inject --ref as the look anchor every N chunks (0 = only chunk 0). "
                         "Counters look drift in long streams; small seam at each re-anchor.")
    ap.add_argument("--ref_blend", type=float, default=0.0,
                    help="continuously blend --ref into EACH chunk's anchor frame (0..1). "
                         "0.3-0.5 corrects look drift smoothly with no re-anchor seam. "
                         "Preferred over --reanchor for steady look-hold.")
    ap.add_argument("--once", action="store_true",
                    help="stop at the end of the control video (one pass) instead of "
                         "looping it forever. Default off (loops).")
    ap.add_argument("--dump_dir", default="",
                    help="save per-chunk debug artifacts here: cond_NNN.png (the actual "
                         "conditioning/first-frame image fed), ctrl_NNN.png (control-guide "
                         "frame), chunk_NNN.mp4 (that chunk's output).")
    ap.add_argument("--resident", action="store_true",
                    help="keep the 22B transformer fully GPU-resident (no per-chunk block "
                         "GPU<->CPU bounce). Needs ~26GB free VRAM; Gemma/VAE still offload. "
                         "5090-only speed lever -- cuts the per-chunk floor.")
    args = ap.parse_args()

    device = torch.device("cuda")
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)

    if args.resident:
        # Force the transformer to stay on GPU: blocks_to_stream=0 (no streaming)
        # + neutralize the offload/reload-for-VAE-decode bounce. Gemma/VAE still
        # offload (high_vram_mode stays False), so peak is ~23GB transformer +
        # VAE decode -- fits a 32GB 5090, unlike the plugin's 40GB high_vram gate.
        _orig_cfg = _ws.calculate_optimal_streaming_config

        def _no_stream_cfg(*a, **k):
            cfg = _orig_cfg(*a, **k)
            cfg.blocks_to_stream = 0
            return cfg

        _ws.calculate_optimal_streaming_config = _no_stream_cfg
        LTX2Pipeline._free_blocks_for_decode = lambda self: None
        LTX2Pipeline._reload_resident_blocks = lambda self: None
        print("resident mode: transformer pinned to GPU (no per-chunk block bounce)")

    print(f"LTX-2.3 stream | prompt={args.prompt!r} | video={args.video or '(t2v)'} | {args.height}x{args.width} {args.frames}f x{args.steps}steps")
    print("loading pipeline (FP8 22B; ~tens of s)...")
    pipe = LTX2Pipeline(height=args.height, width=args.width, num_frames=args.frames,
                        num_steps=args.steps, randomize_seed=True,
                        loras=[{"path": args.lora, "scale": args.scale}], device=device)
    ff = open_ffmpeg(args.url, args.width, args.height, args.fps, save=args.save or None)
    print("pipeline ready -- open the stream (view_stream.bat)\n")

    # control frames (optional). The pipeline's "video" port wants a LIST of
    # (1,H,W,C) uint8 frames (cat -> (F,H,W,C) then /255). Load as (T,H,W,C) uint8.
    ctrl = None
    if args.video:
        v = load_video(args.video, num_frames=None, resize_hw=(args.height, args.width), normalize=False)
        ctrl = v.permute(1, 2, 3, 0).clamp(0, 255).to(torch.uint8).contiguous()  # CTHW -> (T,H,W,C)

    # Ref look as a tensor (H,W,C float [0,1]) for continuous blend-correction.
    # Matches prev_last's format so we can mix them per chunk.
    ref_tensor = None
    if args.ref and args.ref_blend > 0:
        ref_img = Image.open(args.ref).convert("RGB").resize((args.width, args.height))
        ref_tensor = torch.from_numpy(np.asarray(ref_img)).to(device).float() / 255.0

    # Each pipe() call is an INDEPENDENT generation (no KV cache between chunks).
    # To keep temporal continuity + hold the look, chain chunks: feed the last
    # frame of the previous chunk as the next chunk's first_frame_image.
    # Chunk 0 is anchored by --ref (if given); chunk N>0 by the prior last frame.
    prev_last = None
    n = 0
    try:
        i = 0
        while True:
            kw = {"prompts": [{"text": args.prompt, "weight": 1.0}], "num_frames": args.frames}
            if ctrl is not None:
                F = ctrl.shape[0]
                start = i * args.frames
                # Default: loop the control video forever (% F). With --once, stop
                # at the end of the control video (one pass) and clamp the final
                # partial chunk to the last frame instead of wrapping.
                if args.once and start >= F:
                    print(f"  control video exhausted ({F} frames) -- stopping.")
                    break
                idxs = [min(start + j, F - 1) if args.once else ((start + j) % F)
                        for j in range(args.frames)]
                kw["video"] = [ctrl[k:k + 1].to(device) for k in idxs]  # list of (1,H,W,C) uint8
                kw["control_strength"] = args.control_strength
            # The look anchor (single i2v slot) drifts after chunk 0 because it
            # carries the previous OUTPUT, not the ref. Re-assert the ref on chunk 0
            # and (optionally) every --reanchor chunks to pull the look back.
            reanchor = args.reanchor and i % args.reanchor == 0
            if args.ref and (i == 0 or reanchor):
                kw["first_frame_image"] = args.ref          # (re)anchor the look to the ref
            elif prev_last is not None:
                if ref_tensor is not None:
                    # continuously pull the look toward the ref (no hard seam) while
                    # keeping temporal continuity from the previous frame
                    kw["first_frame_image"] = args.ref_blend * ref_tensor + (1.0 - args.ref_blend) * prev_last
                else:
                    kw["first_frame_image"] = prev_last     # continuity: carry last frame forward
            t0 = time.time()
            out = pipe(**kw)
            dt = time.time() - t0
            frames = to_frames(out)
            # On continuation chunks frame 0 == the conditioning (prev last) frame;
            # drop it so the boundary frame isn't duplicated in the stream.
            out_frames = frames[1:] if "first_frame_image" in kw and i > 0 else frames
            if args.dump_dir:
                d = Path(args.dump_dir)
                d.mkdir(parents=True, exist_ok=True)
                cond = kw.get("first_frame_image")
                if cond is not None:
                    _save_png(cond, d / f"cond_{i:03d}.png")     # actual conditioning image fed
                if kw.get("video"):
                    _save_png(kw["video"][0], d / f"ctrl_{i:03d}.png")  # control-guide frame
                _save_chunk_mp4(out_frames, d / f"chunk_{i:03d}.mp4", args.width, args.height, args.fps)
            for fr in out_frames:
                ff.stdin.write(fr.tobytes())
            # last frame (H,W,C float [0,1]) seeds the next chunk for continuity
            prev_last = torch.from_numpy(frames[-1]).to(device).float() / 255.0
            n += 1
            print(f"  chunk {i}: {out_frames.shape[0]} frames, {dt:.2f}s, {out_frames.shape[0]/dt:.2f} fps")
            i += 1
            if args.chunks and i >= args.chunks:
                break
    except KeyboardInterrupt:
        print("stopped")
    finally:
        if ff.stdin:
            ff.stdin.close()
        ff.wait()
    print(f"done. {n} chunks")


if __name__ == "__main__":
    main()
