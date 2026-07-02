"""Convert FastVideo SFWan2.1-T2V-1.3B (diffusers transformer) -> memflow base.pt format.

Remaps diffusers Wan keys to memflow native keys, adds the 'model.' prefix, wraps in
{'generator': {...}} like MemFlow/base.pt, and saves fp16 (fits tight disk). Validates
that every produced key + shape matches the reference MemFlow base.pt before saving.
"""
import glob
import sys

import torch
from safetensors.torch import load_file

SF = glob.glob(
    r"C:\Users\kschmid\.cache\huggingface\hub\models--wlsaidhi--SFWan2.1-T2V-1.3B-Diffusers\snapshots\*\transformer\diffusion_pytorch_model.safetensors"
)[0]
REF = r"C:\Users\kschmid\.daydream-scope\models\MemFlow\base.pt"
OUT = r"C:\workspace\world\SFWan2.1_base.pt"

TOP = {
    "patch_embedding.weight": "model.patch_embedding.weight",
    "patch_embedding.bias": "model.patch_embedding.bias",
    "condition_embedder.text_embedder.linear_1.weight": "model.text_embedding.0.weight",
    "condition_embedder.text_embedder.linear_1.bias": "model.text_embedding.0.bias",
    "condition_embedder.text_embedder.linear_2.weight": "model.text_embedding.2.weight",
    "condition_embedder.text_embedder.linear_2.bias": "model.text_embedding.2.bias",
    "condition_embedder.time_embedder.linear_1.weight": "model.time_embedding.0.weight",
    "condition_embedder.time_embedder.linear_1.bias": "model.time_embedding.0.bias",
    "condition_embedder.time_embedder.linear_2.weight": "model.time_embedding.2.weight",
    "condition_embedder.time_embedder.linear_2.bias": "model.time_embedding.2.bias",
    "condition_embedder.time_proj.weight": "model.time_projection.1.weight",
    "condition_embedder.time_proj.bias": "model.time_projection.1.bias",
    "proj_out.weight": "model.head.head.weight",
    "proj_out.bias": "model.head.head.bias",
    "scale_shift_table": "model.head.modulation",
}
BLK = {
    "attn1.to_q": "self_attn.q", "attn1.to_k": "self_attn.k", "attn1.to_v": "self_attn.v",
    "attn1.to_out.0": "self_attn.o", "attn1.norm_q": "self_attn.norm_q", "attn1.norm_k": "self_attn.norm_k",
    "attn2.to_q": "cross_attn.q", "attn2.to_k": "cross_attn.k", "attn2.to_v": "cross_attn.v",
    "attn2.to_out.0": "cross_attn.o", "attn2.norm_q": "cross_attn.norm_q", "attn2.norm_k": "cross_attn.norm_k",
    "ffn.net.0.proj": "ffn.0", "ffn.net.2": "ffn.2",
    "norm2": "norm3", "scale_shift_table": "modulation",
}


def to_native(k: str):
    if k in TOP:
        return TOP[k]
    if k.startswith("blocks."):
        _, n, rest = k.split(".", 2)
        for src, dst in BLK.items():
            if rest == src or rest.startswith(src + "."):
                suffix = rest[len(src):]
                return f"model.blocks.{n}.{dst}{suffix}"
    return None


def main():
    print("loading SFWan2.1 diffusers transformer...")
    dif = load_file(SF)
    print(f"  {len(dif)} source keys")

    print("reading reference MemFlow base.pt keys/shapes...")
    ref = torch.load(REF, map_location="cpu", mmap=True, weights_only=False)["generator"]
    ref_shapes = {k: tuple(v.shape) for k, v in ref.items()}

    out = {}
    unmapped = []
    for k, v in dif.items():
        nk = to_native(k)
        if nk is None:
            unmapped.append(k)
            continue
        out[nk] = v.to(torch.float16)

    # ---- validation ----
    if unmapped:
        print(f"ERROR: {len(unmapped)} unmapped keys, e.g. {unmapped[:5]}")
        sys.exit(1)
    miss = set(ref_shapes) - set(out)
    extra = set(out) - set(ref_shapes)
    if miss:
        print(f"ERROR: {len(miss)} ref keys not produced, e.g. {sorted(miss)[:5]}")
        sys.exit(1)
    if extra:
        print(f"ERROR: {len(extra)} extra keys produced, e.g. {sorted(extra)[:5]}")
        sys.exit(1)
    bad = [(k, tuple(out[k].shape), ref_shapes[k]) for k in out if tuple(out[k].shape) != ref_shapes[k]]
    if bad:
        print(f"ERROR: {len(bad)} shape mismatches, e.g. {bad[:5]}")
        sys.exit(1)

    print(f"OK: {len(out)} keys, all names + shapes match MemFlow base.pt")
    print(f"saving fp16 -> {OUT}")
    torch.save({"generator": out}, OUT)
    print("done")


if __name__ == "__main__":
    main()
