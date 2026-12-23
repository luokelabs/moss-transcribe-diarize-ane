"""Qwen3-0.6B text decoder of MOSS-Transcribe-Diarize -> MLX Swift weights: every linear and the (tied) embedding as
affine 8-bit, group 64 (what gpu_mlx.py does with nn.quantize), norms fp16. numpy only.
    export/decoder_mlx.py <models/src> <out dir>
"""
import sys, os, json, struct, numpy as np
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)

def read_st(p):
    f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); base = 8 + n; mm = np.memmap(p, np.uint8, "r")
    for k, v in h.items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]; raw = mm[base + a: base + b]
        if v["dtype"] == "BF16": x = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else: x = raw.view({"F16": np.float16, "F32": np.float32}[v["dtype"]]).astype(np.float32)
        yield k, x.reshape(v["shape"])

def quant(w, bits=8, g=64):
    O, I = w.shape; x = w.reshape(O, I // g, g); mn, mx = x.min(-1, keepdims=True), x.max(-1, keepdims=True)
    s = np.maximum((mx - mn) / (2 ** bits - 1), 1e-8); q = np.clip(np.round((x - mn) / s), 0, 2 ** bits - 1).astype(np.uint32).reshape(O, I)
    per = 32 // bits; q = q.reshape(O, I // per, per); packed = np.zeros((O, I // per), np.uint32)
    for i in range(per): packed |= q[:, :, i] << (bits * i)
    return packed, s[..., 0].astype(np.float16), mn[..., 0].astype(np.float16)

T = {}
for f in sorted(os.listdir(src)):
    if not f.endswith(".safetensors"): continue
    for k, v in read_st(f"{src}/{f}"):
        if not k.startswith("model.language_model."): continue
        k = "model." + k[len("model.language_model."):]
        if v.ndim == 2:
            b = k[:-len(".weight")]; T[b + ".weight"], T[b + ".scales"], T[b + ".biases"] = quant(v)
        else: T[k] = v.astype(np.float16)

def write_st(p, T):
    h, off, blobs = {}, 0, []
    for k in sorted(T):
        a = np.ascontiguousarray(T[k]); b = a.tobytes(); h[k] = {"dtype": {np.dtype(np.uint32): "U32", np.dtype(np.float16): "F16"}[a.dtype], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        off += len(b); blobs.append(b)
    hj = json.dumps(h).encode(); hj += b" " * (-len(hj) % 8)
    with open(p, "wb") as f:
        f.write(struct.pack("<Q", len(hj))); f.write(hj); [f.write(b) for b in blobs]
write_st(f"{out}/decoder.safetensors", T)
print(len(T), "tensors", round(os.path.getsize(f"{out}/decoder.safetensors") / 2**20), "MB", [k for k in T if "layers" not in k])
json.dump({"group_size": 64, "bits": {k[:-len(".scales")]: 8 for k in T if k.endswith(".scales")}}, open(f"{out}/quant.json", "w"))
