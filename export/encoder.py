"""MOSS-Transcribe-Diarize audio front end -> Core ML (FP16) for the ANE: Whisper-medium encoder + 4x time merge + VQAdaptor.

    export/encoder.py <source model dir> <out prefix> [dump dir from ref/ref_torch.py]   -> <out>.mlpackage, <out>.json

Input mel [1, 80, 3000] (one 30 s chunk, zero-padded audio exactly as the original processor pads it), output
emb [1, 375, 1024] (the decoder's audio rows; keep the first token_len(samples) of them). The original model runs the
encoder on the padded 30 s too, so there is no key mask: the result matches it bit for bit up to fp16.

GELU: the ANE's erf/tanh GELU has ~4% error per op; default here is x * sigmoid(1.5957691 * (x + 0.044715 x^3)).
env GELU=erf|tanh|sig to compare. LN_S=<s> divides LayerNorm inputs by s (scale invariant) if fp16 overflows.
SQ=<alpha> SQ_CAL=f1,f2,..: SmoothQuant the q/k/v, out_proj and fc1 inputs (for export/enc_a8.py OPS_SKIP=fc2,ad).
WIN=<s> (default 30): shorter window (train/distill_enc.py), ENC_W=<safetensors>: fine-tuned weights, SQ_STATS=<file>: share SmoothQuant
scales between windows (written at WIN=30).
CUS=ane,gpu,cpu: compute units to check against the fp32 torch reference (erf GELU).
"""
import sys, json, time, os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file
import coremltools as ct

_G = os.environ.get("GELU", "sig")
_gelu0 = F.gelu


def gelu(x):
    if _G == "tanh": return _gelu0(x, approximate="tanh")
    if _G == "sig": return x * torch.sigmoid(1.5957691216057308 * (x + 0.044715 * x * x * x))
    return _gelu0(x)


md, out = sys.argv[1], sys.argv[2]
cfg = json.load(open(f"{md}/config.json")); ac = cfg["audio_config"]
D, H, FF, L, NM = ac["d_model"], ac["encoder_attention_heads"], ac["encoder_ffn_dim"], ac["encoder_layers"], ac["num_mel_bins"]
MS, DT = cfg["audio_merge_size"], cfg["text_config"]["hidden_size"]; EPS_T = cfg["text_config"]["rms_norm_eps"]
WIN = int(os.environ.get("WIN", 30))   # window in seconds (even): mel [1, 80, 100 WIN] -> emb [1, 12.5 WIN, 1024]
NF, NT = 50 * WIN, 50 * WIN // MS
SD = {}
for f in sorted(os.listdir(md)):
    if f.endswith(".safetensors"):
        SD.update({k: v.float() for k, v in load_file(f"{md}/{f}").items() if k.startswith(("model.whisper_encoder.", "model.vq_adaptor."))})
if os.environ.get("ENC_W"): SD.update({k: v.float() for k, v in load_file(os.environ["ENC_W"]).items()})   # train/distill_enc.py weights
LN_S = float(os.environ.get("LN_S", "1"))
QB = int(os.environ.get("QB", 1500))   # query rows per attention block (1500 = one block)
# LAYOUT=orig (default, [1, T, C]; fastest on the M3 Pro and M6 ANE) | cf ([1, C, 1, T] with 1x1 convs)


def ln(x, w, b, eps=1e-5): return F.layer_norm(x * (1.0 / LN_S), (w.shape[0],), w, b, eps / (LN_S * LN_S))


class Enc(nn.Module):
    def __init__(s):
        super().__init__(); s.p = nn.ParameterDict()
        for k, v in SD.items(): s.p[k.replace(".", "__")] = nn.Parameter(v, requires_grad=False)

    def w(s, k): return s.p[k.replace(".", "__")]

    def forward(s, mel):                                   # mel [1, 80, 3000]
        e = "model.whisper_encoder."; w = s.w
        x = gelu(F.conv1d(mel, w(e + "conv1.weight"), w(e + "conv1.bias"), padding=1))
        x = gelu(F.conv1d(x, w(e + "conv2.weight"), w(e + "conv2.bias"), stride=2, padding=1))
        x = x.transpose(1, 2) + w(e + "embed_positions.weight")[:NF][None]     # [1, NF, D]
        hd = D // H
        for i in range(L):
            p = f"{e}layers.{i}."
            h = ln(x, w(p + "self_attn_layer_norm.weight"), w(p + "self_attn_layer_norm.bias"))
            q = F.linear(h, w(p + "self_attn.q_proj.weight"), w(p + "self_attn.q_proj.bias")) * hd ** -0.5
            k = F.linear(h, w(p + "self_attn.k_proj.weight"))
            v = F.linear(h, w(p + "self_attn.v_proj.weight"), w(p + "self_attn.v_proj.bias"))
            q, k, v = (t.view(1, NF, H, hd).transpose(1, 2) for t in (q, k, v))
            kt = k.transpose(-1, -2)
            a = torch.cat([torch.softmax(q[:, :, q0:q0 + QB] @ kt, -1) @ v for q0 in range(0, NF, QB)], 2) if QB < NF else torch.softmax(q @ kt, -1) @ v
            x = x + F.linear(a.transpose(1, 2).reshape(1, NF, D), w(p + "self_attn.out_proj.weight"), w(p + "self_attn.out_proj.bias"))
            h = ln(x, w(p + "final_layer_norm.weight"), w(p + "final_layer_norm.bias"))
            x = x + F.linear(gelu(F.linear(h, w(p + "fc1.weight"), w(p + "fc1.bias"))), w(p + "fc2.weight"), w(p + "fc2.bias"))
        x = ln(x, w(e + "layer_norm.weight"), w(e + "layer_norm.bias"))
        x = x.reshape(1, NT, D * MS)                                              # 4x time merge
        a = "model.vq_adaptor.layers."
        x = F.linear(F.silu(F.linear(x, w(a + "0.weight"), w(a + "0.bias"))), w(a + "2.weight"), w(a + "2.bias"))
        return ln(x, w(a + "3.weight"), w(a + "3.bias"), EPS_T)




def ln_c(x, w, b, eps=1e-5):   # LayerNorm over channels of [1, C, 1, T]
    x = x * (1.0 / LN_S); mu = x.mean(1, keepdim=True); d = x - mu
    return d * torch.rsqrt((d * d).mean(1, keepdim=True) + eps / (LN_S * LN_S)) * w.view(1, -1, 1, 1) + b.view(1, -1, 1, 1)


class EncCF(Enc):  # noqa
    """Same math in the ANE's native layout: activations [1, C, 1, T], every linear a 1x1 conv, LayerNorm over channels,
    attention batched over heads with optional query blocks (env QB)."""
    def forward(s, mel):                                   # mel [1, 80, 3000]
        e = "model.whisper_encoder."; w = s.w; hd = D // H
        c = lambda x, n, bias=True: F.conv2d(x, w(n + ".weight")[:, :, None, None], w(n + ".bias") if bias else None)
        x = mel.view(1, NM, 1, 3000)
        x = gelu(F.conv2d(x, w(e + "conv1.weight")[:, :, None, :], w(e + "conv1.bias"), padding=(0, 1)))
        x = gelu(F.conv2d(x, w(e + "conv2.weight")[:, :, None, :], w(e + "conv2.bias"), stride=(1, 2), padding=(0, 1)))
        x = x + w(e + "embed_positions.weight").t().reshape(1, D, 1, NF)
        for i in range(L):
            p = f"{e}layers.{i}."
            h = ln_c(x, w(p + "self_attn_layer_norm.weight"), w(p + "self_attn_layer_norm.bias"))
            q = (c(h, p + "self_attn.q_proj") * hd ** -0.5).view(H, hd, NF).transpose(1, 2)   # [H, T, hd]
            k = c(h, p + "self_attn.k_proj", False).view(H, hd, NF)                            # [H, hd, T]
            v = c(h, p + "self_attn.v_proj").view(H, hd, NF)                                   # [H, hd, T]
            outs = []
            for q0 in range(0, NF, QB):
                pr = torch.softmax(q[:, q0:q0 + QB] @ k, -1)                                   # [H, qb, T]
                outs.append(v @ pr.transpose(1, 2))                                             # [H, hd, qb]
            a = torch.cat(outs, -1) if len(outs) > 1 else outs[0]
            x = x + c(a.reshape(1, D, 1, NF), p + "self_attn.out_proj")
            h = ln_c(x, w(p + "final_layer_norm.weight"), w(p + "final_layer_norm.bias"))
            x = x + c(gelu(c(h, p + "fc1")), p + "fc2")
        x = ln_c(x, w(e + "layer_norm.weight"), w(e + "layer_norm.bias"))
        x = x.view(1, D, NT, MS).permute(0, 3, 1, 2).reshape(1, MS * D, 1, NT)              # 4x time merge
        a = "model.vq_adaptor.layers."
        x = c(F.silu(c(x, a + "0")), a + "2")
        return ln_c(x, w(a + "3.weight"), w(a + "3.bias"), EPS_T).view(1, DT, NT).transpose(1, 2)


SQ = float(os.environ.get("SQ", 0))
if SQ:   # SmoothQuant for W8A8 (export/enc_a8.py): move activation outliers into the weights, folded so no op is added
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); from moss_common import mel_chunks
    from paths import BENCH_VOICE; sys.path.insert(0, str(BENCH_VOICE)); import common
    from transformers import WhisperFeatureExtractor
    fe = WhisperFeatureExtractor.from_pretrained(md); CH = {}; lin0 = F.linear; ctr = [0]

    def rec(x, w, b=None):   # per input channel absmax of the q/k/v (shared), out_proj and fc1 inputs
        i = ctr[0]; ctr[0] += 1
        if i < 6 * L and i % 6 in (0, 3, 4):
            c = x.abs().reshape(-1, x.shape[-1]).amax(0); CH[i] = torch.maximum(CH.get(i, c), c)
        return lin0(x, w, b)
    SQF = os.environ.get("SQ_STATS")   # stats file: written on the first build, read by the others (same smoothing for every window)
    if SQF and os.path.exists(SQF): CH = torch.load(SQF)
    else:
        assert WIN == 30, "compute SQ_STATS at WIN=30 first"
        F.linear = rec; m0 = Enc().eval()
        with torch.no_grad():
            for f in os.environ["SQ_CAL"].split(","):
                pcm = (np.frombuffer(common.wav_pcm(open(f, "rb").read()), "<i2") if f.endswith(".wav") else np.frombuffer(common.to_pcm(f), "<i2")).astype(np.float32) / 32768
                for x in mel_chunks(fe, pcm)[0]: ctr[0] = 0; m0(torch.from_numpy(np.asarray(x, np.float32)[None]))
        F.linear = lin0; del m0
        if SQF: torch.save(CH, SQF)
    sm = lambda c, wm: (c.clamp(min=1e-5) ** SQ / wm.clamp(min=1e-5) ** (1 - SQ)).clamp(min=1e-5)
    e = "model.whisper_encoder."
    for i in range(L):
        p = f"{e}layers.{i}."; A = p + "self_attn."
        qkv = [A + n + "_proj.weight" for n in "qkv"]
        s0 = sm(CH[6 * i], torch.cat([SD[k] for k in qkv]).abs().amax(0))                      # LN1 -> q, k, v
        SD[p + "self_attn_layer_norm.weight"] /= s0; SD[p + "self_attn_layer_norm.bias"] /= s0
        for k in qkv: SD[k] *= s0
        s3 = sm(CH[6 * i + 3], SD[A + "out_proj.weight"].abs().amax(0))                         # v rows -> out_proj
        SD[A + "v_proj.weight"] /= s3[:, None]; SD[A + "v_proj.bias"] /= s3; SD[A + "out_proj.weight"] *= s3
        s4 = sm(CH[6 * i + 4], SD[p + "fc1.weight"].abs().amax(0))                               # LN2 -> fc1
        SD[p + "final_layer_norm.weight"] /= s4; SD[p + "final_layer_norm.bias"] /= s4; SD[p + "fc1.weight"] *= s4
    print(json.dumps({"smoothquant": SQ, "cal": os.environ["SQ_CAL"].count(",") + 1}), flush=True)


m = (EncCF() if os.environ.get("LAYOUT", "orig") == "cf" else Enc()).eval()
dump = sys.argv[3] if len(sys.argv) > 3 else None
mel = (torch.from_numpy(np.load(f"{dump}/mel.npy")[:1]).float() if dump else torch.randn(1, NM, 3000) * 0.5)[:, :, :100 * WIN].contiguous()
with torch.no_grad():
    g, _G = _G, "erf"; ref = m(mel).numpy(); _G = g
    if dump and WIN == 30 and not os.environ.get("ENC_W"):   # this module with the erf GELU == the original model's encoder + adaptor
        lens = json.load(open(f"{dump}/meta.json"))["lens"]; ad = np.load(f"{dump}/adapted.npy")
        print("rewrite vs original (fp32):", float(np.abs(ref[0, :lens[0]] - ad[:lens[0]]).max()), flush=True)
t0 = time.time()
ml = ct.convert(torch.jit.trace(m, (mel,), check_trace=False),
                inputs=[ct.TensorType("mel", shape=(1, NM, 100 * WIN), dtype=np.float16)],
                outputs=[ct.TensorType("emb", dtype=np.float16)], compute_precision=ct.precision.FLOAT16,
                minimum_deployment_target=ct.target.macOS15, compute_units=ct.ComputeUnit.CPU_AND_NE)
ml.save(out + ".mlpackage"); print(json.dumps({"saved": out + ".mlpackage", "gelu": _G, "convert_s": round(time.time() - t0, 1)}), flush=True)
x = {"mel": np.ascontiguousarray(mel.numpy(), dtype=np.float16)}
res = {}
for name, cu in [(n, c) for n, c in (("ane", ct.ComputeUnit.CPU_AND_NE), ("gpu", ct.ComputeUnit.CPU_AND_GPU), ("cpu", ct.ComputeUnit.CPU_ONLY)) if n in os.environ.get("CUS", "ane")]:
    t0 = time.time(); mm = ct.models.MLModel(out + ".mlpackage", compute_units=cu); load = time.time() - t0
    y = mm.predict(x)["emb"].astype(np.float32)
    for _ in range(3): mm.predict(x)
    ts = []
    for _ in range(10):
        t = time.perf_counter(); mm.predict(x); ts.append((time.perf_counter() - t) * 1000)
    cos = float((y * ref).sum() / np.linalg.norm(y) / np.linalg.norm(ref)); rel = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
    res[name] = {"load_s": round(load, 1), "p50_ms": round(float(np.median(ts)), 2), "cos_vs_fp32_erf": round(cos, 5), "rel_err": round(rel, 4), "finite": bool(np.isfinite(y).all())}
    print(name, json.dumps(res[name]), flush=True)
json.dump(res, open(out + ".json", "w"))
