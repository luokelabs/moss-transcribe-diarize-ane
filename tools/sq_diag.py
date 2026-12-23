"""SmoothQuant W8A8 check for the encoder with held-out data: activation stats (per input channel absmax, and the
per-tensor scales an int8 calibration would pick) from calibration recordings, error on other recordings.

    tools/sq_diag.py <source model dir> --cal f1 f2 ... --test g1 g2 ... [--alpha 0.8,0.9] [--keep L20.fc2,...]

Error = quantized vs the same fp32 module (quantization error only; fp16 on the ANE adds its own ~3.5%).
"""
import sys, os, json, argparse, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
ap = argparse.ArgumentParser(); ap.add_argument("md"); ap.add_argument("--cal", nargs="+"); ap.add_argument("--test", nargs="+")
ap.add_argument("--alpha", default="0.8,0.9"); ap.add_argument("--keep", default=""); a = ap.parse_args()
from paths import BENCH_VOICE; sys.path.insert(0, str(BENCH_VOICE)); import common
from transformers import WhisperFeatureExtractor
from moss_common import mel_chunks
src = open(f"{ROOT}/export/encoder.py").read(); src = src[:src.index("m = (EncCF()")].replace("import coremltools as ct", "")
sys.argv = ["encoder.py", a.md, "/dev/null"]; ns = {"__name__": "enc"}; exec(src, ns); F = ns["F"]; lin0 = F.linear
fe = WhisperFeatureExtractor.from_pretrained(a.md)
def mels(fs):
    out = []
    for f in fs:
        pcm = (np.frombuffer(common.wav_pcm(open(f, "rb").read()), "<i2") if f.endswith(".wav") else np.frombuffer(common.to_pcm(f), "<i2")).astype(np.float32) / 32768
        m, _ = mel_chunks(fe, pcm); out += [torch.from_numpy(np.asarray(x, np.float32)[None]) for x in m]
    return out
names = [f"L{i}.{n}" for i in range(ns["L"]) for n in ("q", "k", "v", "o", "fc1", "fc2")] + ["ad.0", "ad.2"]
st = {"mode": "ref", "i": 0, "alpha": 0.8}; CH, TM = {}, {}; KEEP = set(a.keep.split(",")) - {""}
q8 = lambda x, s: (x / s).round().clamp(-127, 127) * s
qw = lambda w: (lambda s: (w / s).round().clamp(-127, 127) * s)(w.abs().amax(1, keepdim=True) / 127)
def smooth(i, w): al = st["alpha"]; return (CH[i].clamp(min=1e-5) ** al / w.abs().amax(0).clamp(min=1e-5) ** (1 - al)).clamp(min=1e-5)
def lin(x, w, b=None):
    i = st["i"]; st["i"] += 1
    if st["mode"] == "ref": return lin0(x, w, b)
    if st["mode"] == "stat":
        c = x.abs().reshape(-1, x.shape[-1]).amax(0); CH[i] = torch.maximum(CH.get(i, c), c)
        if names[i] not in KEEP:
            t = (x / smooth(i, w)).abs().max() if i in CH and st.get("pass2") else None
            if t is not None: TM[i] = max(TM.get(i, 0), float(t))
        return lin0(x, w, b)
    if names[i] in KEEP: return lin0(x, w, b)
    s = smooth(i, w); return lin0(q8(x / s, TM[i] / 127), qw(w * s), b)
F.linear = lin; m = ns["Enc"]().eval(); cal, test = mels(a.cal), mels(a.test)
res = []
with torch.no_grad():
    for al in [float(x) for x in a.alpha.split(",")]:
        st["alpha"] = al; TM.clear()
        if not CH:
            st["mode"] = "stat"
            for x in cal: st["i"] = 0; m(x)
        st["mode"] = "stat"; st["pass2"] = True
        for x in cal: st["i"] = 0; m(x)
        errs = []
        for x in test:
            st["mode"] = "ref"; st["i"] = 0; r = m(x); st["mode"] = "q"; st["i"] = 0; y = m(x)
            errs.append((float((y - r).norm() / r.norm()), float((y * r).sum() / y.norm() / r.norm())))
        print(json.dumps({"alpha": al, "keep": sorted(KEEP), "rel_err": [round(e, 4) for e, _ in errs], "cos": [round(c, 5) for _, c in errs]}), flush=True)
