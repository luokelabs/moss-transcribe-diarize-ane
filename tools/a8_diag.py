"""Which encoder linears break int8 activations? Simulates per-tensor symmetric int8 on each F.linear / conv input
(scale = the input's own absmax / 127, the best a calibration can do) in the fp32 torch encoder of export/encoder.py.

    tools/a8_diag.py <source model dir> <dump dir> [--w8]

Prints per op: absmax, absmax / rms (outlier ratio), rel error of the op output; then the end-to-end error against fp32
with all inputs quantized and with the worst K left in fp16.
"""
import sys, os, json, numpy as np, torch
md, dump = sys.argv[1], sys.argv[2]; W8 = "--w8" in sys.argv
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../export/encoder.py")).read()
src = src[:src.index("m = (EncCF()")].replace("import coremltools as ct", "")
sys.argv = ["encoder.py", md, "/dev/null"]; ns = {"__name__": "enc"}; exec(src, ns)
F = ns["F"]; lin0, conv0 = F.linear, F.conv1d
mode = {"q": set(), "rec": None, "stat": None, "alpha": None}; calls = []; XMAX = {}


def q8(x):
    s = x.abs().max() / 127; return (x / s).round().clamp(-127, 127) * s


def qw(w):  # per output channel int8
    s = w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True) / 127; return (w / s).round().clamp(-127, 127) * s


def lin(x, w, b=None):
    i = len(calls); calls.append(1)
    if mode["rec"] is not None:
        y = lin0(x, w, b); yq = lin0(q8(x), w, b)
        mode["rec"].append({"i": i, "shape": list(w.shape), "amax": float(x.abs().max()), "out_ratio": float(x.abs().max() / x.pow(2).mean().sqrt()),
                            "rel": float((yq - y).norm() / y.norm())})
        return y
    if mode["stat"] is not None: XMAX[i] = x.abs().reshape(-1, x.shape[-1]).amax(0); return lin0(x, w, b)
    if i in mode["q"] and mode["alpha"] is not None:   # SmoothQuant: x / s, W * s per input channel
        a = mode["alpha"]; sm = (XMAX[i].clamp(min=1e-5) ** a / w.abs().amax(0).clamp(min=1e-5) ** (1 - a)).clamp(min=1e-5)
        return lin0(q8(x / sm), qw(w * sm) if W8 else w * sm, b)
    return lin0(q8(x) if i in mode["q"] else x, qw(w) if W8 and i in mode["q"] else w, b)


F.linear = lin
m = ns["Enc"]().eval(); mel = torch.from_numpy(np.load(f"{dump}/mel.npy")[:1]).float()
names = []
for i in range(ns["L"]): names += [f"L{i}.{n}" for n in ("q", "k", "v", "o", "fc1", "fc2")]
names += ["ad.0", "ad.2"]
with torch.no_grad():
    calls.clear(); ref = m(mel)
    mode["rec"] = []; calls.clear(); m(mel); rec = mode["rec"]; mode["rec"] = None
    for r in rec: r["name"] = names[r["i"]] if r["i"] < len(names) else str(r["i"])
    for r in sorted(rec, key=lambda r: -r["rel"])[:15]: print(json.dumps(r))
    order = [r["i"] for r in sorted(rec, key=lambda r: -r["rel"])]
    mode["stat"] = 1; calls.clear(); m(mel); mode["stat"] = None
    for a in (0.5, 0.65, 0.8):
        mode["alpha"] = a; mode["q"] = set(range(len(rec))); calls.clear(); y = m(mel)
        print(json.dumps({"smoothquant_alpha": a, "w8": W8, "rel_err": round(float((y - ref).norm() / ref.norm()), 4), "cos": round(float((y * ref).sum() / y.norm() / ref.norm()), 5)}), flush=True)
    mode["alpha"] = None
    for k in (0, 8, 48):
        mode["q"] = set(order[k:]); calls.clear(); y = m(mel)
        print(json.dumps({"fp16_kept": k, "kept": [names[i] for i in order[:k]][:8], "rel_err": round(float((y - ref).norm() / ref.norm()), 4),
                          "cos": round(float((y * ref).sum() / y.norm() / ref.norm()), 5)}), flush=True)
