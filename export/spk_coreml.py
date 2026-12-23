"""WeSpeaker ResNet34-LM ONNX -> Core ML (fp16, variable length). Reads the ONNX protobuf directly (no onnx package needed) and
replays the graph in torch. spk_coreml.py <model.onnx> <out.mlpackage>"""
import sys, struct, numpy as np, torch, torch.nn.functional as F
def fields(b):
    i = 0
    def vi():
        nonlocal i; r = s = 0
        while True:
            c = b[i]; i += 1; r |= (c & 127) << s; s += 7
            if c < 128: return r
    while i < len(b):
        k = vi(); f, w = k >> 3, k & 7
        if w == 0: v = vi()
        elif w == 1: v = b[i:i + 8]; i += 8
        elif w == 2: n = vi(); v = b[i:i + n]; i += n
        else: v = b[i:i + 4]; i += 4
        yield f, w, v
def ints(w, v):
    if w == 0: return [v]
    o, i = [], 0
    while i < len(v):
        r = s = 0
        while True:
            c = v[i]; i += 1; r |= (c & 127) << s; s += 7
            if c < 128: break
        o.append(r)
    return o
sg = lambda x: x - (1 << 64) if x >> 63 else x
def tensor(b):
    d, t, name, raw, fl, il = [], 0, "", None, [], []
    for f, w, v in fields(b):
        if f == 1: d += ints(w, v)
        elif f == 2: t = v
        elif f == 8: name = v.decode()
        elif f == 9: raw = v
        elif f == 4: fl += list(np.frombuffer(v, "<f4"))
        elif f == 7: il += [sg(x) for x in ints(w, v)]
    dt = {1: "<f4", 7: "<i8", 6: "<i4", 11: "<f8"}[t]; a = np.frombuffer(raw, dt) if raw is not None else np.array(fl or il, dt)
    return name, torch.from_numpy(a.reshape(d).copy())
def attr(b):
    n, r = "", {}
    for f, w, v in fields(b):
        if f == 1: n = v.decode()
        elif f == 2: r["f"] = struct.unpack("<f", v)[0]
        elif f == 3: r["i"] = sg(v)
        elif f == 4: r["s"] = v
        elif f == 5: r["t"] = tensor(v)[1]
        elif f == 8: r.setdefault("l", []).extend(sg(x) for x in ints(w, v))
    return n, next(iter(r.values())) if r else None
g = next(v for f, w, v in fields(open(sys.argv[1], "rb").read()) if f == 7); N, W, IN, OUT = [], {}, [], []
for f, w, v in fields(g):
    if f == 1:
        n = dict(i=[], o=[], a={}, op="")
        for f2, w2, v2 in fields(v):
            if f2 == 1: n["i"].append(v2.decode())
            elif f2 == 2: n["o"].append(v2.decode())
            elif f2 == 4: n["op"] = v2.decode()
            elif f2 == 5: k, x = attr(v2); n["a"][k] = x
        N.append(n)
    elif f == 5: k, t = tensor(v); W[k] = t
    elif f in (11, 12): (IN if f == 11 else OUT).append(next(x for a, _, x in fields(v) if a == 1).decode())
cut = next(i for i, n in enumerate(N) if n["op"] == "ReduceMean")
class Net(torch.nn.Module):
    """feats [1, T, 80] (mean already removed) -> embs [1, 256]"""
    def __init__(s):
        super().__init__()
        for k, t in W.items(): s.register_buffer("w_" + k.replace(".", "_").replace(":", "_"), t)
    def forward(s, x):
        w = lambda k: getattr(s, "w_" + k.replace(".", "_").replace(":", "_")); v = {"feats": x}
        for n in N[:cut]:
            if n["op"] == "Constant": continue        # Unsqueeze axes
            i, a = n["i"], n["a"]; g = lambda k: v[k] if k in v else w(k)
            if n["op"] == "Conv": y = F.conv2d(g(i[0]), w(i[1]), w(i[2]) if len(i) > 2 else None, stride=a["strides"], padding=a["pads"][:2], dilation=a.get("dilations", 1), groups=a.get("group", 1))
            elif n["op"] == "Relu": y = F.relu(g(i[0]))
            elif n["op"] == "Add": y = g(i[0]) + g(i[1])
            elif n["op"] == "Transpose": y = g(i[0]).permute(*a["perm"])
            elif n["op"] == "Unsqueeze": y = g(i[0]).unsqueeze(1)
            else: raise ValueError(n["op"])
            v[n["o"][0]] = y
        m = y.mean(-1); d = y - y.mean(-1, keepdim=True); t = y.shape[-1]; sd = torch.sqrt((d * d).sum(-1) / (t - 1) + 1e-7)
        return F.linear(torch.cat([m.flatten(1), sd.flatten(1)], 1), w("model.seg_1.weight"), w("model.seg_1.bias")) - w("mean_vec")
if __name__ == "__main__":
    import coremltools as ct
    net = Net().eval(); x = torch.randn(1, 300, 80)
    with torch.no_grad(): tr = torch.jit.trace(net, x)
    m = ct.convert(tr, inputs=[ct.TensorType("feats", (1, ct.RangeDim(25, 3000, default=300), 80), dtype=np.float32)], outputs=[ct.TensorType("embs", dtype=np.float32)],
                   minimum_deployment_target=ct.target.iOS18, compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_ONLY)
    m.save(sys.argv[2])
    for T in (50, 300, 777):
        x = torch.randn(1, T, 80); a = net(x).detach().numpy()[0]; b = m.predict({"feats": x.numpy()})["embs"][0]; print(T, "cos torch vs Core ML", float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
