"""Short-window encoder: distill the original 30 s encoder into the same encoder run on a shorter window.

    train/distill_enc.py <source model dir> <data dir (train/prep_data.py)> <out dir> [--steps N] [--eval-only]

Each sample: L seconds of speech (random clips joined, cut at a random point, like a streaming prefix). Teacher: the
original encoder (erf GELU, fp32) on the 30 s padded mel. Student: the same weights, sigmoid GELU, on the first W
seconds of that mel (W = smallest window >= L; mel frames do not depend on what comes after them, the audio after L is
zeros in both). Loss: relative squared error of the student's first token_len(L) rows (the rows the decoder reads)
against the teacher's. All windows share one set of weights; W = 30 keeps the original window in the training mix.
Writes <out>/enc_win.safetensors (best validation) and <out>/log.jsonl.
"""
import os, sys, json, time, math, argparse, numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enc_model import Enc
from moss_common import token_len
from transformers import WhisperFeatureExtractor
from safetensors.torch import save_file

ap = argparse.ArgumentParser(); ap.add_argument("md"); ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--eval-every", type=int, default=250)
ap.add_argument("--eval-only", action="store_true"); ap.add_argument("--init", default=None); ap.add_argument("--bench", type=int, default=0)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
WINS = [4, 8, 12, 20, 30]; WP = [0.25, 0.25, 0.2, 0.15, 0.15]; BS = {4: 8, 8: 6, 12: 4, 20: 2, 30: 1}
if os.environ.get("HALF_BS"): BS = {4: 4, 8: 3, 12: 2, 20: 1, 30: 1}   # less memory 
dev = torch.device("mps"); fe = WhisperFeatureExtractor.from_pretrained(a.md)


class Pool:
    def __init__(s, name):
        s.x = np.memmap(f"{a.data}/{name}.bin", "<i2", "r"); s.idx = np.load(f"{a.data}/{name}.idx.npy")

    def clip(s, rng): o, n = s.idx[rng.integers(len(s.idx))]; return s.x[o:o + n]


def sample(pools, rng, W):
    lo = ([0] + WINS)[WINS.index(W)]; L = rng.uniform(max(lo, 0.5), W)
    src = pools[0] if rng.random() < 0.6 else pools[1]; parts, n = [], 0; need = int(L * 16000)
    while n < need:
        c = src.clip(rng); parts += [c, np.zeros(int(rng.uniform(0, 0.4) * 16000), "<i2")]; n += len(c) + len(parts[-1])
    pcm = np.concatenate(parts)[:need].astype(np.float32) / 32768
    mel = fe(np.pad(pcm, (0, 480000 - len(pcm))), sampling_rate=16000, return_tensors="np").input_features[0]   # [80, 3000]
    return mel, token_len(len(pcm))


def batch(pools, rng, W, B):
    ms, ns = zip(*(sample(pools, rng, W) for _ in range(B)))
    return torch.from_numpy(np.stack(ms)).to(dev), list(ns)


def loss_fn(st, te, ns):
    return torch.stack([((st[i, :n] - te[i, :n]) ** 2).sum() / (te[i, :n] ** 2).sum() for i, n in enumerate(ns)]).mean()


teacher = Enc(a.md, "erf").to(dev).eval().requires_grad_(False)
TF16 = os.environ.get("TEACHER_FP16", "0") == "1"   # teacher in fp16 (faster, but segfaults on MPS in eval, torch 2.11); its error vs fp32 is printed at start
if TF16:
    t32 = teacher; teacher = Enc(a.md, "erf").to(dev).half().eval().requires_grad_(False)
    _tm = teacher.forward; teacher.forward = lambda mel: _tm(mel.half()).float()
student = Enc(a.md, "sig", override=a.init, ckpt=True).to(dev)
tr = [Pool("cv"), Pool("ascend")]; va = [Pool("cv_val"), Pool("ascend_val")]
vset = {W: [batch(va, np.random.default_rng(1000 + 10 * W + j), W, BS[W]) for j in range(max(1, 24 // BS[W]))] for W in WINS}


@torch.no_grad()
def evaluate():
    student.eval(); r = {}
    for W in WINS:
        es, cs = [], []
        for mel, ns in vset[W]:
            if os.environ.get("DBG"): print("eval", W, tuple(mel.shape), flush=True)
            te = teacher(mel)
            if os.environ.get("DBG"): print("teacher ok", flush=True)
            st = student(mel[:, :, :W * 100].contiguous())
            for i, n in enumerate(ns):
                t, s_ = te[i, :n].flatten(), st[i, :n].flatten()
                es.append(float((s_ - t).norm() / t.norm())); cs.append(float((s_ @ t) / s_.norm() / t.norm()))
        r[W] = {"rel": round(float(np.mean(es)), 4), "cos": round(float(np.mean(cs)), 5)}
    student.train(); return r


log = open(f"{a.out}/log.jsonl", "a"); t0 = time.time()
def out(d): d["min"] = round((time.time() - t0) / 60, 1); print(json.dumps(d), flush=True); log.write(json.dumps(d) + "\n"); log.flush()

if TF16 and a.bench: del t32
if a.bench:   # seconds per step for each window
    rng = np.random.default_rng(0); opt = torch.optim.AdamW(student.parameters(), lr=0)
    for W in WINS:
        for k in range(a.bench + 1):
            if k == 1: torch.mps.synchronize(); t = time.time()
            mel, ns = batch(tr, rng, W, BS[W])
            with torch.no_grad(): te = teacher(mel)
            loss_fn(student(mel[:, :, :W * 100].contiguous()), te, ns).backward(); opt.step(); opt.zero_grad()
        torch.mps.synchronize(); out({"bench_W": W, "B": BS[W], "s_per_step": round((time.time() - t) / a.bench, 2), "mem_gb": round(torch.mps.driver_allocated_memory() / 2**30, 1)})
    sys.exit()

if TF16:
    with torch.no_grad():
        mel, ns = vset[30][0]; r32, r16 = t32(mel)[0, :ns[0]], teacher(mel)[0, :ns[0]]
    out({"teacher_fp16_rel_vs_fp32": round(float((r16 - r32).norm() / r32.norm()), 5)}); del t32
ev = evaluate(); out({"step": 0, "val": ev})
if a.eval_only: sys.exit()
best = np.mean([v["rel"] for v in ev.values()])
opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
rng = np.random.default_rng(20261220); run = []
for step in range(1, a.steps + 1):
    W = int(rng.choice(WINS, p=WP)); mel, ns = batch(tr, rng, W, BS[W])
    with torch.no_grad(): te = teacher(mel)
    loss = loss_fn(student(mel[:, :, :W * 100].contiguous()), te, ns); loss.backward()
    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0); opt.step(); opt.zero_grad(); sched.step(); run.append(float(loss))
    if step % 50 == 0: out({"step": step, "loss": round(float(np.mean(run)), 5), "lr": sched.get_last_lr()[0]}); run = []
    if step % a.eval_every == 0 or step == a.steps:
        ev = evaluate(); m = np.mean([v["rel"] for v in ev.values()]); out({"step": step, "val": ev, "mean_rel": round(float(m), 4)})
        if m < best: best = m; save_file(student.state(), f"{a.out}/enc_win.safetensors"); out({"saved": step})
