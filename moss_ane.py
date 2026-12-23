"""MOSS-Transcribe-Diarize fully on the Apple Neural Engine.

log-mel (CPU, WhisperFeatureExtractor) -> Whisper encoder + time merge + adaptor (Core ML fp16, one 30 s chunk per call,
export/encoder.py) -> prompt embeddings -> Qwen3-0.6B decoder (Core AI, export/decoder.py, host-owned KV, Forge Swift
bridge). Greedy; an optional draft (e.g. the previous text of the same recording) is verified in one call.

Entries: the decoder chunks carry one entry per row count in build.json TS (e.g. v1, v8, p64). Prefill runs in p64
steps (the last partial step on the smallest entry that fits); decode uses the smallest head-chained entry that holds the
token plus the draft rows, so plain decoding costs one row, not 64 (the 0.6B ASR p64-only build paid 64 rows per token).

Model directory: enc.mlmodelc (or .mlpackage), <decoder dir>/chunk*.aimodel + head.aimodel + build.json, embed.f16
(raw fp16, 151936 x 1024, memory-mapped), tokenizer + preprocessor files.
"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import BRIDGE
sys.path.insert(0, str(BRIDGE))
os.environ.setdefault("MPSGRAPH_ANE_BONDED_COMPILE_MODE", "2")
import coreai_bridge as B
import coremltools as ct
from transformers import WhisperFeatureExtractor
from moss_common import Prompt, Draft, mel_chunks, load_tokenizer

HD, NEG = 128, np.float16(-30000)
INV = 1e6 ** (-np.arange(0, HD, 2) / HD)


def load_dir(d):
    info = json.load(open(f"{d}/build.json"))
    chunks = [B.Model(f"{d}/chunk{c}.aimodel", compute="ane") for c in range(info["NCHUNK"])]
    return info, chunks, B.Model(f"{d}/head.aimodel", compute="ane")


class Decoder:
    def __init__(self, d, vt=None, cap=None, loaded=None):
        """One history size. A package built with ENTRIES holds several (shared weights): pass loaded=load_dir(d) and cap."""
        info, chunks, head = loaded or load_dir(d); NC, HP = info["NCHUNK"], info["HP"]
        if "ENTRIES" in info:
            self.CAP = cap or info["CAP"]; ent = {T: n for n, T, c in info["ENTRIES"] if c == self.CAP}
        else:
            self.CAP = info["CAP"]; ent = {T: f"{'v' if T <= 8 else 'p'}{T}" for T in info["TS"]}
        self.TS = sorted(ent)
        self._keep = [chunks, head]
        fn = {(c, T): chunks[c].function(ent[T]) for c in range(NC) for T in self.TS}
        hf = {int(n[1:]): head.function(n) for n in head.function_names}
        self.VT = sorted(T for T in self.TS if T in hf and (vt is None or T in vt)); self.TP = max(self.TS)
        NL = sum(1 for n in fn[(0, self.TS[0])].input_names if n.startswith("k"))
        hist = {(c, a, j): fn[(c, self.TS[0])].buffer("input", f"{a}{j}") for c in range(NC) for a in "kv" for j in range(NL)}
        self.H = {k: v.np for k, v in hist.items()}; self.plans, self.body, self.bufs = {}, {}, {}
        for T in self.TS:
            io = {n: fn[(0, T)].buffer("input", n) for n in ("x", "cos", "sin", "mask")}; x = io["x"]; bind = []; new = {}
            for c in range(NC):
                f = fn[(c, T)]
                y = fn[(c + 1, T)].buffer("input", "x") if c + 1 < NC else (hf[T].buffer("input", "x") if T in hf else f.buffer("output", "y"))
                outs = {"y": y}
                for a in "kv":
                    for j in range(NL):
                        outs[f"{a}n{j}"] = new[(c, a, j)] = f.buffer("output", f"{a}n{j}")
                bind.append(f.bind({"x": x, "cos": io["cos"], "sin": io["sin"], "mask": io["mask"], **{f"{a}{j}": hist[(c, a, j)] for a in "kv" for j in range(NL)}}, outs)); x = y
            self.body[T] = B.Plan(bind); lg = None
            if T in hf:
                lg = [hf[T].buffer("output", f"l{i}") for i in range(HP)]; bind = bind + [hf[T].bind({"x": x}, {f"l{i}": b for i, b in enumerate(lg)})]
            self.plans[T] = B.Plan(bind)
            self.bufs[T] = {"io": {k: v.np for k, v in io.items()}, "y": x.np, "new": {k: v.np for k, v in new.items()}, "lg": [b.np for b in lg] if lg else None}
            self._keep.append((io, new, lg, x))
        hx = hf[1].buffer("input", "x"); hl = [hf[1].buffer("output", f"l{i}") for i in range(HP)]
        self.hplan = B.Plan([hf[1].bind({"x": hx}, {f"l{i}": b for i, b in enumerate(hl)})]); self.hx, self.hl = hx.np, [b.np for b in hl]; self._keep.append((hx, hl))
        self.rows = 0   # rows computed (sum of entry sizes), for the report

    def step(self, T, rows, start, n, head=True):
        """Run rows (n <= T) at positions start..; append their n new KV rows to the host-owned history."""
        b = self.bufs[T]; io = b["io"]; CAP = self.CAP
        io["x"][...] = 0; io["x"][0, :, 0, :n] = rows.T
        a = np.outer(np.arange(start, start + T), INV); a = np.concatenate([a, a], -1); io["cos"][...] = np.cos(a); io["sin"][...] = np.sin(a)
        m = io["mask"]; m[...] = NEG; m[:, :start] = 0
        for t in range(T): m[t, CAP:CAP + t + 1] = 0
        (self.plans if head else self.body)[T].run(); self.rows += T
        w = min(n, CAP - start)
        for k, h in self.H.items(): h[:, start:start + w] = b["new"][k][:, :w]
        return b

    @staticmethod
    def amax(parts, t):
        v = [p[0, :, 0, t] for p in parts]; i = int(np.argmax([x.max() for x in v])); return i * v[0].shape[0] + int(np.argmax(v[i]))

    def fit(self, n, pool):
        return next((t for t in pool if t >= n), pool[-1])

    def prefill(self, emb, start):
        N = emb.shape[0]; TP = self.TP; calls = 0
        for s0 in range(start, N, TP):
            n = min(TP, N - s0); T = self.fit(n, self.TS); b = self.step(T, emb[s0:s0 + n], s0, n, head=False); calls += 1
        return b["y"][..., n - 1:n], calls

    def generate(self, emb, E, eos, max_new, guess=(), start=0, pre=None):
        """pre: a decoder of the same package that does the prefill (this one may lack p64); its prompt KV rows are copied over."""
        N = emb.shape[0]; calls = 0; self.rows = 0; t0 = time.perf_counter()
        if pre is None or pre is self:
            y, calls = self.prefill(emb, start)
        else:
            pre.rows = 0; y, calls = pre.prefill(emb, start); self.rows = pre.rows
            for k, h in self.H.items(): h[:, :N] = pre.H[k][:, :N]
        self.hx[...] = y; self.hplan.run(); nxt = self.amax(self.hl, 0)
        self.pre_ms, self.pre_calls = (time.perf_counter() - t0) * 1000, calls; t1 = time.perf_counter()
        out, D = [], Draft(guess); limit = min(max_new, self.CAP - N - self.VT[-1])
        while nxt not in eos and len(out) < limit:
            out.append(nxt); k = len(out); p = N + k - 1
            prop = D.propose(out, min(self.VT[-1] - 1, limit - k))
            T = self.fit(1 + len(prop), self.VT)
            b = self.step(T, E[[nxt] + prop], p, 1 + len(prop)); calls += 1
            i, nxt = 0, self.amax(b["lg"], 0)
            while i < len(prop) and nxt == prop[i] and nxt not in eos:
                out.append(nxt); i += 1; nxt = self.amax(b["lg"], i)
        self.hit_limit = nxt not in eos and len(out) >= limit and limit < max_new
        self.dec_ms, self.dec_calls = (time.perf_counter() - t1) * 1000, calls - self.pre_calls
        return out, calls


WINDOWS = (4, 8, 12, 20, 30)   # enc_win: one function per window in seconds (train/distill_enc.py, export/enc_multi.py)


class OneEncoder:
    """Default on the ANE (ENC_ONE=0 holds all windows): like the {window: model} dict, but holds only the window in use; a switch drops the old model first, then
    loads the new one (inside that request's enc_ms). Same strategy as the iPhone app's ANE default."""
    def __init__(self, loaders): self.loaders, self.w, self.m, self.swaps = loaders, None, None, []
    def __iter__(self): return iter(self.loaders)
    def __getitem__(self, w):
        if w != self.w:
            old, self.m, self.w = self.w, None, None; t = time.perf_counter(); self.m = self.loaders[w](); self.w = w
            self.swaps.append((old, w, round((time.perf_counter() - t) * 1000, 1)))
        return self.m


def load_encoder(md, enc=None):
    """Returns {window seconds: model}. enc_win.mlmodelc (short-window, multifunction) if present, else enc.mlmodelc (30 s)."""
    p = enc or next((f"{md}/{n}" for n in ("enc_win.mlmodelc", "enc.mlmodelc", "enc.mlpackage") if os.path.exists(f"{md}/{n}")), None)
    if p is None: raise FileNotFoundError(f"no encoder in {md}")
    cu = ct.ComputeUnit.CPU_AND_GPU if os.environ.get("ENC_CU") == "gpu" else ct.ComputeUnit.CPU_AND_NE   # ENC_CU=gpu: hybrid experiment
    if os.path.basename(p.rstrip("/")).startswith("enc_win"):   # short windows (default 8,20: each loaded function wires its own weight copy on the ANE); the 30 s window stays on enc.mlmodelc (the original weights)
        wins = [int(w) for w in os.environ.get("ENC_WINS", "8,20").split(",")]
        load = {w: (lambda w=w: ct.models.CompiledMLModel(p, compute_units=cu, function_name=f"w{w}")) for w in wins}
        if 30 not in load: load[30] = lambda: ct.models.CompiledMLModel(f"{md}/enc.mlmodelc", compute_units=cu)
        return OneEncoder(load) if os.environ.get("ENC_ONE", "0" if os.environ.get("ENC_CU") == "gpu" else "1") == "1" else {w: f() for w, f in load.items()}
    if p.endswith(".mlmodelc"): return {30: ct.models.CompiledMLModel(p, compute_units=cu)}
    return {30: ct.models.MLModel(p, compute_units=cu)}


class AneMoss:
    def __init__(self, md, dec="cai_i8_shared", enc=None, vt=None, warm=True):
        """dec: one decoder dir or several separated by commas (different CAP); each request uses the smallest CAP that
        holds prompt + expected output, and is rerun on the next larger one if it runs out of rows."""
        self.tok = load_tokenizer(md); self.fe = WhisperFeatureExtractor.from_pretrained(md); self.P = Prompt(self.tok)
        self.enc = load_encoder(md, enc)
        self.decs, self.pre = [], None
        for d in dec.split(","):
            d = d if os.path.isabs(d) else f"{md}/{d}"; L = load_dir(d)
            if "ENTRIES" in L[0]:   # shared-weight package: every CAP decodes, the one holding the largest entry prefills
                ds = [Decoder(d, vt, c, L) for c in sorted({c for _, _, c in L[0]["ENTRIES"]})]
                self.decs += ds; self.pre = max(ds, key=lambda x: (x.TP, x.CAP))
            else: self.decs.append(Decoder(d, vt, loaded=L))
        self.decs.sort(key=lambda x: x.CAP); self.dec = self.decs[-1]
        D = json.load(open(f"{md}/config.json"))["text_config"]["hidden_size"]
        self.E = np.memmap(f"{md}/embed.f16", np.float16, "r").reshape(-1, D)
        self.reuse, self.prev, self.enc_cache, self.enc_hits = True, None, {}, 0
        if warm:
            self.transcribe(np.zeros(16000, np.float32)); self.transcribe(np.zeros(16000, np.float32), draft="[0.00][S01]你好[1.00]")
            self.prev, self.enc_cache = None, {}

    def encode(self, audio):
        mel, lens = mel_chunks(self.fe, audio); rows = []
        for i, l in enumerate(lens):
            x = np.ascontiguousarray(mel[i:i + 1], dtype=np.float16); hit = self.enc_cache.get(i)
            if self.reuse and l == 375 and hit is not None and np.array_equal(hit[0], x):   # a finished 30 s chunk
                rows.append(hit[1]); self.enc_hits += 1; continue
            W = next(w for w in sorted(self.enc) if w * 12.5 >= l)   # smallest window that holds this chunk's audio rows
            xw = x if W == 30 else np.ascontiguousarray(x[:, :, :100 * W])
            o = self.enc[W].predict({"mel": xw})["emb"].reshape(-1, self.E.shape[1])[:l].copy(); rows.append(o)
            if l == 375: self.enc_cache[i] = (x, o)
        return np.concatenate(rows, 0)

    def transcribe(self, audio, draft="", max_tokens=1024, prompt=None):
        t0 = time.perf_counter(); self.enc_hits = 0; n_sw = len(getattr(self.enc, "swaps", ())); af = self.encode(np.asarray(audio, np.float32)); t1 = time.perf_counter()
        ids = self.P.ids(af.shape[0], **({"prompt": prompt} if prompt else {})); emb = self.E[ids].copy()
        emb[np.where(ids == self.P.audio_id)[0]] = af
        guess = list(draft) if not isinstance(draft, str) else (self.tok.encode(draft, add_special_tokens=False) if draft else [])   # token ids preferred: "]" "[S" re-encodes as "][" "S"
        secs = len(audio) / 16000; need = len(ids) + max(len(guess) + 24, int(8 * secs) + 32)   # ~5-7 output tokens per second of speech
        calls = rows = 0; pre_ms = dec_ms = pre_calls = dec_calls = 0
        for dec in [d for d in self.decs if d.CAP >= need or d is self.decs[-1]]:
            if len(ids) + 16 > dec.CAP:
                if dec is self.decs[-1]: raise ValueError(f"prompt {len(ids)} rows > CAP {dec.CAP}")
                continue
            start = 0     # prompt rows identical to the previous call's on this decoder: their KV is still in its history buffers
            pdec = self.pre or dec   # with a shared-weight package the prompt KV lives in the prefill decoder's buffers
            if self.reuse and self.prev is not None and self.prev[0] is pdec:
                pe = self.prev[1]; m = min(len(pe), len(emb) - 1); eq = np.all(pe[:m] == emb[:m], axis=1)
                start = m if eq.all() else int(np.argmin(eq))
            self.prev = (pdec, emb)
            out, c = dec.generate(emb, self.E, self.P.eos, max_tokens, guess, start, self.pre); calls += c; rows += dec.rows
            pre_ms += dec.pre_ms; dec_ms += dec.dec_ms; pre_calls += dec.pre_calls; dec_calls += dec.dec_calls
            if not dec.hit_limit or dec is self.decs[-1]: break
        self.dec = dec
        t2 = time.perf_counter()
        return {"text": self.tok.decode(out, skip_special_tokens=True), "ids": out, "enc_ms": round((t1 - t0) * 1000, 1), "enc_hits": self.enc_hits,
                "ms": round((t2 - t0) * 1000, 1), "prompt_tok": int(len(ids)), "gen_tok": len(out), "calls": calls, "rows": rows, "reused_rows": start, "cap": dec.CAP,
                "pre_ms": round(pre_ms, 1), "dec_ms": round(dec_ms, 1), "pre_calls": pre_calls, "dec_calls": dec_calls, "swaps": list(getattr(self.enc, "swaps", ()))[n_sw:]}


if __name__ == "__main__":
    import argparse; from moss_common import SR; from transformers.audio_utils import load_audio
    ap = argparse.ArgumentParser(); ap.add_argument("md"); ap.add_argument("files", nargs="+"); ap.add_argument("--dec", default="cai_i8_shared"); a = ap.parse_args()
    m = AneMoss(a.md, a.dec)
    for f in a.files:
        r = m.transcribe(load_audio(f, sampling_rate=SR).astype(np.float32)); r.pop("ids"); print(os.path.basename(f), json.dumps(r, ensure_ascii=False), flush=True)
