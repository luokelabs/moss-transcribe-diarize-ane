"""Evaluate one backend (ane | gpu) on the luoke-bench voice sets and the synthetic dialog set.

    eval/run_eval.py ane|gpu <out.jsonl> --model DIR [--parts aishell,cv,ascend,dialog] [--limit N] [--nodraft] [--dialog-offline] [--dec cai_i8_shared]

Bench parts (single speaker): streamed the way qwen3-asr-ane's stream_eval does it (1 s more audio per request, the
previous text as draft, then the final on the whole audio); scored with the bench's score_text on the transcript
without timestamps / speaker tags.
dialog (eval/make_dialog.py, 2-3 speakers, 22-28 s): streamed the same way (live meeting captions: every STEP s, default 1,
the whole audio so far with the previous output as draft; final on the whole dialog). --dialog-offline: one request, no
draft (the old protocol). Scored in eval/summarize.py (CER, cpCER, speaker count, timestamp error) on the final.
"""
import os, sys, json, time, argparse, subprocess, resource, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from paths import BENCH_VOICE as VOICE; sys.path.insert(0, str(VOICE))
import common, run_voice as RV
from moss_common import plain

ap = argparse.ArgumentParser(); ap.add_argument("backend", choices=("ane", "gpu")); ap.add_argument("out"); ap.add_argument("--model", required=True); ap.add_argument("--label")
ap.add_argument("--parts", default="aishell,cv,ascend,dialog"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--nodraft", action="store_true"); ap.add_argument("--dialog-offline", action="store_true")
ap.add_argument("--dec", default="cai_i8_shared"); ap.add_argument("--enc", default=None); ap.add_argument("--dialog", default=f"{ROOT}/data/dialog"); a = ap.parse_args()


def wired_mb():
    o = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    return round(next(int(l.split()[-1].rstrip(".")) for l in o.splitlines() if "wired down" in l) * 16384 / 2**20)


MEM = {"wired_before_mb": wired_mb()}; t = time.time()
if a.backend == "ane":
    from moss_ane import AneMoss
    vt = [int(x) for x in os.environ["VT"].split(",")] if os.environ.get("VT") else None
    asr = AneMoss(a.model, a.dec, enc=a.enc, vt=vt)
else:
    from gpu_mlx import GpuMoss
    asr = GpuMoss(a.model)
MEM.update(wired_after_load_mb=wired_mb(), load_s=round(time.time() - t, 1))
CACHE = f"{ROOT}/work/bench_pcm"; os.makedirs(CACHE, exist_ok=True); fo = open(a.out, "w")


def pcm_of(part, rid):
    p = f"{CACHE}/{part}_{rid}.npy"
    if not os.path.exists(p): np.save(p, np.frombuffer(common.to_pcm(common.audio_path(part, rid)), "<i2"))
    return np.load(p).astype(np.float32) / 32768.0


T_START = time.time(); N = 0; STEP = int(float(os.environ.get("STEP", 1)) * 16000)
for part in a.parts.split(","):
    if part == "dialog":
        for d in [json.loads(l) for l in open(f"{a.dialog}/dialogs.jsonl")][: a.limit or None]:
            pcm = np.frombuffer(common.wav_pcm(open(f"{a.dialog}/{d['id']}.wav", "rb").read()), "<i2").astype(np.float32) / 32768
            N += 1; prev = []; drafts = []; sw = []; steps = [] if a.dialog_offline else list(range(STEP, len(pcm), STEP))
            for end in steps + [len(pcm)]:
                res = asr.transcribe(pcm[:end], draft=[] if a.nodraft else prev); prev = res["ids"]; sw += [x + (res["enc_ms"],) for x in res.pop("swaps", [])]
                if end < len(pcm): drafts.append(res["ms"])
            fo.write(json.dumps({"part": part, "id": d["id"], "secs": d["secs"], "hyp_raw": res["text"], "final_ms": res["ms"], "draft_ms": drafts, "swaps": sw,
                                 "stream": not a.dialog_offline, **{k: v for k, v in res.items() if k not in ("text", "ms", "ids")}}, ensure_ascii=False) + "\n"); fo.flush()
        continue
    for r in common.read_set(part)[: a.limit or None]:
        pcm = pcm_of(part, r["id"]); n = len(pcm); prev = []; drafts = []; sw = []; N += 1
        for end in list(range(STEP, n, STEP)) + [n]:
            res = asr.transcribe(pcm[:end], draft=[] if a.nodraft else prev); prev = res["ids"]; sw += [x + (res["enc_ms"],) for x in res.pop("swaps", [])]   # previous output ids as the draft
            if end < n: drafts.append(res["ms"])
        hyp = plain(res["text"]); sc = RV.score_text(r["ref"], hyp)
        fo.write(json.dumps({"part": part, "id": r["id"], "secs": round(n / 16000, 2), "ref": r["ref"], "hyp": hyp, "hyp_raw": res["text"], **sc,
                             "final_ms": res["ms"], "draft_ms": drafts, "swaps": sw, **{k: v for k, v in res.items() if k not in ("text", "ms", "ids")}}, ensure_ascii=False) + "\n"); fo.flush()
fo.close()
MEM.update(wired_end_mb=wired_mb(), maxrss_mb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
print(json.dumps({"label": (a.label or a.backend) + "_" + a.parts, "start": T_START, "end": time.time(), "n": N, **MEM}), flush=True)
