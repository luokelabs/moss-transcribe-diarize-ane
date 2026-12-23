"""Synthetic multi-speaker test set from luoke-bench AISHELL items (no multi-speaker set in the bench).

    eval/make_dialog.py <bench voice dir> <out dir> [--n 24] [--max_s 28]

Each dialog: 2 or 3 AISHELL speakers taking turns (one utterance per turn, 0.5 s silence between turns), up to max_s
seconds. Writes <out>/d<k>.wav (16 kHz PCM16) and <out>/dialogs.jsonl with the reference turns
(speaker, text, start, end in seconds). Seeded, so the set is the same on every machine.
"""
import os, sys, json, wave, random, argparse, numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("voice"); ap.add_argument("out"); ap.add_argument("--n", type=int, default=24)
ap.add_argument("--max_s", type=float, default=28); a = ap.parse_args()
sys.path.insert(0, a.voice); import common
os.makedirs(a.out, exist_ok=True)
by = {}
for r in common.read_set("aishell"): by.setdefault(r["note"].split()[-1], []).append(r)
spk = sorted(by); rng = random.Random(20261218); GAP = np.zeros(8000, np.int16); fo = open(f"{a.out}/dialogs.jsonl", "w")
for k in range(a.n):
    who = rng.sample(spk, 2 if k % 3 else 3); pools = {s: rng.sample(by[s], len(by[s])) for s in who}
    pcm, turns, t, j = [], [], 0.0, 0
    while True:
        s = who[j % len(who)] if rng.random() < 0.8 or j == 0 else rng.choice(who); j += 1
        if not pools[s]: break
        r = pools[s].pop(); x = np.frombuffer(common.to_pcm(common.audio_path("aishell", r["id"])), "<i2")
        if t + len(x) / 16000 > a.max_s and turns: break
        if turns: pcm.append(GAP); t += 0.5
        turns.append({"spk": s, "text": r["ref"], "start": round(t, 2), "end": round(t + len(x) / 16000, 2), "id": r["id"]})
        pcm.append(x); t += len(x) / 16000
    y = np.concatenate(pcm)
    with wave.open(f"{a.out}/d{k:02d}.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(y.tobytes())
    fo.write(json.dumps({"id": f"d{k:02d}", "secs": round(len(y) / 16000, 2), "n_spk": len(set(x["spk"] for x in turns)), "turns": turns}, ensure_ascii=False) + "\n")
print(open(f"{a.out}/dialogs.jsonl").read()[:600])
