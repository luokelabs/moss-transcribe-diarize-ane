"""Summarize eval/run_eval.py outputs.

    eval/summarize.py <run.jsonl>...   (two files: also how many outputs are identical, first differences)

Bench parts: accuracy = 1 - total errors / total characters (luoke-bench score_text), final / draft latency p50 / p90.
dialog: CER of the transcript without tags against the turns joined; cpCER (each reference speaker's text joined, hyp
speakers mapped to reference speakers by the permutation with the fewest errors, unmatched speakers count in full);
speaker-count accuracy; mean |start| error of segments when the segment count equals the turn count.
"""
import os, sys, json, itertools, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from paths import BENCH_VOICE; sys.path.insert(0, str(BENCH_VOICE))
import run_voice as RV
from moss_common import segments, plain

DLG = {d["id"]: d for d in map(json.loads, open(os.environ.get("DIALOG", f"{ROOT}/data/dialog") + "/dialogs.jsonl"))}
pct = lambda v, q: round(float(np.percentile(v, q))) if v else None


def err(ref, hyp):
    s = RV.score_text(ref, hyp); return s["errors"], s["n"]


def cp(d, hyp):
    ref = {}
    for t in d["turns"]: ref[t["spk"]] = ref.get(t["spk"], "") + t["text"]
    hs = {}
    for _, s, t, _ in segments(hyp): hs[s] = hs.get(s, "") + t
    R, H = list(ref), list(hs); n = sum(err(v, "")[1] for v in ref.values()); best = None
    k = max(len(R), len(H)); R2, H2 = R + [None] * (k - len(R)), H + [None] * (k - len(H))
    for perm in itertools.permutations(H2):
        e = sum(err(ref[r] if r else "", hs[h] if h else "")[0] for r, h in zip(R2, perm))
        best = e if best is None or e < best else best
    return best, n, len(H)


runs = {os.path.basename(f).rsplit(".", 1)[0]: [json.loads(l) for l in open(f)] for f in sys.argv[1:]}
for name, R in runs.items():
    for part in ("aishell", "cv", "ascend", "bench"):
        S = [r for r in R if r["part"] != "dialog" and part in ("bench", r["part"])]
        if not S: continue
        e, n = sum(r["errors"] for r in S), sum(r["n"] for r in S); fin = [r["final_ms"] for r in S]; dr = [x for r in S for x in r["draft_ms"]]
        print(json.dumps({"run": name, "part": part, "items": len(S), "char_acc": round(100 - 100 * e / n, 2), "final_p50": pct(fin, 50), "final_p90": pct(fin, 90),
                          "draft_p50": pct(dr, 50), "draft_p90": pct(dr, 90), "gen_tok": round(float(np.mean([r["gen_tok"] for r in S])), 1)}))
    S = [r for r in R if r["part"] == "dialog"]
    if S:
        E = N = CE = CN = ok = 0; ts = []
        for r in S:
            d = DLG[r["id"]]; e, n = err("".join(t["text"] for t in d["turns"]), plain(r["hyp_raw"])); E += e; N += n
            ce, cn, nh = cp(d, r["hyp_raw"]); CE += ce; CN += cn; ok += nh == d["n_spk"]
            sg = segments(r["hyp_raw"])
            if len(sg) == len(d["turns"]): ts += [abs(a - t["start"]) for (a, _, _, _), t in zip(sg, d["turns"])]
        fin = [r["final_ms"] for r in S]; dr = [x for r in S for x in r.get("draft_ms", [])]
        print(json.dumps({"run": name, "part": "dialog", "stream": all(r.get("stream", False) for r in S), "items": len(S), "cer": round(100 * E / N, 2), "cpcer": round(100 * CE / CN, 2),
                          "spk_count_acc": f"{ok}/{len(S)}", "start_mae_s": round(float(np.mean(ts)), 2) if ts else None, "seg_count_match": f"{sum(1 for r in S if len(segments(r['hyp_raw'])) == len(DLG[r['id']]['turns']))}/{len(S)}",
                          "final_p50": pct(fin, 50), "final_p90": pct(fin, 90), **({"draft_p50": pct(dr, 50), "draft_p90": pct(dr, 90)} if dr else {}),
                          "calls": round(float(np.mean([r["calls"] for r in S])), 1), "gen_tok": round(float(np.mean([r["gen_tok"] for r in S])), 1)}))
if len(runs) == 2:
    (a, A), (b, Bs) = runs.items(); m = {(r["part"], r["id"]): r for r in Bs}
    same = [(r, m[(r["part"], r["id"])]) for r in A if (r["part"], r["id"]) in m]
    for part in sorted({x["part"] for x, _ in same}):
        P = [(x, y) for x, y in same if x["part"] == part]
        print(json.dumps({"part": part, "compared": len(P), "same_raw": sum(x["hyp_raw"] == y["hyp_raw"] for x, y in P), "same_text": sum(plain(x["hyp_raw"]) == plain(y["hyp_raw"]) for x, y in P)}))
    for x, y in [(x, y) for x, y in same if plain(x["hyp_raw"]) != plain(y["hyp_raw"])][:10]:
        print(json.dumps({"id": x["part"] + "/" + x["id"], a: x["hyp_raw"], b: y["hyp_raw"]}, ensure_ascii=False))
