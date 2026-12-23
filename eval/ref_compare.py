"""Turn ref/ref_torch.py output (original model, transformers fp32, offline greedy) into run_eval.py rows, then compare
each backend's final transcripts against it.

    eval/ref_compare.py <ref_torch.jsonl> <out ref.jsonl> <run.jsonl>...
Prints, per run and part: items whose transcript (no tags) / full output (with timestamps and speakers) equals the reference.
Then run eval/summarize.py on <out ref.jsonl> for the reference's own accuracy.
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from paths import BENCH_VOICE; sys.path.insert(0, str(BENCH_VOICE)); import common, run_voice as RV
from moss_common import plain

refs = {}
for p in ("aishell", "cv", "ascend"):
    for r in common.read_set(p): refs[r["id"]] = (p, r["ref"])
rows = []
for l in open(sys.argv[1]):
    r = json.loads(l); i = r["file"].rsplit(".", 1)[0]
    if i in refs:
        p, ref = refs[i]; hyp = plain(r["text"])
        rows.append({"part": p, "id": i, "secs": r["secs"], "ref": ref, "hyp": hyp, "hyp_raw": r["text"], **RV.score_text(ref, hyp), "final_ms": r["ms"], "draft_ms": [], "gen_tok": r["gen_tok"]})
    else:
        rows.append({"part": "dialog", "id": i, "secs": r["secs"], "hyp_raw": r["text"], "final_ms": r["ms"], "gen_tok": r["gen_tok"]})
with open(sys.argv[2], "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
R = {(r["part"], r["id"]): r for r in rows}
for run in sys.argv[3:]:
    S = [json.loads(l) for l in open(run)]
    for part in ("aishell", "cv", "ascend", "dialog"):
        P = [(x, R[(x["part"], x["id"])]) for x in S if x["part"] == part and (x["part"], x["id"]) in R]
        if P: print(json.dumps({"run": os.path.basename(run), "part": part, "items": len(P), "same_text_as_ref": sum(plain(x["hyp_raw"]) == plain(y["hyp_raw"]) for x, y in P),
                                "same_raw_as_ref": sum(x["hyp_raw"] == y["hyp_raw"] for x, y in P)}))
