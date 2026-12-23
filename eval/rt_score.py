"""Scores for a multi-speaker recording: DER (10 ms frames, no collar, best one-to-one speaker map), number of
speakers, turns with the right speaker (a returning speaker must get their old label back), WER of the running text."""
import json, re, unicodedata, sys, numpy as np
from scipy.optimize import linear_sum_assignment
def truth(p):
    d = json.load(open(p)); u = d["utterances"] if isinstance(d, dict) else d
    return [(x.get("actorId", x.get("speaker")), x["startMs"] / 1000 if "startMs" in x else x["start"], x["endMs"] / 1000 if "endMs" in x else x["end"], x.get("text", "")) for x in u]
def words(t):
    t = unicodedata.normalize("NFKC", t).lower().replace("’", "'"); t = re.sub(r"[^\w']+", " ", t.replace("-", " "))
    return [w for x in t.split() for w in (re.findall(r"[぀-ヿ一-鿿가-힣]|[^぀-ヿ一-鿿가-힣]+", x))]
def lev(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1): p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]
def score(T, segs):
    """T from truth(); segs [(start, speaker, text, end)]"""
    A = list(dict.fromkeys(t[0] for t in T)); B = list(dict.fromkeys(s[1] for s in segs)); n = int(max([t[2] for t in T] + [s[3] for s in segs]) * 100) + 2
    R = np.zeros((n, len(A)), bool); H = np.zeros((n, max(len(B), 1)), bool)
    for a, s, e, _ in T: R[int(s * 100):int(e * 100), A.index(a)] = 1
    for s, b, _, e in segs: H[int(s * 100):int(e * 100), B.index(b)] = 1
    O = R.T.astype(int) @ H.astype(int); i, j = linear_sum_assignment(-O); m = dict(zip(i, j)); r, p = R.sum(1), H.sum(1); tot = r.sum()
    miss, fa = np.maximum(r - p, 0).sum(), np.maximum(p - r, 0).sum(); conf = np.minimum(r, p).sum() - O[i, j].sum()
    seen, first, back = set(), [0, 0], [0, 0]
    for a, s, e, _ in T:
        h = H[int(s * 100):int(e * 100)].sum(0); ok = m.get(A.index(a)) == int(h.argmax()) and h.max() > 0; c = back if a in seen else first; c[0] += ok; c[1] += 1; seen.add(a)
    ref = words(" ".join(t[3] for t in T)); hyp = words(" ".join(s[2] for s in sorted(segs)))
    return dict(speakers=f"{len(B)}/{len(A)}", DER=round(100 * (miss + fa + conf) / tot, 1), miss=round(100 * miss / tot, 1), false=round(100 * fa / tot, 1), confused=round(100 * conf / tot, 1),
                first_turns=f"{first[0]}/{first[1]}", return_turns=f"{back[0]}/{back[1]}", WER=round(100 * lev(ref, hyp) / max(len(ref), 1), 1), words=len(ref))
