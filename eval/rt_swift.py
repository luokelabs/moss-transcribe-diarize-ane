"""Scores mossbench output: rt_swift.py <truth.json> <out.json> [max seconds]. Also how steady the live labels are."""
import sys, json; sys.path.insert(0, __file__.rsplit("/", 1)[0]); from rt_score import *
T = truth(sys.argv[1]); J = json.load(open(sys.argv[2])); lim = float(sys.argv[3]) if len(sys.argv) > 3 else 1e9; T = [t for t in T if t[2] <= lim]
S = [(s["start"], s["person"], s["text"], min(s["end"], lim)) for s in J["segments"] if s["start"] < lim]; print(score(T, S)); L = J["log"]
end = {round(s[0], 0): s[1] for s in S}; wrong = tot = 0; lag = []
for t in T:
    mid = (t[1] + t[2]) / 2; f = [s[1] for s in S if s[0] <= mid <= s[3]]
    if not f: continue
    seen = [(r["t"], [s.get("person") for s in r["segments"] if s["start"] < t[2] and s["end"] > t[1] + .2]) for r in L if r["t"] >= t[1]]
    ok = next((a for a, p in seen if f[0] in p), None); lag.append(ok - t[1] if ok else 99)
    for a, p in seen: tot += 1; wrong += bool(p) and f[0] not in p and any(x is not None for x in p)
ms = sorted(r["ms"] for r in L); print(f"right person shown after median {np.median(lag):.1f} s max {max(lag):.1f} s of audio; updates showing somebody else for a turn {wrong}/{tot}; ms p50 {ms[len(ms)//2]:.0f} p90 {ms[len(ms)*9//10]:.0f} max {ms[-1]:.0f}; calls p90 {sorted(r['calls'] for r in L)[len(L)*9//10]}")
