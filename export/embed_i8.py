"""embed.f16 (raw fp16 table) -> embed.i8: int8 rows, then one fp32 scale per row (largest value of the row = 127).

    export/embed_i8.py <embed.f16> <out embed.i8> [width 1024]
"""
import sys, numpy as np
w = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
t = np.fromfile(sys.argv[1], np.float16).reshape(-1, w).astype(np.float32)
s = np.abs(t).max(1) / 127; s[s == 0] = 1; q = np.rint(t / s[:, None]).astype(np.int8)
with open(sys.argv[2], "wb") as f: f.write(q.tobytes()); f.write(s.astype("<f4").tobytes())
b = q * s[:, None]; n = np.linalg.norm(t, axis=1); e = np.linalg.norm(b - t, axis=1)[n > 0] / n[n > 0]
print(t.shape, "relative error per row: mean %.4f p99 %.4f max %.4f" % (e.mean(), np.percentile(e, 99), e.max()))
