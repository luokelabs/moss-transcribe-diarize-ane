"""Merge per-window encoder packages into one multifunction package (functions w4, w8, ...; weights stored once when
they are identical, as they are for windows built from the same weights and SmoothQuant scales).

    export/enc_multi.py <out .mlpackage> 4=work/enc_w4.mlpackage 8=... 30=...
"""
import sys, coremltools as ct
out, items = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
d = ct.utils.MultiFunctionDescriptor()
for w, p in items: d.add_function(p, src_function_name="main", target_function_name=f"w{w}")
d.default_function_name = f"w{max(int(w) for w, _ in items)}"
ct.utils.save_multifunction(d, out); print("saved", out, [f"w{w}" for w, _ in items])
