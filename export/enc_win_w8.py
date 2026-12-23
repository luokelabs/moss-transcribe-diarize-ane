"""Short-window encoders with int8 weights (per channel, activations stay fp16), merged into one package (functions w8, w20).

    export/enc_win_w8.py <out .mlpackage> <data/dump> 8=work/encw8_s3000.mlpackage 20=work/encw20_s3000.mlpackage

Prints the error of each window against its fp16 package on the mel in the dump (CPU).
"""
import sys, os, json, shutil, numpy as np, coremltools as ct, coremltools.optimize.coreml as co
out, dump, items = sys.argv[1], sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]]
cfg = co.OptimizationConfig(global_config=co.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=100000))
d, tmp = ct.utils.MultiFunctionDescriptor(), []
for w, p in items:
    m = ct.models.MLModel(p, compute_units=ct.ComputeUnit.CPU_ONLY); x = {"mel": np.ascontiguousarray(np.load(f"{dump}/mel.npy")[:1, :, :100 * int(w)], dtype=np.float16)}
    ref = m.predict(x)["emb"].astype(np.float32); q = co.linear_quantize_weights(m, cfg); y = q.predict(x)["emb"].astype(np.float32)
    print(json.dumps({"window": w, "rel_err": round(float(np.linalg.norm(y - ref) / np.linalg.norm(ref)), 4), "cos": round(float((y * ref).sum() / np.linalg.norm(y) / np.linalg.norm(ref)), 5)}), flush=True)
    t = f"{out}.w{w}.mlpackage"; q.save(t); tmp.append(t); d.add_function(t, src_function_name="main", target_function_name=f"w{w}"); del m, q
d.default_function_name = f"w{items[-1][0]}"
ct.utils.save_multifunction(d, out)
for t in tmp: shutil.rmtree(t)
