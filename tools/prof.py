"""Profile the ANE runtime: encoder call, pure Plan.run per entry, and Decoder.step (with host work).

    tools/prof.py <model dir> [--dec cai_i8_shared] [--enc path]   (env FORGE_DIR)
Also prints the Core ML compute plan of the encoder: how many ops (and which kinds) are not on the ANE.
"""
import os, sys, time, json, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moss_ane import AneMoss
import coremltools as ct

ap = argparse.ArgumentParser(); ap.add_argument("md"); ap.add_argument("--dec", default="cai_i8_shared"); ap.add_argument("--enc"); ap.add_argument("--plan", action="store_true"); a = ap.parse_args()


def tm(f, n=20):
    for _ in range(3): f()
    ts = []
    for _ in range(n):
        t = time.perf_counter(); f(); ts.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(ts)), 2)


m = AneMoss(a.md, a.dec, enc=a.enc, warm=False)
x = {"mel": np.ascontiguousarray(np.random.randn(1, 80, 3000) * 0.3, dtype=np.float16)}
r = {"encoder_ms": tm(lambda: m.enc.predict(x), 10)}
d = m.dec; rows = np.random.randn(64, 1024).astype(np.float16) * 0.1
for T in d.TS:
    r[f"run_body_T{T}"] = tm(lambda: d.body[T].run())
    if T in d.VT: r[f"run_head_T{T}"] = tm(lambda: d.plans[T].run())
    r[f"step_T{T}_at600"] = tm(lambda: d.step(T, rows[:T], 600, T, head=T in d.VT))
r["head_only_v1"] = tm(lambda: d.hplan.run())
print(json.dumps(r), flush=True)
if a.plan:
    from coremltools.models.compute_plan import MLComputePlan
    from collections import Counter
    p = a.enc or f"{a.md}/enc.mlmodelc"
    plan = MLComputePlan.load_from_path(p, compute_units=ct.ComputeUnit.CPU_AND_NE)
    prog = plan.model_structure.program; fn = prog.functions["main"]; c, cost = Counter(), Counter()
    for op in fn.block.operations:
        u = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if u is None: continue
        dev = type(u.preferred_compute_device).__name__; c[(dev, op.operator_name)] += 1
        e = plan.get_estimated_cost_for_mlprogram_operation(op)
        if e: cost[dev] += e.weight
    print(json.dumps({"ops_by_device": {f"{k[0]}:{k[1]}": v for k, v in sorted(c.items()) if "Neural" not in k[0]}, "n_ane": sum(v for k, v in c.items() if "Neural" in k[0]),
                      "cost_share": {k: round(v, 3) for k, v in cost.items()}}), flush=True)
