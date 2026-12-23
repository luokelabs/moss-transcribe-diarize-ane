"""W8A8 encoder: int8 activations (calibrated) + int8 per-channel weights on top of export/encoder.py's fp16 package.

    export/enc_a8.py <fp16 .mlpackage> <out .mlpackage> <source model dir> <wav/flac>... [--dump data/dump]

Calibration mels: the given recordings (30 s chunks, as the runtime builds them). Reports speed on the ANE and the error
against the original model's fp32 encoder + adaptor output in --dump (ref/ref_torch.py), next to the fp16 package's.
env W8=0: activations only. OPS (default linear,conv). CAL_GROUP: ops calibrated per pass (default 64; all at once ran out of memory on the 32 GB M6).
"""
import os, sys, json, time, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import coremltools as ct
from coremltools.optimize.coreml import OptimizationConfig, OpLinearQuantizerConfig, linear_quantize_weights, experimental
from transformers import WhisperFeatureExtractor
from moss_common import mel_chunks

ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("md"); ap.add_argument("files", nargs="+"); ap.add_argument("--dump", default="data/dump"); a = ap.parse_args()
from paths import BENCH_VOICE; sys.path.insert(0, str(BENCH_VOICE)); import common
fe = WhisperFeatureExtractor.from_pretrained(a.md); WIN = int(os.environ.get("WIN", 30))   # window of the source package (export/encoder.py WIN)
cal = []
for f in a.files:
    pcm = np.frombuffer(common.to_pcm(f), "<i2").astype(np.float32) / 32768
    mel, _ = mel_chunks(fe, pcm); cal += [{"mel": np.ascontiguousarray(m[None, :, :100 * WIN], dtype=np.float16)} for m in mel]
t0 = time.time(); m = ct.models.MLModel(a.src, compute_units=ct.ComputeUnit.CPU_ONLY)
acfg = experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric")
OPS = os.environ.get("OPS", "linear,conv").split(",")   # which op inputs get int8 (supported: conv, linear, add); "add" = the residual stream
# SKIP=fc2,ad: leave those linears' inputs fp16 (linear ops in program order: per layer q k v o fc1 fc2, then ad.0 ad.2)
SKIP = set(os.environ.get("SKIP", "").split(",")) - {""}
if SKIP:
    spec = m.get_spec().mlProgram; f = next(iter(spec.functions.values())); blk = next(iter(f.block_specializations.values()))
    lins = [op.outputs[0].name for op in blk.operations if op.type == "linear"]
    tags = [n for i in range(len(lins) // 6) for n in ("q", "k", "v", "o", "fc1", "fc2")]; tags += ["ad"] * (len(lins) - len(tags))
    qcfg = OptimizationConfig(global_config=None, op_name_configs={n: acfg for n, t in zip(lins, tags) if t not in SKIP})
    print(json.dumps({"linear": len(lins), "int8_inputs": len(qcfg.op_name_configs)}), flush=True)
else: qcfg = OptimizationConfig(global_config=None, op_type_configs={o: acfg for o in OPS})
m = experimental.linear_quantize_activations(m, qcfg, sample_data=cal,
                                             calibration_op_group_size=int(os.environ.get("CAL_GROUP", 64)))   # -1 (all ops at once) needs > 11 GB
if os.environ.get("W8", "1") == "1":
    m = linear_quantize_weights(m, OptimizationConfig(global_config=OpLinearQuantizerConfig(mode="linear_symmetric", granularity="per_channel")))
m.save(a.out); print(json.dumps({"saved": a.out, "calib": len(cal), "secs": round(time.time() - t0)}), flush=True)
mel = np.load(f"{a.dump}/mel.npy")[:1, :, :100 * WIN]; x = {"mel": np.ascontiguousarray(mel, dtype=np.float16)}
if WIN == 30: ref = np.load(f"{a.dump}/adapted.npy"); n = ref.shape[0]
else:   # shorter window: against the fp16 package on the same input
    ref = ct.models.MLModel(a.src, compute_units=ct.ComputeUnit.CPU_AND_NE).predict(x)["emb"][0].astype(np.float32); n = ref.shape[0]
for name, p in (("fp16", a.src), ("w8a8", a.out)):
    mm = ct.models.MLModel(p, compute_units=ct.ComputeUnit.CPU_AND_NE); y = mm.predict(x)["emb"][0, :n].astype(np.float32)
    for _ in range(3): mm.predict(x)
    ts = []
    for _ in range(10):
        t = time.perf_counter(); mm.predict(x); ts.append((time.perf_counter() - t) * 1000)
    print(name, json.dumps({"p50_ms": round(float(np.median(ts)), 1), "rel_err_vs_orig_fp32": round(float(np.linalg.norm(y - ref) / np.linalg.norm(ref)), 4),
                            "cos": round(float((y * ref).sum() / np.linalg.norm(y) / np.linalg.norm(ref)), 5)}), flush=True)
