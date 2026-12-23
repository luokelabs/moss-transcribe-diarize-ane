"""Whisper encoder + adaptor for the MLX Swift runtime: the original weights ("full.", 30 s) and the distilled short windows
("win.", 8 / 20 s) in one file, linear layers 8-bit group 64, the rest fp16. encoder_mlx.py <distilled.safetensors> <out.safetensors> [check dir]"""
import sys, json, numpy as np; sys.path.insert(0, ".")
import mlx.core as mx, mlx.nn as nn, gpu_mlx as G
from mlx.utils import tree_flatten
cfg = json.load(open("models/src/config.json")); o = object.__new__(G.GpuMoss); out = {}; nets = {}
for name, f, g in (("full", "models/src/model-00000-of-00001.safetensors", nn.gelu), ("win", sys.argv[1], G.gelu_sig)):
    enc, ad = G.GpuMoss._encoder(o, mx.load(f), cfg["audio_config"], cfg, cfg["text_config"], g)
    for m in (enc, ad): nn.quantize(m, group_size=64, bits=8, class_predicate=lambda p, m: isinstance(m, nn.Linear))
    nets[name] = (enc, ad); out.update({f"{name}.enc.{k}": v for k, v in tree_flatten(enc.parameters())}); out.update({f"{name}.ad.{k}": v for k, v in tree_flatten(ad.parameters())})
print(cfg["adaptor_input_dim"], cfg["text_config"]["rms_norm_eps"], cfg["audio_config"]["encoder_attention_heads"], len(out), {str(v.dtype) for v in out.values()})
mx.save_safetensors(sys.argv[2], out)
