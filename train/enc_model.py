"""Whisper-medium encoder + 4x time merge + VQAdaptor (MOSS-Transcribe-Diarize audio front end) in torch, batched, for
any window: mel [B, 80, F] (F = 100 per second; F/2 frames after the convs, positions sliced), output [B, F/8, 1024].
Same math as export/encoder.py (the original runs F = 3000, i.e. a padded 30 s chunk). gelu="erf" is the original,
"sig" the ANE-friendly x * sigmoid(1.5958 (x + 0.044715 x^3)).
"""
import os, json, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file

PFX = ("model.whisper_encoder.", "model.vq_adaptor.")


def load_sd(md, override=None):
    sd = {}
    for f in sorted(os.listdir(md)):
        if f.endswith(".safetensors"): sd.update({k: v.float() for k, v in load_file(f"{md}/{f}").items() if k.startswith(PFX)})
    if override: sd.update({k: v.float() for k, v in load_file(override).items()})
    return sd


class Enc(nn.Module):
    def __init__(s, md, gelu="sig", override=None, ckpt=False):
        super().__init__()
        c = json.load(open(f"{md}/config.json")); ac = c["audio_config"]
        s.D, s.H, s.L, s.MS, s.eps_t = ac["d_model"], ac["encoder_attention_heads"], ac["encoder_layers"], c["audio_merge_size"], c["text_config"]["rms_norm_eps"]
        s.p = nn.ParameterDict({k.replace(".", "__"): nn.Parameter(v) for k, v in load_sd(md, override).items()})
        s.gelu, s.ckpt = gelu, ckpt

    def w(s, k): return s.p[k.replace(".", "__")]

    def g(s, x): return F.gelu(x) if s.gelu == "erf" else x * torch.sigmoid(1.5957691216057308 * (x + 0.044715 * x * x * x))

    def layer(s, x, i):
        p = f"model.whisper_encoder.layers.{i}."; w = s.w; B, T, D = x.shape; hd = D // s.H
        h = F.layer_norm(x, (D,), w(p + "self_attn_layer_norm.weight"), w(p + "self_attn_layer_norm.bias"))
        q = F.linear(h, w(p + "self_attn.q_proj.weight"), w(p + "self_attn.q_proj.bias"))
        k = F.linear(h, w(p + "self_attn.k_proj.weight"))
        v = F.linear(h, w(p + "self_attn.v_proj.weight"), w(p + "self_attn.v_proj.bias"))
        q, k, v = (t.view(B, T, s.H, hd).transpose(1, 2) for t in (q, k, v))
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D)
        x = x + F.linear(a, w(p + "self_attn.out_proj.weight"), w(p + "self_attn.out_proj.bias"))
        h = F.layer_norm(x, (D,), w(p + "final_layer_norm.weight"), w(p + "final_layer_norm.bias"))
        return x + F.linear(s.g(F.linear(h, w(p + "fc1.weight"), w(p + "fc1.bias"))), w(p + "fc2.weight"), w(p + "fc2.bias"))

    def forward(s, mel):
        e = "model.whisper_encoder."; w = s.w
        # conv2d with a 1 x 3 kernel (= conv1d): MPS conv1d segfaults on some no-grad calls (torch 2.11)
        c2 = lambda x, k, st: F.conv2d(x, w(e + k + ".weight")[:, :, None], w(e + k + ".bias"), stride=(1, st), padding=(0, 1))
        x = s.g(c2(mel[:, :, None], "conv1", 1)); x = s.g(c2(x, "conv2", 2))[:, :, 0]
        T = x.shape[-1]; x = x.transpose(1, 2) + w(e + "embed_positions.weight")[:T][None]
        for i in range(s.L):
            x = torch.utils.checkpoint.checkpoint(s.layer, x, i, use_reentrant=False) if s.ckpt and s.training else s.layer(x, i)
        x = F.layer_norm(x, (s.D,), w(e + "layer_norm.weight"), w(e + "layer_norm.bias"))
        x = x.reshape(x.shape[0], T // s.MS, s.D * s.MS)
        a = "model.vq_adaptor.layers."
        x = F.linear(F.silu(F.linear(x, w(a + "0.weight"), w(a + "0.bias"))), w(a + "2.weight"), w(a + "2.bias"))
        return F.layer_norm(x, (x.shape[-1],), w(a + "3.weight"), w(a + "3.bias"), s.eps_t)

    def state(s):   # original key names, for export/encoder.py ENC_W=...
        return {k.replace("__", "."): v.detach().to("cpu", torch.float32).contiguous() for k, v in s.p.items()}
