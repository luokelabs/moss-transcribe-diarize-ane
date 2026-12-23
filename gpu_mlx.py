"""GPU baseline: MOSS-Transcribe-Diarize on MLX. Whisper encoder + adaptor in fp16, Qwen3 decoder (mlx_lm) with 8-bit
weights (group 64; QBITS=0 keeps fp16), greedy, with the same previous-draft verification as the ANE runtime (up to
VERIFY tokens per forward; rejected rows are trimmed from the KV cache).

    from gpu_mlx import GpuMoss; m = GpuMoss("models/src"); m.transcribe(pcm, draft=prev)["text"]
"""
import os, sys, json, time, numpy as np
import mlx.core as mx, mlx.nn as nn
from mlx_lm.models import qwen3
from mlx_lm.models.cache import make_prompt_cache
from transformers import WhisperFeatureExtractor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moss_common import Prompt, Draft, mel_chunks, load_tokenizer

VERIFY = int(os.environ.get("VERIFY", 64))   # same widest verify as the ANE runtime (v1/v8/p64)


def gelu_sig(x): return x * mx.sigmoid(1.5957691216057308 * (x + 0.044715 * x * x * x))   # the distilled windows' GELU


class Whisper(nn.Module):
    def __init__(s, D, H, FF, L, NM, gelu=nn.gelu):
        super().__init__(); s.H = H; s.g = gelu
        s.conv1 = nn.Conv1d(NM, D, 3, padding=1); s.conv2 = nn.Conv1d(D, D, 3, stride=2, padding=1)
        s.embed_positions = mx.zeros((1500, D)); s.layer_norm = nn.LayerNorm(D)
        s.layers = [dict(self_attn_layer_norm=nn.LayerNorm(D), final_layer_norm=nn.LayerNorm(D), q_proj=nn.Linear(D, D), k_proj=nn.Linear(D, D, bias=False),
                         v_proj=nn.Linear(D, D), out_proj=nn.Linear(D, D), fc1=nn.Linear(D, FF), fc2=nn.Linear(FF, D)) for _ in range(L)]

    def __call__(s, mel):                     # mel [B, 3000, 80] (channels last)
        x = s.g(s.conv1(mel)); x = s.g(s.conv2(x)); x = x + s.embed_positions[: x.shape[1]]
        B, T, D = x.shape; hd = D // s.H
        for l in s.layers:
            h = l["self_attn_layer_norm"](x)
            q, k, v = (t.reshape(B, T, s.H, hd).transpose(0, 2, 1, 3) for t in (l["q_proj"](h), l["k_proj"](h), l["v_proj"](h)))
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5).transpose(0, 2, 1, 3).reshape(B, T, D)
            x = x + l["out_proj"](a); x = x + l["fc2"](s.g(l["fc1"](l["final_layer_norm"](x))))
        return s.layer_norm(x)


class Adaptor(nn.Module):
    def __init__(s, i, d, eps):
        super().__init__(); s.l0 = nn.Linear(i, d); s.l2 = nn.Linear(d, d); s.l3 = nn.LayerNorm(d, eps=eps)

    def __call__(s, x): return s.l3(s.l2(nn.silu(s.l0(x))))


class GpuMoss:
    def __init__(self, md, cache_mb=512, warm=True):
        mx.set_cache_limit(cache_mb * 2**20)
        cfg = json.load(open(f"{md}/config.json")); ac, tc = cfg["audio_config"], cfg["text_config"]; self.MS = cfg["audio_merge_size"]
        W = {}
        for f in sorted(os.listdir(md)):
            if f.endswith(".safetensors"): W.update(mx.load(f"{md}/{f}"))
        self.enc, self.ad = self._encoder(W, ac, cfg, tc)
        # Short windows (train/distill_enc.py): ENC_W=<distilled safetensors> -> encoder + adaptor with those weights, used for
        # chunks that fit a window in ENC_WINS (default 8,20) on the first 100*W mel frames; 30 s chunks keep the original.
        self.wins, self.enc_w = [], None
        if os.environ.get("ENC_W"):
            self.wins = sorted(int(w) for w in os.environ.get("ENC_WINS", "8,20").split(","))
            self.enc_w = self._encoder(mx.load(os.environ["ENC_W"]), ac, cfg, tc, gelu_sig)
        self.lm = qwen3.Model(qwen3.ModelArgs(model_type="qwen3", **{k: tc[k] for k in ("hidden_size", "num_hidden_layers", "intermediate_size", "num_attention_heads",
                              "rms_norm_eps", "vocab_size", "num_key_value_heads", "max_position_embeddings", "head_dim", "tie_word_embeddings", "rope_theta")}))
        self.lm.load_weights([("model." + k[len("model.language_model."):], v.astype(mx.float16)) for k, v in W.items() if k.startswith("model.language_model.")], strict=True)
        qb = int(os.environ.get("QBITS", 8))
        if qb: nn.quantize(self.lm, group_size=64, bits=qb)
        mx.eval(self.lm.parameters()); del W
        self.tok = load_tokenizer(md); self.fe = WhisperFeatureExtractor.from_pretrained(md); self.P = Prompt(self.tok)
        if warm:
            self.transcribe(np.zeros(16000, np.float32)); self.transcribe(np.zeros(16000, np.float32), draft="[0.00][S01]你好[1.00]")

    def _encoder(self, W, ac, cfg, tc, gelu=nn.gelu):
        enc = Whisper(ac["d_model"], ac["encoder_attention_heads"], ac["encoder_ffn_dim"], ac["encoder_layers"], ac["num_mel_bins"], gelu)
        ew = []
        for k, v in W.items():
            if not k.startswith("model.whisper_encoder."): continue
            k = k[len("model.whisper_encoder."):]
            if k.startswith("conv") and k.endswith("weight"): v = v.transpose(0, 2, 1)      # torch [O, I, K] -> mlx [O, K, I]
            k = k.replace("self_attn.", "").replace("embed_positions.weight", "embed_positions")
            ew.append((k, v.astype(mx.float16)))
        enc.load_weights(ew, strict=True)
        ad = Adaptor(cfg["adaptor_input_dim"], tc["hidden_size"], tc["rms_norm_eps"])
        ad.load_weights([(k[len("model.vq_adaptor.layers."):].replace("0.", "l0.", 1).replace("2.", "l2.", 1).replace("3.", "l3.", 1), v.astype(mx.float16))
                         for k, v in W.items() if k.startswith("model.vq_adaptor.")], strict=True)
        mx.eval(enc.parameters(), ad.parameters())
        return enc, ad

    def audio_rows(self, audio):
        mel, lens = mel_chunks(self.fe, audio)
        rows = []
        for i, l in enumerate(lens):
            W = next((w for w in self.wins if w * 12.5 >= l), 30)   # smallest window that holds this chunk's audio rows (as moss_ane)
            enc, ad = self.enc_w if W < 30 else (self.enc, self.ad)
            x = enc(mx.array(mel[i:i + 1, :, : 100 * W].transpose(0, 2, 1)).astype(mx.float16))   # [1, 50 W, D]
            _, T, D = x.shape; rows.append(ad(x.reshape(1, T // self.MS, D * self.MS))[0, :l])
        return mx.concatenate(rows, 0), lens
        return mx.concatenate([x[i, :l] for i, l in enumerate(lens)], 0), lens

    def transcribe(self, audio, draft="", max_tokens=1024, prompt=None):
        t0 = time.perf_counter()
        af, lens = self.audio_rows(np.asarray(audio, np.float32))
        ids = self.P.ids(sum(lens), **({"prompt": prompt} if prompt else {}))
        pos = np.where(ids == self.P.audio_id)[0]
        emb = self.lm.model.embed_tokens(mx.array(ids))
        emb[mx.array(pos)] = af.astype(emb.dtype); mx.eval(emb); t1 = time.perf_counter()
        cache = make_prompt_cache(self.lm)
        nxt = int(mx.argmax(self.lm(mx.array(ids)[None], cache=cache, input_embeddings=emb[None])[0, -1], -1).item()); t2 = time.perf_counter()
        guess = list(draft) if not isinstance(draft, str) else (self.tok.encode(draft, add_special_tokens=False) if draft else [])   # token ids preferred: "]" "[S" re-encodes as "][" "S"
        out, calls = [], 1; eos = self.P.eos; D = Draft(guess)
        while nxt not in eos and len(out) < max_tokens:
            out.append(nxt); k = len(out)
            prop = D.propose(out, VERIFY - 1)
            am = np.array(mx.argmax(self.lm(mx.array([[nxt] + prop]), cache=cache)[0], -1)).tolist(); calls += 1
            i = 0; nxt = am[0]
            while i < len(prop) and nxt == prop[i] and nxt not in eos: out.append(nxt); i += 1; nxt = am[i]
            if len(prop) - i:
                for c in cache: c.trim(len(prop) - i)
        return {"text": self.tok.decode(out, skip_special_tokens=True), "ids": out, "enc_ms": round((t1 - t0) * 1000, 1),
                "ms": round((time.perf_counter() - t0) * 1000, 1), "prompt_tok": int(len(ids)), "gen_tok": len(out), "calls": calls,
                "pre_ms": round((t2 - t1) * 1000, 1), "dec_ms": round((time.perf_counter() - t2) * 1000, 1), "pre_calls": 1, "dec_calls": calls - 1}


if __name__ == "__main__":
    from transformers.audio_utils import load_audio
    m = GpuMoss(sys.argv[1])
    for f in sys.argv[2:]:
        r = m.transcribe(load_audio(f, sampling_rate=16000)); r.pop("ids"); print(os.path.basename(f), json.dumps(r, ensure_ascii=False), flush=True)
