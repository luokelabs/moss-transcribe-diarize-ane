"""Reference: the original model in transformers (fp32, CPU or MPS), greedy.

    ref/ref_torch.py <model dir> <out.jsonl> <wav/flac>... [--device cpu|mps] [--dump DIR]

Checks moss_common.Prompt against the model's own processor, writes text + token ids per file.
--dump saves mel / encoder output / adaptor output of the first file (for export checks).
"""
import sys, os, json, time, argparse, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from moss_common import Prompt, mel_chunks, segments, SR
from transformers import AutoModelForCausalLM, AutoProcessor
from transformers.audio_utils import load_audio

ap = argparse.ArgumentParser(); ap.add_argument("md"); ap.add_argument("out"); ap.add_argument("files", nargs="+")
ap.add_argument("--device", default="cpu"); ap.add_argument("--dump"); ap.add_argument("--max_new", type=int, default=1024); a = ap.parse_args()
dev = torch.device(a.device)
model = AutoModelForCausalLM.from_pretrained(a.md, trust_remote_code=True, dtype=torch.float32).to(dev).eval()
proc = AutoProcessor.from_pretrained(a.md, trust_remote_code=True)
P = Prompt(proc.tokenizer); fo = open(a.out, "w")
for i, f in enumerate(a.files):
    audio = load_audio(f, sampling_rate=SR).astype(np.float32)
    msgs = [{"role": "user", "content": [{"type": "audio", "audio": f}, {"type": "text", "text": __import__("moss_common").PROMPT}]}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=text, audio=[audio], return_tensors="pt")
    mel, lens = mel_chunks(proc.feature_extractor, audio)
    mine = P.ids(sum(lens))
    assert np.array_equal(mine, inp["input_ids"][0].numpy()), "prompt mismatch"
    assert np.allclose(mel, inp["input_features"].numpy(), atol=1e-5), "mel mismatch"
    inp = {k: v.to(dev) for k, v in inp.items()}
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False)
    ms = (time.perf_counter() - t0) * 1000
    gen = out[0, inp["input_ids"].shape[1]:].tolist()
    gen = [t for t in gen if t not in P.eos]
    txt = proc.tokenizer.decode(gen, skip_special_tokens=True)
    rec = {"file": os.path.basename(f), "secs": round(len(audio) / SR, 2), "prompt_tok": len(mine), "gen_tok": len(gen), "ms": round(ms), "text": txt, "ids": gen}
    print(json.dumps({k: v for k, v in rec.items() if k != "ids"}, ensure_ascii=False), flush=True)
    fo.write(json.dumps(rec, ensure_ascii=False) + "\n"); fo.flush()
    if a.dump and i == 0:
        os.makedirs(a.dump, exist_ok=True)
        with torch.no_grad():
            wf = model.model.whisper_encoder(torch.from_numpy(mel).to(dev)).last_hidden_state
            ad = model.model.get_audio_features(torch.from_numpy(mel).to(dev), torch.tensor(lens, device=dev))[0][0]
        np.save(f"{a.dump}/mel.npy", mel); np.save(f"{a.dump}/whisper.npy", wf.cpu().numpy()); np.save(f"{a.dump}/adapted.npy", ad.cpu().numpy())
        np.save(f"{a.dump}/prompt.npy", mine); json.dump({"lens": lens, "file": f}, open(f"{a.dump}/meta.json", "w"))
