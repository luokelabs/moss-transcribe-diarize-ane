"""MOSS-Transcribe-Diarize: shared pieces with no torch (used by the ANE runtime, the GPU reference and the evals).

Prompt (the model's chat template, default diarization prompt):
    <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|audio_start|>{audio span}<|audio_end|>\n
    {PROMPT}<|im_end|>\n<|im_start|>assistant\n
The audio span is 12.5 tokens/s of <|audio_pad|> with the elapsed second written as digit tokens every 5 s
(processing_moss_transcribe_diarize._audio_span_ids). Audio is cut into 30 s chunks; each chunk is a padded
[80, 3000] log-mel for the Whisper encoder, of which the first ceil(samples / 1280) merged tokens are kept.
Output: [start][Sxx]text[end] segments.
"""
import os, re, numpy as np

PROMPT = ("请将音频转写为文本，每一段需以起始时间戳和说话人编号（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
          "并在段末标注结束时间戳，以清晰标明该段语音范围。")
SR, CHUNK = 16000, 480000
TOK_PER_S, MARK_EVERY = 12.5, 5   # processor_config.json
SEG = re.compile(r"\[(\d+(?:\.\d+)?)\]\[(S\d+)\](.*?)\[(\d+(?:\.\d+)?)\]", re.S)


def token_len(n):  # samples of one chunk -> merged audio tokens (hop 160 x conv stride 2 x merge 4)
    return (int(n) - 1) // 1280 + 1


def mel_chunks(fe, audio):
    """float32 16 kHz mono -> (mel [n, 80, 3000] float32, token lengths per chunk)."""
    audio = np.asarray(audio, np.float32)
    chunks, lens = [], []
    for s in range(0, len(audio), CHUNK):
        c = audio[s:s + CHUNK]; lens.append(token_len(len(c)))
        chunks.append(np.pad(c, (0, CHUNK - len(c))))
    mel = fe(chunks, sampling_rate=SR, padding="max_length", return_tensors="np")["input_features"]
    return mel.astype(np.float32), lens


class Prompt:
    def __init__(self, tok):
        self.tok = tok
        self.audio_id = tok.convert_tokens_to_ids("<|audio_pad|>")
        self.digit = {d: tok.encode(d, add_special_tokens=False)[0] for d in "0123456789"}
        self.eos = {tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")}

    def span(self, n):
        per = int(TOK_PER_S * MARK_EVERY); out, used = [], 0
        for sec in range(MARK_EVERY, int(n / TOK_PER_S) + 1, MARK_EVERY):
            pos = (sec // MARK_EVERY) * per
            if pos - used > 0: out += [self.audio_id] * (pos - used); used = pos
            out += [self.digit[d] for d in str(sec)]
        return out + [self.audio_id] * (n - used)

    def ids(self, n_audio, prompt=PROMPT):
        pre = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        post = f"<|audio_end|>\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        e = lambda s: self.tok.encode(s, add_special_tokens=False)
        return np.array(e(pre) + self.span(n_audio) + e(post), np.int64)


def segments(text):
    return [(float(a), s, t.strip(), float(b)) for a, s, t, b in SEG.findall(text)]


def plain(text):
    """Transcript without timestamps / speaker tags (for CER against a plain reference)."""
    segs = segments(text)
    if segs: return "".join(t for _, _, t, _ in segs)
    return re.sub(r"\[[^\]]*\]", "", text)


def load_tokenizer(md):
    """The tokenizer without AutoConfig (the model's custom config class needs trust_remote_code and torch)."""
    from transformers import PreTrainedTokenizerFast
    return PreTrainedTokenizerFast(tokenizer_file=f"{md}/tokenizer.json", **{k: v for k, v in __import__("json").load(open(f"{md}/tokenizer_config.json")).items()
                                   if k in ("eos_token", "pad_token", "unk_token", "bos_token")})


class Draft:
    """Draft tokens (the previous output) proposed for verification, re-aligned after a mismatch. Streaming re-runs differ
    from the previous output in small places (a timestamp digit, an inserted comma); a strict prefix match drops the whole
    rest of the draft at the first one. Here a mismatch first counts as a substitution (the draft pointer moves on by one);
    if the next token still does not match, the last 2 (then 1) output tokens are looked up near the pointer and the
    proposal continues after them. DRAFT_SYNC=0: strict prefix (the old behaviour). Same code for the GPU and ANE runtimes.
        d = Draft(guess); ... prop = d.propose(out, n)   (out: every token emitted so far)"""
    SYNC = os.environ.get("DRAFT_SYNC", "1") != "0"

    def __init__(self, guess):
        self.g, self.j, self.n, self.off = list(guess), 0, 0, False   # j: index in g expected next; n: tokens of out consumed

    def _sync(self, out):
        g, j = self.g, self.j
        for m in (2, 1):
            if len(out) < m: continue
            suf = out[-m:]
            hits = [i + m for i in range(max(0, j - 6), min(len(g) - m, j + 8) + 1) if g[i:i + m] == suf]
            if hits: return min(hits, key=lambda h: abs(h - j))
        return None

    def propose(self, out, n):
        g = self.g
        if not g or n <= 0 or self.off: self.n = len(out); return []
        for t in out[self.n:]:
            if self.j < len(g) and g[self.j] == t: self.j += 1; continue
            if not self.SYNC: self.off = True; self.n = len(out); return []
            self.j += 1                                   # substitution guess
            if not (self.j < len(g)): break
        self.n = len(out)
        if self.SYNC and out and not (0 < self.j <= len(g) and g[self.j - 1] == out[-1]):
            s = self._sync(out)
            if s is not None: self.j = s
            elif self.j - 1 < len(g) and out[-1] != g[self.j - 1]: pass   # keep the substitution guess
        return g[self.j:self.j + n]
