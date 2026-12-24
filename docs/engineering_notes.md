# Engineering notes

## The model

| Part | What it is |
|---|---|
| Audio encoder | Whisper-medium encoder (24 layers, d 1024, 80 mel bins), always on 30 s of padded audio |
| Adaptor | 4 frames merged into one row (12.5 rows/s), linear 4096→1024, SiLU, linear, LayerNorm |
| Decoder | Qwen3-0.6B (28 layers, d 1024, tied vocabulary of 151,936) |
| Diarization | No separate module: the decoder writes `[start][S01]text[end]` |

Audio costs 12.5 prompt rows per second; prompt plus answer is about 27 tokens per second of dense talk.

## Encoder

1. **GELU.** The erf / tanh GELU of the ANE is about 4% off per op. `x · sigmoid(1.5957691 · (x + 0.044715 x³))` fixes it.
2. **Short windows need training.** The encoder has only ever seen 30 s inputs; cut short, its output is 24% (8 s) or 8.7% (20 s)
   off. `train/distill_enc.py` distils the same weights to run on 4 / 8 / 12 / 20 s (3000 steps, under 3 hours on the M6): 7.6% and
   6.2%. 30 s got worse (6.9%), so 30 s stays on the original weights.
3. **int8 activations need SmoothQuant.** Plain W8A8 destroys the encoder (cosine 0.76 or less). With SmoothQuant (alpha 0.5, folded into existing
   weights, no op added) and the fc2 and adaptor inputs left in fp16, accuracy is unchanged and the 30 s pass goes 157 → 143 ms.
4. **int8 weights alone are easy.** For the short windows, per-channel int8 weights with fp16 activations are 2.1% (8 s) and 1.9% (20 s) off
   the fp16 package; 599 → 299 MB (`export/enc_win_w8.py`).
5. **Every loaded function has its own copy of the weights on the ANE**, although the package stores them once. Holding only the
   window in use saves about 1 GB on the iPhone; a switch costs 40–70 ms on the M6 and 60–144 ms on the iPhone.
6. **The first load of each window compiles it**, over 10 s on the iPhone. Load every window once at the start, or the first
   20 s and 30 s requests hang in the middle of a meeting (10.6 and 14.7 s before, under 5 s after).

## Decoder

1. **The host owns the KV cache.** Each call reads the history and returns only its new rows. The cost of a call grows with the size of the
   history (7.4 ms per token at 1024 rows, 6.0 ms at 512), so one package has entries for several sizes and the smallest that fits is used.
2. **At most 7 entry points per chunk**; the 8th silently runs off the ANE. All entries share one copy of the weights.
3. **`down_proj` inputs are scaled by 1/128**, else int8 matmuls overflow fp16 on Qwen3's massive activations.
4. **Two chunks of 14 layers do not work** with three entries (`no procedureInfo entry`); four chunks of 7 do.
5. **The embedding table in int8**, one scale per row: 311 → 156 MB, 1.8% average error per row (`export/embed_i8.py`).

## Drafts

Live transcription hears the window again every second. The previous answer is the draft, and up to 63 tokens of it are
verified in one call; the output is the same as without a draft.

1. **Drafts must be token ids.** Re-tokenizing the text gives other tokens around `][S`, and the draft breaks at the 5th token.
2. **Timestamps move by 0.01 s between answers.** A strict comparison then loses the rest of the draft. `AlignedDraft` aligns
   the last output tokens with the draft by edit distance and goes on from there. Three more things broke it: the token before a time
   depends on the punctuation (`.[`, `?[`, `,[` are single tokens), two lines get joined into one, and the last digit of many times
   changes at once. So it first jumps to the nearest place in the draft with the words just written. A time that differs from the draft only in
   the last digit, or by one in the first decimal, counts as the same and keeps the draft's digit: on one recording the rewrite
   of item 4 took 34 calls instead of 82.
3. **Settled text is not written again.** What is more than 25 s old stays as it is; the whole window is written once more only before it is
   frozen. Final scores of 8 recordings were identical, and updates no longer get slower as the window grows.
4. **That last rewrite is spread over several updates.** It can take hundreds of calls. The window is kept as it is at that moment, and each
   update does some of it after the newest words are written, about 60 calls for both together, 90 when the decoder's memory fills up.
   What did not work: leaving it out (WER 4.9 → 18.8% on 8 languages), a call limit on every update (the newest words never got written), rewriting piece by piece while the window grows (WER 10.6 → 12.7%),
   starting 12 s earlier (10.3 → 16.6%), holding the newest words back until the rewrite is done (the screen stood still for 10 s).
5. **Lines go over the cut as they are.** They used to be written again in the new window. Without the speakers' earlier sentences in view MOSS
   then went on in the language of its first lines, Korean and Japanese in German for example, and that took up to 146 calls. Now lines that
   ended more than 6 s before the end of the old window stay as written there. A mistake in them stays as well.
6. **MOSS can change its mind** about many lines at once, for example Japanese into Latin letters (267 calls, 9 s, and worse text). If 80 calls
   do not get through the old lines, they stay as they were and only the newest words are written.
7. **Check the language of every finished line, alone.** With several languages in the window MOSS at times goes on in the wrong one or
   translates. Without its surroundings the same audio comes out right. The line's text is the draft, so a right one costs a few calls. The new
   text is taken only if the language is another one: alone, a line may have words of somebody who talked at the same time. The exceptions are
   lines spelled letter by letter, where MOSS lost the words, and lines with only dots. The answers are remembered by time, because the
   window is written again later; there the times of overlapping lines move by up to half a second.
   Lines written in Latin letters that look like Japanese or Korean are heard alone too. Several lines of one speaker may be heard together
   for that, but never with a line that already reads as a language: together, several languages can come out as one.
8. **MOSS can get stuck** and repeat a line or a phrase until its memory is full. `stuck` sees that and goes on with the last answer.
9. **Look at the lag too.** Neither the slowest update nor the final WER shows that the text on screen has stopped.
10. **Compare speeds at the same temperature.** The same call took 40 ms on a cool iPhone 15 Plus and 60 ms on a hot one. An old version measured
   hot against a new one measured cool looks like a big gain. Write down the time per call with every run.
11. **Show first, check later.** At the end the newest words are one normal update; the checks follow in a second one.
12. **Run every recording at several speeds.** The speed decides where the window is cut, and that alone moved the WER of one recording by 5 points
   and more.

## Who is who (`swift/Sources/MossKit/Voice.swift`)

MOSS often gives a returning speaker a new number, or two people the same one. A small voice model (WeSpeaker, 13 MB, on the CPU)
decides who a turn belongs to.

1. **Windows.** The audio cannot grow for ever (75 s on the ANE with 2048 rows, 120 s on the GPU): after that the finished
   part is frozen and MOSS starts afresh, with speaker numbers from S01 again.
2. **Hand over who is who at the cut.** The lines both windows hear carry the person over. With people talking across each other the voice alone
   gets it wrong, and one wrong turn spoils the voice print of the next person.
3. **No verdict on too little voice.** Somebody heard for less than 1.5 s without others talking has no reliable voice print yet, so
   "does not sound like them" does not split them into two people.

## Operations

- Low disk makes macOS drop compiled programs: `nilError` at load (Core AI; `fix_cache.py`), or a crash of a running app (Core ML on the
  GPU: the reason the GPU encoder here is MLX). Keep 15+ GB free.
- iOS kills GPU work in the background: `MossTranscriber.paused` stops it in time.
- Set `MPSGRAPH_ANE_BONDED_COMPILE_MODE=2` before loading the decoder (both runtimes do).
- The original fp32 model on MPS with minutes of audio hung a 36 GB Mac. Use the CPU for `ref/ref_torch.py`, or short clips.
