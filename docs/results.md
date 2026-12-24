# Results

## iPhone 17 Pro Max: live transcription of whole recordings (2026-12-23)

Swift runtime inside a demo app; one update per second, played in real time. ANE: 8-bit files, window 75 s. GPU: MLX Swift, 8-bit, window 120 s.
One run per recording and side, so small differences are noise. The GPU runs are from the version before the last two speaker rules;
on a Mac those did not change the GPU scores of these three recordings.

| | ANE | GPU |
|---|---|---|
| Model files | 1399 MB | **1323 MB** |
| App memory, typical / peak | **1.6 / 1.6 GB** | 2.2 / 2.6–2.9 GB |
| First start after an install | 140 s (compiles; 24–25 s after an app update) | not measured |
| Later starts | 1 s | 1 s |

| | Conference talk, 8 people, 5 languages, 141 s | 8 people, 8 languages, 83 s | Game show, 8 people talking across each other, 158 s |
|---|---|---|---|
| Update p50 / p90, ANE | 1.05 / **1.7** s | **0.85 / 1.8** s | **0.9 / 1.5** s |
| Update p50 / p90, GPU | **1.0** / 1.9 s | 1.0 / 4.0 s | 1.1 / 2.1 s |
| Slowest update, ANE / GPU | **4.7** / 8.2 s | **4.0** / 8.2 s | **3.9** / 6.3 s |
| Right person, first turn, ANE / GPU | 8/8 / 8/8 | 7/8 / 7/8 | 7/8 / 7/8 |
| Right person, later turns, ANE / GPU | 8/8 / 8/8 | 11/12 / 11/12 | 19/20 / 19/20 |
| DER, ANE / GPU | **7.3** / 8.0% | 14.7 / **14.2%** | 8.9 / 8.9% |
| WER, ANE / GPU | 5.2 / **3.9%** | 4.2 / **1.6%** | 8.8 / **7.8%** |

The three recordings are synthetic (cloned or system voices) and are not included. The game show is scored on its first 136 s.

### What the last changes did (ANE)

| | Before | After |
|---|---|---|
| Everything in 8 bit: files / peak memory (conference talk) | 1868 MB / 1924 MB | 1399 MB / 1639 MB |
| WER, conference talk | 6.2% | 5.2% (one run each: no loss seen) |
| All encoder windows compiled at the start: slowest update (conference talk) | 14.7 s | 3.8 s |
| Speaker hand-over between windows + no verdict on little voice: game show, first turns / DER | 4/8 / 15.7% | 7/8 / 8.9% |

The two speaker rules were found on the game show. Check on a Mac (GPU, both window lengths, 8 recordings, 4 of them real voices):
at 75 s the game show got better, one long recording got one more first turn right, and no other score moved by more than 0.2 points of DER; at 120 s seven were unchanged and one long
recording with 9 people got worse (DER 21.5 → 23.9%, the same number of turns right).

## iPhone 17 Pro Max: 10 minutes of live transcription on battery (2026-12-23)

611 s of the synthetic recordings above in a row, unplugged, screen on. Power is the battery drain of the whole phone (Xcode Power Profiler,
`eval/phone_power.py`, 19 Wh assumed for the battery). Idle, with the app open, before / between / after: 0.65 / 0.53 / 0.51 W.

| | ANE | GPU |
|---|---|---|
| Average power | **6.3 W** (33%/h) | 6.7 W (35%/h) |
| Power, first minute → last minute | 5.5 → 6.4 W | 8.9 → 5.7 W |
| Net energy per second of audio | **5.8 J** | 6.4 J |
| Updates delivered | **428** | 282 |
| Net energy per update | **8.2 J** | 13.8 J |
| Update p50 / p90 | **1.0 / 2.0 s** | 1.4 / 4.5 s |
| Update p50, minutes 1–2 → 9–10 | **1.0 → 1.05 s** | 1.0 → 2.45 s |
| Updates over 5 s / slowest | **5 / 15.2 s** | 25 / 19.2 s |
| iOS thermal state | fair after 8 min | fair after 1 min, serious after 5 min |
| App memory, peak | **1.65 GB** | 2.7 GB |

The averages are close because the hot phone slows the GPU down: it then uses less power and delivers fewer updates.

- One run each, ANE first; the GPU started after a 3 minute pause on a phone that was still slightly warm, which counts against it.
- The windows differ (75 s and 120 s), so this compares the two versions as they are, not the two processors at equal work.
- The slowest ANE update (15.2 s) was at the cut of a window: the draft no longer matched and nearly all of the window was written again, one token per
  call (394 calls). The long GPU updates at its cuts have the same cause. Changed since, see the next section.

## Faster end, lines of several languages, first run on the 17 Pro Max (2026-12-25)

What changed: at the end the newest words are written first, then the last lines are checked. A draft check after a miss is 8 tokens
long instead of 64, tokens are picked faster, and a line heard alone gets its start time and speaker as given. Lines in different
languages are never heard together any more, and lines about to become final are checked with a larger budget.

Live, played in real time, plugged in, ANE, window 75 s:

| | 8 languages, 83 s | Game show, 158 s | 611 s |
|---|---|---|---|
| **iPhone 17 Pro Max**, runs | 1 | 1 | 1 |
| WER | 0.3% | 8.8% | 7.4% |
| Update p50 / p90 | 0.8 / 1.7 s | 0.8 / 1.4 s | 1.0 / 1.9 s |
| Slowest while recording | 2.4 s | 1.9 s | 4.5 s |
| Last words / all checked, after the recording ended | 1.1 / 1.9 s | 0.6 / 1.7 s | 2.6 / 4.6 s |
| **iPhone 15 Plus**, runs | 1 | 4 | 5 |
| WER | 0.3% | 7.8 / 8.5 / 3.5 / 9.0% | 4.9 / 8.4 / 5.1 / 5.0 / 5.5% |
| Slowest while recording | 3.2 s | 3.7 / 4.6 / 4.6 / 9.8 s | 6.2 / 7.5 / 8.7 / 6.1 / 8.8 s |

The 15 Plus runs are in the order they were made, one after another, and the phone got hotter. The 611 s there, by the time of one decoder call:

| iPhone 15 Plus, 611 s | Before, cooler | This version, cooler | Before, hot | This version, hot |
|---|---|---|---|---|
| Runs | 1 | 1 | 3 | 4 |
| Decoder call | 48 ms | 40 ms | 57–60 ms | 51–55 ms |
| Updates over 5 s while recording | 6 | 1 | 18–21 | 7 / 14 / 14 / 29 |
| Slowest while recording | 5.9 s | 6.2 s | 7.8–8.9 s | 6.1–8.8 s |
| Last words after the recording ended | 7.4 s | **1.6 s** | 6.3–16.7 s | **1.8–5.8 s** |
| All checked | 7.4 s | 3.9 s | 6.3–16.7 s | 4.7–9.0 s |

- **The wait at the end is clearly shorter. While recording there is no reliable gain on a hot 15 Plus**: it computes 94–97% of the time either way.
- On the 17 Pro Max no update took over 5 s. In the 611 s one Italian sentence came out misspelled ("Iu lavo ro a Milano").
- 14.5% WER in the game show part of that run, against 8.0% in another run whose words differ by about 7 of 440: the score also counts the order of lines spoken at the same time.
- A development version once wrote six lines in Korean, French, Spanish and Japanese as one Japanese line. It joined lines of one speaker that
  looked like spelled-out Japanese or Korean and heard them together. That is no longer done. The error did not come back, but it was
  never reproduced on a Mac either.
- **Not explained:** two of seven runs of this version on the 15 Plus stopped halfway, without a crash report; the log was lost. Five more runs were complete.
- Stopping by hand was tested with a playing recording and, briefly, with the microphone of an iPhone: the last sentence was written out.

## Wrong language (2026-12-24)

With several languages in one recording MOSS sometimes went on in the wrong one, or translated. Heard alone, the same words come out in
their own language. So every finished line is now heard once by itself, and its text is taken if the language is another one, or if the
line was spelled letter by letter ("R i k o r d a t e") or had only dots (how: [engineering notes](engineering_notes.md#drafts)).

**iPhone 15 Plus (A16), ANE**, the version of that day, plugged in and hot:

| | Runs | WER | Update p50 / p90 | Slowest while recording | Last update after the recording ended |
|---|---|---|---|---|---|
| 8 languages, 83 s | 1 | 0.3% | 1.1 / 2.7 s | 5.3 s | 2.9 s |
| Game show, 158 s | 1 | 8.2% | 1.4 / 2.7 s | 3.8 s | 2.6 s |
| 611 s | 3 | 6.3 / 7.1 / 5.4% | 2.1–2.4 / 4.6–5.1 s | 7.8–8.9 s | **6.3 / 12.5 / 16.7 s** |

- A profiler was attached for about 12 s of the game show and of the first 611 s run.
- No sentence in the wrong language and none with only dots. Single words are still wrong, for example "Modelen" at the start of a Korean sentence.
- **Too slow for live captions.** About one update in ten took over 5 s in the 611 s, most where the language changes every few seconds, and
  the text was up to 9 s behind. It caught up each time. One decoder call takes about 58 ms, on the iPhone 17 Pro Max about 36 ms.
- The app shows 0.5–0.65 GB of memory, against 1.6–1.7 GB on the iPhone 17 Pro Max. The difference is about the size of the model weights,
  so iOS probably does not count them for the app on this phone; plan with 1.5 GB or more.

**iPhone 17 Pro Max:** that version was not run there; for the next one see above. The one before it, without the rules for spelled-out lines and lines with
only dots, had:

| | Second fix (below) | With the language check, before the last rules |
|---|---|---|
| 8 languages: WER | 12.9% (2 runs) | **0.3%** (3 runs) |
| Game show: WER, first turns | 8.8%, 7/8 (3 runs) | 8.8%, 7/8 (2 runs) |
| 611 s: WER | **5.1%** (1 run) | 6.4 / 5.9 / 9.9% |
| 611 s: slowest update while recording | 3.6 s | 3.5 / 4.3 / 4.7 s |

In the third 611 s run a short Spanish line was written in German and another one as dots. The last rules are meant for that, but neither error
came back on the Mac, even without them, so it is not shown that they are fixed.

Mac, the 611 s at 8 simulated speeds of the iPhone 17 Pro Max (0.9–1.35 times as slow):

| | Second fix | This version |
|---|---|---|
| WER, mean / worst | 7.4 / 8.7% | **5.6 / 6.3%** |
| Updates over 3 s / over 5 s while recording, all speeds | **28** / 2 | 56 / 2 |
| Slowest update while recording | 6.2 s | **5.2 s** |
| Slowest last update after the recording ended | **3.4 s** | 7.4 s |

- The check costs time: more updates over 3 s, and a longer wait at the end, when all lines not yet checked are heard.
- At two of the 8 speeds one short goodbye was still lost or wrong.
- Mac at full speed: 8 shorter recordings the same as before the last rules, 611 s 5.4% (before them 5.8%).

## Window cuts: second fix (2026-12-23)

Three changes: a time that moved by a hair no longer breaks the draft, each update has one limit for new words and rewriting together, and
lines written with the full window in view are carried over the cut instead of written anew (why: [engineering notes](engineering_notes.md#drafts)).

iPhone 17 Pro Max, ANE. "First fix" is the section below, one run each. The second fix: 611 s once, game show three times, 8 languages twice.

| | First fix | Second fix |
|---|---|---|
| 611 s: slowest update / updates over 3 s | 5.7 s / 35 | **3.6 s / 2** |
| 611 s: update p50 / p90 | 1.05 / 2.8 s | **0.9 / 1.6 s** |
| 611 s: WER | 11.6% | **5.1%** |
| Game show, 158 s: slowest update | 4.7 s | **2.0–2.6 s** |
| Game show: right person, first / later turns, DER | 5/8, **20/20**, 14.0% | **7/8** in all three, 19/20, **8.9–9.3%** |
| Game show: WER | **6.8%** | 8.8% |
| 8 languages, 83 s: slowest update | 3.5 s | 3.3 and 3.7 s |
| 8 languages: WER, DER | **4.2%, 14.7%** | 12.9%, 16.4% (both runs) |

One run says little here: where the window is cut depends on the speed, and the text depends on where it is cut. So the same recordings
were run on a Mac with the iPhone's speed simulated from the number of decoder calls, at several speeds (0.8–1.2 times as slow):

| | First fix | Second fix |
|---|---|---|
| 611 s, 3 speeds: updates over 3 s / over 5 s while recording | 55 / 3 | **5 / 0** |
| 611 s, 3 speeds: slowest update while recording | 7.9 s | **3.6 s** |
| 611 s, 3 speeds: mean WER | 10.3% | **6.8%** |
| 8 languages, 5 speeds: mean WER | 10.5% | **3.3%** |
| Game show, 5 speeds: first turns to the right person | 7/8 four times, 5/8 once | **7/8 five times** |

**Not solved here: MOSS sometimes goes on in the wrong language** (see the section above for the fix).

- On the iPhone it wrote one Korean sentence in Japanese, with the same meaning. That is most of the 12.9%.
- In one full-speed run on the Mac it translated about a minute of German, English and Spanish into French: WER 18.8% over the 611 s,
  against 10.3% with the first fix. The first fix does the same on this passage at one of the simulated speeds.
- Over all runs, iPhone and Mac: 611 s 8.4% (6 runs) against 10.5% (5 runs), 8 languages 5.6% (8 runs) against 8.8% (7 runs).

Also:

- On a phone 20% slower than measured, one update took 6.0 s (simulated).
- The words on screen can still stand still for up to about 7 s while somebody speaks, as before.
- With more than 8 people, first turns were right 22–25 times out of 40, before 24–25.
- Eight recordings at full speed on the Mac: the right person as often as before within one turn, WER 9.2% (before 5.6%) on the
  five-language dialog and within 2 points on the others.

## Window cuts: first fix (2026-12-23)

Mac, GPU: the same 611 s, window 75 s, one update per second of audio, one run each.

| | Before | After |
|---|---|---|
| Slowest update | 69.6 s (MOSS repeated itself, 1478 calls) | **3.0 s** |
| Update p50 / p90 | 755 / 1703 ms | **640 / 1431 ms** |
| Decoder calls in all | 17210 | **12841** |
| WER over the whole recording | 10.6% | 10.3% |
| Right person, first / later turns | 25/40, 39/60 | same |

- Eight recordings (four of them real voices): all scores the same as before.

The same fix on the iPhone (ANE, one run each; the phone was plugged in, before: unplugged):

| | Before | After |
|---|---|---|
| 611 s: slowest update / updates over 5 s | 15.2 s / 5 | **5.7 s / 1** |
| 611 s: update p50 / p90 | 1.0 / **2.0 s** | 1.05 / 2.8 s |
| 611 s: WER | 12.5% | 11.6% |
| 8 languages, 83 s: slowest update, WER, DER | 4.0 s, 4.2%, 14.7% | 3.5 s, 4.2%, 14.7% |
| Game show, 158 s: slowest update, WER | **3.9 s**, 8.8% | 4.7 s, **6.8%** |
| Game show: right person, first / later turns, DER | **7/8**, 19/20, **8.9%** | 5/8, 20/20, 14.0% |

- **Better, not finished.** Updates take 3–4.5 s while the window is written again (about 15 s around every cut), and once the decoder's
  memory was nearly full before that was done, so the rest had to be written in one go (5.7 s).
- The game show got more people wrong in this run. Three runs of earlier versions had 7/8 first turns; the cut came earlier and landed right before three people talking at once.
- Many turns go to the wrong person in this recording, before and after: five recordings with other voices in a row are more people than the
  8 speakers the app keeps, and in the 8-language part most turns are given to the wrong person.

## iPhone 17 Pro Max: short clips and dialogs (2026-12-21/22)

12 clips (AISHELL, Common Voice, ASCEND) and 4 synthetic dialogs of 22–28 s, 3 repetitions; same encoder windows on both sides; ANE before the 8-bit step.

| p50 | ANE | GPU |
|---|---|---|
| Clip, final request / intermediate request | **175 / 234 ms** | 253 / 343 ms |
| Dialog, final request | **609 ms** | 644 ms |
| Accuracy (clips) | 93.1% | 93.1% |
| Net energy per second of streamed audio (two rounds) | **2.88 J** | 4.18 J |

## Mac mini M6, 32 GB (2026-12-22)

Python runtimes; 300 short recordings of luoke-bench and 24 synthetic dialogs, streamed; fp16 short windows on both sides.

| | ANE | GPU (MLX) |
|---|---|---|
| Clip, final p50 / p90 | 114 / 230 ms | **104 / 164 ms** |
| Dialog, final p50 / p90 | 347 / **591** ms | **226** / 652 ms |
| Character accuracy | 93.61% | 93.74% (original model: 93.90%) |
| Dialog CER / cpCER / speaker count right | 2.15 / 6.22% / 23 of 24 | same |
| Process memory | **0.50 GB** | 2.55 GB |
| Wired memory above idle, p50 / max | **1.60 / 1.77 GB** | 1.81 / 2.80 GB |
| Whole-machine power | **23.3 W** | 37.2 W |
| Energy per item, total / net of idle | **34.0 / 23.4 J** | 47.9 / 38.6 J |

On the M6 the GPU is the faster one at the same work (30 s encoder 80 vs 142 ms, prefill about 2×, one token 5.9 vs 7.9 ms);
the ANE saves energy. The 8-bit phone build has not been measured on the M6.

Encoder windows on the M6 ANE: 15 / 33 / 48 / 74–102 / 143 ms for 4 / 8 / 12 / 20 / 30 s.

## Not measured

Long meetings (over 11 minutes), running in the background, scores with a real microphone on the iPhone (only tried briefly).
