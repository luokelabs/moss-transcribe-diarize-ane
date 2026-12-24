# MOSS-Transcribe-Diarize on the Apple Neural Engine

Run **[MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)** (0.9B: one model writes who said what, and
when) on the **Apple Neural Engine (ANE)** of an iPhone or a Mac: live transcription of up to 8 people, everything in 8 bit,
about 1.6 GB of memory on an iPhone 17 Pro Max. A GPU version (MLX) with the same live logic is included for comparison.

> Research release from Luoke Labs: an experiment, not a model used in our products. No support or update guarantees.

Full write-up and results: [Running MOSS-Transcribe-Diarize on the ANE in Macs and iPhones](https://luoke.ai/blog/moss-transcribe-diarize-ane-mac-iphone?utm_source=github&utm_medium=referral)

[中文说明](README_zh.md) · All numbers and how they were measured: [docs/results.md](docs/results.md) · [Engineering notes](docs/engineering_notes.md)

| iPhone 17 Pro Max, live, 3 recordings with 8 people each | ANE | GPU (MLX Swift) |
|---|---|---|
| Model files | 1.40 GB | **1.32 GB** |
| App memory, peak | **1.6 GB** | 2.6–2.9 GB |
| Typical update (p50) | 0.85–1.05 s | 1.0–1.1 s |
| Slowest update | **3.9–4.7 s** | 6.3–8.2 s |
| Right person, first / later turns | 22/24, 38/40 | 22/24, 38/40 |
| Word error rate | 5.2 / 4.2 / 8.8% | **3.9 / 1.6 / 7.8%** |
| 10 minutes on battery: average power | **6.3 W** | 6.7 W |
| … typical update, start → end | **1.0 → 1.05 s** | 1.0 → 2.45 s (phone hot, slowed down) |
| … updates over 5 s / slowest | **5 of 428 / 15 s** | 25 of 282 / 19 s |

In short: the ANE needs less memory and keeps its speed over 10 minutes; the GPU gets more words right but heats the phone until it slows down.

## What is in here

- `swift/`: the live runtime for iPhone and Mac (`MossKit`) and a command line test (`mossbench`): encoder and decoder on the ANE or
  the GPU, drafts, moving window, voice prints.
- `export/`: encoder → Core ML, decoder → Core AI, 8-bit encoder / embedding table, voice model → Core ML, weights for MLX.
- `train/`: distils the encoder, which only knows 30 s inputs, to run on short windows.
- `moss_ane.py`, `gpu_mlx.py`: Python runtimes for the Mac (ANE, GPU). `ref/`: the original model as the reference.
- `eval/`: short recordings, dialogs, speaker scores (DER, turns, WER). `tools/`: profiling and quantization diagnosis.
- `scripts/`: setup, download, build, memory watchdog.

Converted model files: **[luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE](https://huggingface.co/luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE)** on Hugging Face (`ane/` 1.4 GB, `gpu/` 1.3 GB).

## Requirements

- macOS 27 / iOS 27 (Core AI), Xcode 27, Python 3.13. Measured on an iPhone 17 Pro Max, a Mac mini M6 (32 GB) and a MacBook Pro M3 Pro.
- 15+ GB of free disk: when it runs low, macOS drops compiled programs and loading fails with `nilError` (`fix_cache.py`).
- An iPhone app needs the `com.apple.developer.kernel.increased-memory-limit` entitlement.

## Quick start

```bash
git clone https://github.com/luokelabs/moss-transcribe-diarize-ane && cd moss-transcribe-diarize-ane
hf download luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE --local-dir models/hf      # add --include "ane/*" or "gpu/*" for one of them
cd swift && xcodebuild -scheme mossbench -destination platform=macOS -configuration Release -derivedDataPath .build/dd build
B=.build/dd/Build/Products/Release/mossbench
$B ../models/hf/gpu meeting.wav out.json                 # GPU, one update per second of audio
$B ../models/hf/ane meeting.wav out.json 1 75 25 ane     # ANE: step, window, seconds before text settles
```

In an app:

```swift
let moss = try await MossTranscriber(directory: modelURL, ane: true)
let u = try await moss.update(newSamples)          // 16 kHz mono, about once a second
for s in u.segments { print(s.start, s.end, s.person ?? -1, s.text) }
_ = try await moss.update([], final: true)         // at the end, after an update with the last samples: checks the last lines
```

The first start after an install compiles for the ANE (one to two and a half minutes on the iPhone), later ones take a second.

## Build the models yourself

Only needed to change them. The short windows need the distilled encoder, about 3 hours of training.

```bash
git clone https://github.com/luokelabs/moss-transcribe-diarize-ane && cd moss-transcribe-diarize-ane
scripts/setup.sh --gpu --bench
scripts/download.sh                                      # original model (~1.7 GB) and voice model

# short windows: Common Voice zh-CN and ASCEND train files in data/raw, see train/prep_data.py
.venv/bin/python -I train/prep_data.py data/raw data/train
HALF_BS=1 scripts/memguard.sh logs/distill .venv/bin/python train/distill_enc.py models/src data/train work/distill

export CAL="a.wav b.wav c.wav d.wav e.wav"               # a few recordings to calibrate the 30 s encoder
scripts/build.sh phone                                   # models/MOSS-ANE-phone
scripts/build.sh gpu                                     # models/MOSS-GPU
scripts/build.sh mac                                     # models/MOSS-ANE, for moss_ane.py
```

These scripts are the cleaned-up form of what built the measured files; the whole chain has not been run from an empty checkout yet.

## How it works

- **Drafts.** Each update hears the whole window again, but the previous answer is verified up to 63 tokens per call instead of written anew.
- **Short encoder windows.** 8 and 20 s next to the original 30 s: an 8 s pass takes 33 ms instead of 143 on the M6.
- **A moving window.** After 75 s the finished part is frozen and the window restarts, so there is no limit on the length. Who is
  who is handed over at the cut.
- **Voice prints.** A 13 MB voice model corrects the speaker numbers of MOSS, which often change when somebody returns.

More in [docs/engineering_notes.md](docs/engineering_notes.md).

## Limitations

- At most 8 people. More words wrong than on the GPU, above all with many languages.
- When people talk across each other from the start, a first turn can go to the wrong person.
- In the battery test above, 5 of 428 updates took 5–15 s, mostly at window cuts. With the fixes since, the slowest took 3.5–4.7 s.
- MOSS sometimes goes on in the wrong language, or translates. The app now checks every line for that; single words can still be wrong: see [results](docs/results.md).
- An iPhone 15 Plus is too slow for live captions: on a hot phone the text is up to 9 s behind. At the end the last words take 2–6 s, the checks a few more. Two test runs there stopped halfway for a reason not found.
- iOS stops GPU work in the background; the ANE version should go on, but that is not tested.
- Measured on synthetic recordings with one run each for most; not tested on long meetings.

## License and credits

Code: Apache-2.0. The original model is Apache-2.0 by the OpenMOSS team; the voice model is WeSpeaker ResNet34-LM (CC BY 4.0). See [NOTICE](NOTICE).
