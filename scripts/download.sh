#!/bin/bash
# Download the source models: MOSS-Transcribe-Diarize (~1.7 GB) and the WeSpeaker voice model (~26 MB), into ./models.
# For building the models yourself (scripts/build.sh). Converted files: huggingface.co/luokelabs/MOSS-Transcribe-Diarize-CoreAI-ANE
set -euo pipefail
cd "$(dirname "$0")/.."
HF=.venv/bin/hf; [ -x "$HF" ] || HF=hf
"$HF" download OpenMOSS-Team/MOSS-Transcribe-Diarize --local-dir models/src
"$HF" download Wespeaker/wespeaker-voxceleb-resnet34-LM voxceleb_resnet34_LM.onnx --local-dir models/wespeaker
