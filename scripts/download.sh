#!/bin/bash
# Download the source models: MOSS-Transcribe-Diarize (~1.7 GB) and the WeSpeaker voice model (~26 MB), into ./models.
# The converted ANE files are not published; build them with scripts/build.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
HF=.venv/bin/hf; [ -x "$HF" ] || HF=hf
"$HF" download OpenMOSS-Team/MOSS-Transcribe-Diarize --local-dir models/src
"$HF" download Wespeaker/wespeaker-voxceleb-resnet34-LM voxceleb_resnet34_LM.onnx --local-dir models/wespeaker
