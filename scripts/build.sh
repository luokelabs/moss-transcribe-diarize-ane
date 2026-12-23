#!/bin/bash
# Build the model files from models/src (scripts/download.sh). Heavy steps run under scripts/memguard.sh.
#   scripts/build.sh mac      models/MOSS-ANE        for moss_ane.py: KV 256 / 512 / 1024, short windows in fp16
#   scripts/build.sh phone    models/MOSS-ANE-phone  for swift/ (`ane`): KV 1024 / 2048, everything in 8 bit (1.4 GB)
#   scripts/build.sh gpu      models/MOSS-GPU        for swift/ (GPU, MLX): everything in 8 bit (1.3 GB)
# All three need CAL (mac, phone: about 5 recordings, 16 kHz wav or flac, to calibrate the 30 s encoder) and
# ENC_CK=<work/distill/enc_win.safetensors> from train/distill_enc.py: the 8 / 20 s windows (mac can do without).
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/python; G=scripts/memguard.sh; SRC=models/src; W=work; KIND=${1:?mac | phone | gpu}; CK=${ENC_CK:-$W/distill/enc_win.safetensors}
mkdir -p $W logs

need_ck() { [ -f "$CK" ] || { echo "no short-window weights at $CK: run train/prep_data.py and train/distill_enc.py, or set ENC_CK" >&2; exit 1; }; }

speaker() {   # voice prints: WeSpeaker ResNet34-LM -> Core ML
  [ -d $W/speaker.mlpackage ] || $P export/spk_coreml.py models/wespeaker/voxceleb_resnet34_LM.onnx $W/speaker.mlpackage
  rm -rf "$1/speaker.mlmodelc"; xcrun coremlcompiler compile $W/speaker.mlpackage "$1" > /dev/null
}

enc30() {     # the original 30 s encoder, int8 weights and activations (SmoothQuant)
  [ -n "${CAL:-}" ] || { echo "set CAL=\"a.wav b.wav ...\"" >&2; exit 1; }
  [ -f data/dump/mel.npy ] || $G logs/ref $P ref/ref_torch.py $SRC $W/ref.jsonl $CAL --dump data/dump
  [ -d $W/enc_sq.mlpackage ] || SQ=0.5 SQ_CAL=$(echo $CAL | tr ' ' ,) QB=500 $G logs/enc_sq $P export/encoder.py $SRC $W/enc_sq data/dump
  [ -d $W/enc.mlpackage ] || SKIP=fc2,ad $G logs/enc_a8 $P export/enc_a8.py $W/enc_sq.mlpackage $W/enc.mlpackage $SRC $CAL
  rm -rf "$1/enc.mlmodelc"; xcrun coremlcompiler compile $W/enc.mlpackage "$1" > /dev/null
}

windows() {   # the distilled encoder on 8 and 20 s, fp16
  for w in 8 20; do [ -d $W/encw$w.mlpackage ] || ENC_W=$CK WIN=$w QB=500 $G logs/encw$w $P export/encoder.py $SRC $W/encw$w data/dump; done
}

decoder() {   # <out dir> <entries>: 4 chunks of 7 layers + the head, one copy of the weights for all entries
  for c in 0 1 2 3 head; do ONLY=$c ENTRIES=$2 NCHUNK=4 HEAD_TS=1,8,64 DS=128 QUANT=int8c $G logs/dec_$c $P export/decoder.py $SRC "$1"; done
}

case $KIND in
mac)
  O=models/MOSS-ANE; mkdir -p $O; enc30 $O
  if [ -f "$CK" ]; then
    windows; $P export/enc_multi.py $W/enc_win.mlpackage 8=$W/encw8.mlpackage 20=$W/encw20.mlpackage
    rm -rf $O/enc_win.mlmodelc; xcrun coremlcompiler compile $W/enc_win.mlpackage $O > /dev/null
  fi
  decoder $O/cai_i8_shared 1@256,8@256,1@512,8@512,1@1024,8@1024,64@1024
  mv $O/cai_i8_shared/embed.f16 $O/embed.f16
  for f in config.json generation_config.json preprocessor_config.json tokenizer_config.json tokenizer.json vocab.json merges.txt added_tokens.json special_tokens_map.json; do
    [ -f $SRC/$f ] && cp $SRC/$f $O/
  done
  $P fix_cache.py $O/cai_i8_shared ;;
phone)
  need_ck; O=models/MOSS-ANE-phone; mkdir -p $O; enc30 $O; windows
  $P export/enc_win_w8.py $W/enc_win_w8.mlpackage data/dump 8=$W/encw8.mlpackage 20=$W/encw20.mlpackage
  rm -rf $O/enc_win.mlmodelc; xcrun coremlcompiler compile $W/enc_win_w8.mlpackage $W > /dev/null; mv $W/enc_win_w8.mlmodelc $O/enc_win.mlmodelc
  decoder $O/cai_i8_shared 1@1024,8@1024,64@1024,1@2048,8@2048,64@2048
  $P export/embed_i8.py $O/cai_i8_shared/embed.f16 $O/embed.i8; rm -f $O/cai_i8_shared/embed.f16
  cp $SRC/vocab.json $O/; speaker $O ;;
gpu)
  need_ck; O=models/MOSS-GPU; mkdir -p $O
  $P export/decoder_mlx.py $SRC $O; $P export/encoder_mlx.py $CK $O/encoder.safetensors
  cp $SRC/vocab.json $O/; speaker $O ;;
*) echo "mac | phone | gpu" >&2; exit 2 ;;
esac
du -sh $O/*
