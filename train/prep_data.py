"""Training audio for the short-window encoder distillation (no transcripts needed).

    train/prep_data.py <raw dir> <out dir>

raw dir: cv_train_0.tar (Common Voice 17.0 zh-CN train, mp3) and ascend_train_*.parquet (ASCEND train). Both are train
splits: the bench uses the test splits. Writes <out>/<src>.bin (16 kHz int16, clips back to back) and <src>.idx.npy
(offset, length) per source; the last 200 clips of each source (after a seeded shuffle) are <src>_val.
Run with python -I: the raw files are downloaded data.
"""
import os, sys, io, tarfile, tempfile, subprocess, numpy as np
from multiprocessing import Pool

raw, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)


def decode(blob_ext):
    blob, ext = blob_ext
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "a" + ext), os.path.join(d, "a.wav")
        open(src, "wb").write(blob)
        r = subprocess.run(["/usr/bin/afconvert", src, "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", dst], capture_output=True)
        if r.returncode: return None
        b = open(dst, "rb").read(); i = b.find(b"data")
        return np.frombuffer(b[i + 8:], "<i2").copy() if i >= 0 else None


def cv_items():
    with tarfile.open(os.path.join(raw, "cv_train_0.tar")) as t:
        for m in t:
            if m.isfile() and m.name.endswith(".mp3"): yield (t.extractfile(m).read(), ".mp3")


def ascend_items():
    import pyarrow.parquet as pq
    for f in sorted(x for x in os.listdir(raw) if x.startswith("ascend_train") and x.endswith(".parquet")):
        tb = pq.read_table(os.path.join(raw, f))
        col = next(c for c in tb.column_names if c == "audio")
        for a in tb.column(col).to_pylist():
            p = (a.get("path") or "x.wav"); yield (a["bytes"], os.path.splitext(p)[1] or ".wav")


def write(name, clips):
    rng = np.random.default_rng(20261220); order = rng.permutation(len(clips))
    for split, sel in ((name, order[:-200]), (name + "_val", order[-200:])):
        offs, n = [], 0
        with open(os.path.join(out, split + ".bin"), "wb") as fo:
            for i in sel:
                c = clips[i]; fo.write(c.astype("<i2").tobytes()); offs.append((n, len(c))); n += len(c)
        np.save(os.path.join(out, split + ".idx.npy"), np.array(offs, np.int64))
        print(split, len(sel), "clips", round(n / 16000 / 3600, 2), "h", flush=True)


if __name__ == "__main__":
    for name, items in (("cv", cv_items), ("ascend", ascend_items)):
        with Pool(8) as p: clips = [c for c in p.imap(decode, items(), chunksize=16) if c is not None and len(c) > 8000]
        write(name, clips)
