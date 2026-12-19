"""CWRU vibration -> 2-channel 32x32 feature maps."""
import csv
import os

import numpy as np
import scipy.io as sio
import scipy.signal as sps
import torch

FS = 12000
SEG = FS
SIDE = 32
CLASS_NAMES = ("Normal", "IR", "OR", "B")
CLASS_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}

_ENV_FILTER = sps.butter(4, (500, 5500), btype="bandpass", fs=FS, output="sos")


def _coarse_group(raw_group: str) -> str:
    return raw_group.split("@")[0]


def _to_class(group: str) -> str:
    if group == "Normal":
        return "Normal"
    for prefix, name in (("IR", "IR"), ("OR", "OR"), ("B", "B")):
        if group.startswith(prefix):
            return name
    raise ValueError("unknown fault group: %s" % group)


def scan_manifest(raw_dir: str):
    records = []
    manifest = os.path.join(raw_dir, "manifest.csv")
    with open(manifest, "r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            group = _coarse_group(row["group"])
            records.append({
                "category": row["category"],
                "class_id": CLASS_TO_ID[_to_class(group)],
                "load_id": int(row["load_hp"]),
                "rpm": int(row["rpm"]),
                "file_id": int(row["file_id"]),
                "file": row["filename"],
                "path": os.path.join(raw_dir, row["category"], row["filename"]),
            })
    return records


def read_vibration(rec):
    data = sio.loadmat(rec["path"])
    de_keys = [k for k in data if k.endswith("_DE_time")]
    if not de_keys:
        raise KeyError("no DE time key in %s" % rec["path"])
    expected = "X%03d_DE_time" % rec["file_id"]
    key = expected if expected in data else de_keys[0]
    sig = np.asarray(data[key], dtype=np.float32).ravel()
    if rec["category"] == "48k_DE":
        sig = sps.resample_poly(sig, 1, 4).astype(np.float32)
    return sig


def _fit_rows(mat, rows: int = SIDE):
    n = mat.shape[0]
    grid = np.linspace(0.0, n - 1, rows)
    base = np.floor(grid).astype(int)
    nxt = np.minimum(base + 1, n - 1)
    frac = (grid - base)[:, None]
    return (mat[base] * (1.0 - frac) + mat[nxt] * frac).astype(np.float32)


def _unit_scale(mat):
    lo, hi = float(mat.min()), float(mat.max())
    return ((mat - lo) / (hi - lo + 1e-8)).astype(np.float32)


def _stft_magnitude(sig, nfft, hop):
    t = torch.from_numpy(np.ascontiguousarray(sig, dtype=np.float32))
    hann = torch.hann_window(nfft, periodic=True)
    out = torch.stft(t, n_fft=nfft, hop_length=hop, win_length=nfft,
                     window=hann, center=False, return_complex=True)
    return out.abs().numpy()


def make_feature(segment, env_bins: int = 26):
    x = np.asarray(segment, dtype=np.float32)
    spec = _stft_magnitude(x, 256, 378)
    spec = np.log1p(spec / (spec.mean() + 1e-8))
    ch0 = _unit_scale(_fit_rows(spec, SIDE))

    band = sps.sosfiltfilt(_ENV_FILTER, x)
    envelope = np.abs(sps.hilbert(band)).astype(np.float32)
    env_spec = _stft_magnitude(envelope, 1024, 354)[:env_bins]
    env_spec = np.log1p(env_spec / (env_spec.mean() + 1e-8))
    ch1 = _unit_scale(_fit_rows(env_spec, SIDE))
    return np.stack((ch0, ch1), axis=0)


def make_windows(raw_dir: str, hop: int = 3000, env_bins: int = 26):
    feats = []
    labels = []
    loads = []
    files = []
    starts = []
    for rec in scan_manifest(raw_dir):
        sig = read_vibration(rec)
        if len(sig) < SEG:
            sig = np.pad(sig, (0, SEG - len(sig)))
        for start in range(0, len(sig) - SEG + 1, hop):
            window = sig[start:start + SEG]
            feats.append(make_feature(window, env_bins=env_bins))
            labels.append(rec["class_id"])
            loads.append(rec["load_id"])
            files.append(rec["file"])
            starts.append(start)
    return {
        "feat": torch.from_numpy(np.stack(feats)).to(torch.float16),
        "labels": torch.tensor(labels, dtype=torch.long),
        "loads": torch.tensor(loads, dtype=torch.long),
        "files": files,
        "starts": torch.tensor(starts, dtype=torch.long),
        "hop": hop,
    }
