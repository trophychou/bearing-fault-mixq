#!/usr/bin/env python3
r"""
Standalone NumPy/SciPy preprocessing for the 2-channel CWRU vibration
feature extractor.

Matches D:\DSH\FPGAproject\src\specnet\data.py make_feature():
  input : little-endian int16 raw vibration, 12000 samples per window
          (1 s @ 12 kHz); float waveform = raw_int16 / 32768.0
  ch0   : STFT(nfft=256, hop=378, periodic Hann, center=False)
          -> 129 x 32 magnitude
          -> log1p(mag / (mean(mag)+1e-8)) -> resample rows to 32
          -> min-max unit scale
  ch1   : 4th-order Butterworth 500-5500 Hz bandpass, zero-phase
          sosfiltfilt (padlen=27, odd padding) -> Hilbert envelope
          -> STFT(nfft=1024, hop=354) first 26 rows
          -> log1p(x / (mean(x)+1e-8)) -> resample rows to 32
          -> min-max unit scale
  output: uint8 NHWC [32][32][2] per window (2048 bytes/window),
          q = floor(clamp(f, 0, 1) * 256), clipped to 255.
          This is the exact byte stream expected by the cwru2ch HLS
          accelerator (8 bytes per AXIS beat, 256 beats per window).

Usage:
  python3 cwru_preprocess.py <input_int16.bin> <output_uint8.bin> [start_window=0] [count=0(all)]
"""
import sys
import numpy as np
from scipy import signal as sps

FS = 12000
WIN = 12000
SIDE = 32
ENV_SOS = sps.butter(4, (500, 5500), btype="bandpass", fs=FS, output="sos")
_HANN_CACHE = {}


def _hann(n):
    w = _HANN_CACHE.get(n)
    if w is None:
        w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)
        _HANN_CACHE[n] = w
    return w


def _stft_mag(sig, nfft, hop):
    frames = (len(sig) - nfft) // hop + 1
    view = np.lib.stride_tricks.sliding_window_view(sig, nfft)
    frames_arr = view[: frames * hop: hop]
    out = np.fft.rfft(frames_arr * _hann(nfft), axis=1)
    return np.abs(out).T


def _fit_rows(mat):
    n = mat.shape[0]
    grid = np.linspace(0.0, n - 1, SIDE)
    base = np.floor(grid).astype(int)
    nxt = np.minimum(base + 1, n - 1)
    frac = (grid - base)[:, None]
    return mat[base] * (1.0 - frac) + mat[nxt] * frac


def _unit_scale(mat):
    lo = float(mat.min())
    hi = float(mat.max())
    return (mat - lo) / (hi - lo + 1e-8)


def compute_features(x):
    x = np.asarray(x, dtype=np.float64)
    spec = _stft_mag(x, 256, 378)
    spec = np.log1p(spec / (spec.mean() + 1e-8))
    ch0 = _unit_scale(_fit_rows(spec))

    band = sps.sosfiltfilt(ENV_SOS, x)
    env = np.abs(sps.hilbert(band))
    envspec = _stft_mag(env, 1024, 354)[:26]
    envspec = np.log1p(envspec / (envspec.mean() + 1e-8))
    ch1 = _unit_scale(_fit_rows(envspec))

    feat = np.stack((ch0, ch1), axis=-1)
    q = np.floor(np.clip(feat, 0.0, 1.0) * 256.0).astype(np.int32)
    q = np.clip(q, 0, 255).astype(np.uint8)
    return q.tobytes()


def preprocess_file(in_path, out_path, start_win=0, count=0):
    with open(in_path, "rb") as fi:
        raw_all = np.frombuffer(fi.read(), dtype="<i2")
    if raw_all.size < WIN or raw_all.size % WIN != 0:
        raise ValueError(
            "input size %d is not a positive multiple of %d bytes (12000 int16 samples)"
            % (raw_all.nbytes, WIN * 2)
        )
    total_windows = raw_all.size // WIN
    if start_win < 0:
        start_win = 0
    if start_win > total_windows:
        start_win = total_windows
    if count <= 0 or start_win + count > total_windows:
        count = total_windows - start_win

    with open(out_path, "wb") as fo:
        for w in range(count):
            base = (start_win + w) * WIN
            seg = raw_all[base:base + WIN].astype(np.float64) / 32768.0
            fo.write(compute_features(seg))
            if (w + 1) % 50 == 0:
                sys.stderr.write("processed %d/%d windows\n" % (w + 1, count))
    return count, total_windows


def main(argv):
    if len(argv) < 3:
        sys.stderr.write(
            "Usage: %s <input_int16.bin> <output_uint8.bin> [start_window=0] [count=0(all)]\n"
            % argv[0]
        )
        return 1
    in_path = argv[1]
    out_path = argv[2]
    start_win = int(argv[3]) if len(argv) > 3 else 0
    count = int(argv[4]) if len(argv) > 4 else 0
    n, total = preprocess_file(in_path, out_path, start_win, count)
    print(
        "done: %d windows -> %s (%d bytes), input windows=%d"
        % (n, out_path, n * 2048, total)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
