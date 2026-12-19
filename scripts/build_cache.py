"""Extract the CWRU feature cache from raw .mat files."""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from specnet.data import make_windows  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=os.path.join(ROOT, "data", "raw", "CWRU"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--hop", type=int, default=3000)
    parser.add_argument("--env-bins", type=int, default=26)
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    cache = make_windows(args.raw, hop=args.hop, env_bins=args.env_bins)
    cache["raw_dir"] = args.raw
    torch.save(cache, args.out)

    feat = cache["feat"]
    labels = cache["labels"]
    loads = cache["loads"]
    print("feat", tuple(feat.shape), feat.dtype, "bytes", os.path.getsize(args.out))
    print("time %.1fs" % (time.time() - t0))
    print("windows/class", torch.bincount(labels, minlength=4).tolist())
    print("windows/load", torch.bincount(loads, minlength=4).tolist())
    table = torch.zeros(4, 4, dtype=torch.long)
    for cls, load in zip(labels.tolist(), loads.tolist()):
        table[cls, load] += 1
    print("class x load:", table.tolist())
    print("files", len(set(cache["files"])), "feature range",
          float(feat.min()), float(feat.max()))


if __name__ == "__main__":
    main()
