"""Deterministic file-level split for the CWRU 4-class dataset.

Rules:
- split unit is the original .mat file; all windows from one file stay in one split
- stratify by class and balance loads within each class
- ratios: train 70%, val 15%, test 15%
- seed: default 2026
"""
import argparse
import collections
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from specnet.data import CLASS_NAMES, scan_manifest  # noqa: E402

SPLIT_NAMES = ("train", "val", "test")


def allocate_counts(n, ratios=(0.70, 0.15, 0.15)):
    """Allocate n files to train/val/test with small-class safeguards."""
    if n <= 0:
        return [0, 0, 0]
    if n == 1:
        return [1, 0, 0]
    if n == 2:
        return [1, 0, 1]
    if n == 3:
        return [1, 1, 1]
    if n == 4:
        return [2, 1, 1]
    raw = [n * r for r in ratios]
    counts = [int(x) for x in raw]
    rem = [raw[i] - counts[i] for i in range(3)]
    # Guarantee val/test presence for every class with at least 5 files.
    for i in (1, 2):
        if counts[i] == 0:
            counts[i] = 1
    while sum(counts) > n:
        counts[max(range(3), key=lambda i: counts[i])] -= 1
    leftover = n - sum(counts)
    order = sorted(range(3), key=lambda i: (-rem[i], i))
    for i in order[:leftover]:
        counts[i] += 1
    return counts


def make_split(raw_dir, out_path, seed=2026, ratios=(0.70, 0.15, 0.15)):
    records = scan_manifest(raw_dir)
    files_by_class = collections.defaultdict(list)
    for rec in records:
        files_by_class[rec["class_id"]].append(rec)

    file_info = {}
    split_files = {name: [] for name in SPLIT_NAMES}
    for class_id in sorted(files_by_class):
        class_recs = files_by_class[class_id]
        buckets = collections.defaultdict(list)
        for rec in class_recs:
            buckets[rec["load_id"]].append(rec)
        for load_id in buckets:
            buckets[load_id].sort(key=lambda r: r["file"])
            rng = random.Random(seed * 1009 + class_id * 97 + load_id)
            rng.shuffle(buckets[load_id])
        counts = allocate_counts(len(class_recs), ratios)
        deques = {load_id: collections.deque(items) for load_id, items in buckets.items()}
        load_ids = sorted(deques)
        for split_name, need in zip(SPLIT_NAMES, counts):
            while need > 0:
                progressed = False
                for load_id in load_ids:
                    if need == 0:
                        break
                    if deques[load_id]:
                        rec = deques[load_id].popleft()
                        split_files[split_name].append(rec["file"])
                        file_info[rec["file"]] = {
                            "split": split_name,
                            "class_id": int(class_id),
                            "class_name": CLASS_NAMES[class_id],
                            "load_id": int(load_id),
                            "category": rec["category"],
                        }
                        need -= 1
                        progressed = True
                if not progressed:
                    raise RuntimeError("cannot allocate class %d split %s" % (class_id, split_name))
    # Deterministic ordering inside split lists.
    for name in SPLIT_NAMES:
        split_files[name].sort()
    if len(file_info) != len(records):
        raise RuntimeError("file split lost/duplicated records")

    payload = {
        "seed": seed,
        "ratios": {"train": ratios[0], "val": ratios[1], "test": ratios[2]},
        "rule": "file-level; same .mat windows in one split; stratified by class; loads balanced within class",
        "n_files": len(file_info),
        "files": dict(sorted(file_info.items())),
        "splits": split_files,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    return payload


def print_stats(payload, cache_path=None):
    files = payload["files"]
    splits = payload["splits"]
    print("files total", len(files))
    for name in SPLIT_NAMES:
        ids = splits[name]
        cls = collections.Counter(files[f]["class_name"] for f in ids)
        loads = collections.Counter(files[f]["load_id"] for f in ids)
        print("%-5s files %3d  classes %s  loads %s" % (
            name, len(ids), dict(sorted(cls.items())), dict(sorted(loads.items()))))
    if cache_path and os.path.exists(cache_path):
        import torch
        cache = torch.load(cache_path, weights_only=False)
        cache_files = cache.get("files", [])
        win_by_split = collections.Counter(files[f]["split"] for f in cache_files if f in files)
        print("cache windows", len(cache_files), "by split", dict(sorted(win_by_split.items())))
        win_cls = collections.defaultdict(collections.Counter)
        for f in cache_files:
            if f in files:
                win_cls[files[f]["split"]][files[f]["class_name"]] += 1
        for name in SPLIT_NAMES:
            print("  %-5s windows %4d  %s" % (name, win_by_split[name], dict(sorted(win_cls[name].items()))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default=os.path.join(ROOT, "data", "raw", "CWRU"))
    parser.add_argument("--out", default=os.path.join(ROOT, "runs", "splits", "split_seed2026.json"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cache", default=r"D:\AITemp\sess_5dd4ece2\data\cwru_cache.pt")
    args = parser.parse_args()
    payload = make_split(args.raw, args.out, seed=args.seed)
    print("saved", args.out)
    print_stats(payload, args.cache)


if __name__ == "__main__":
    main()
