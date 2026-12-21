"""Retrain the framework's resource predictors with coverage-aware evaluation.

The downstream Vitis/Vivado HLS templates load exactly
``{Packing}_{DW}_{LUT}/BRR_{DSP,LUT,BRAM,WNS}.pkl`` as StandardScaler +
XGBRegressor pipelines.  This script keeps that interface and the original
model hyper-parameters, but:
  1. merges the original framework dataset with newly synthesized targeted
     samples (same Syn_Res schema);
  2. reports coverage by configuration cell and by small spatial shapes;
  3. evaluates both the original random split and a group split where an
     entire configuration cell is held out (to expose extrapolation risk);
  4. trains the final pipelines on all available samples.

Run (from the project root):
  python scripts/train_predictors_coverage.py \
      --augment runs/predictor_augmentation/augmented_samples.json \
      --outdir runs/predictors_augmented --report runs/predictors_augmented/report.json
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "src" / "framework" / "Dataset" / "6_OPT_5000"
if str(DATASET_DIR) not in sys.path:
    sys.path.insert(0, str(DATASET_DIR))
from MyDataLoader import attr_names, get_features, MAE  # noqa: E402

# The original framework consumes DSP/LUT/BRAM/WNS.  FF is trained as an
# additional reporting model so the resource plan can account for the
# peripheral/register cost without changing the framework's 3-D DP state.
TARGETS = ["DSP", "LUT", "BRAM", "WNS", "FF"]
GROUPS = [("FP", False, False), ("FP", False, True), ("FP", True, False),
          ("FP", True, True), ("KP", False, False), ("KP", False, True)]
CELL_FIELDS = ["k", "icol", "irow", "ich", "och", "max_pool", "abit", "wbit", "obit",
               "kp", "np", "gb", "w_sep", "a_sep", "simd", "pe", "actp", "kpf"]


def cell_key(cfg: dict):
    # Keep groups one-dimensional for sklearn's GroupShuffleSplit.
    return "|".join(str(cfg.get(k)) for k in CELL_FIELDS)


def shape_key(cfg: dict):
    return (cfg.get("k"), cfg.get("irow"), cfg.get("icol"), cfg.get("ich"),
            cfg.get("och"), cfg.get("max_pool"))


def load_merged(base, augment):
    merged = {}
    with open(base, encoding="utf-8") as f:
        for k, v in json.load(f).items():
            merged[f"base:{k}"] = v
    aug_paths = []
    if augment:
        if isinstance(augment, (list, tuple)):
            aug_paths = [pathlib.Path(p) for p in augment if p]
        else:
            aug_paths = [pathlib.Path(augment)]
    added = 0
    for p in aug_paths:
        p = pathlib.Path(p).resolve()
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            aug = json.load(f)
        for i, (_, v) in enumerate(aug.items()):
            sr = v.get("Syn_Res")
            if not sr:
                continue
            cfg = v.get("Config") or {}
            typ = v.get("Type") or {}
            # Some early collector files stored Config/Type flattened; accept that too.
            if not typ and "Packing" in v:
                typ = {"Packing": v.get("Packing"), "DW": v.get("DW"),
                       "LUT": v.get("LUT"), "Latency": v.get("Latency")}
            if not cfg and "k" in v:
                cfg = {k: v[k] for k in attr_names if k in v}
            item = {"Type": typ, "Config": cfg, "Syn_Res": sr}
            sample_name = v.get("_meta", {}).get("sample_name")
            key = f"aug:{sample_name}" if sample_name else f"aug:{p.name}:{i}"
            if key not in merged:
                added += 1
            merged[key] = item
    return merged, added


def group_samples(merged, packing, dw, lut):
    rows = []
    for name, v in merged.items():
        t = v.get("Type", {})
        sr = v.get("Syn_Res")
        if sr is None:
            continue
        if t.get("Packing") != packing or bool(t.get("DW")) != bool(dw) or bool(t.get("LUT")) != bool(lut):
            continue
        if int(sr.get("timing", {}).get("PipelineII", 0)) != 1:
            continue
        cfg = v.get("Config", {})
        x = get_features(cfg, float(t.get("Latency", 0.0)))
        y = [sr["resources"]["DSP"], sr["resources"]["LUT"],
             sr["resources"]["BRAM"], sr["timing"]["AchievedClockPeriod"],
             sr["resources"].get("FF", 0)]
        rows.append({"name": name, "cfg": cfg, "x": x, "y": y,
                     "cell": cell_key(cfg), "shape": shape_key(cfg),
                     "source": "aug" if name.startswith("aug:") else "base"})
    return rows


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.maximum(np.asarray(y_pred).reshape(-1), 0.0)
    ratio = (y_true + 1e-9) / (y_pred + 1e-9)
    under = (y_true - y_pred) / (y_true + 1e-9)
    return {
        "n": int(len(y_true)),
        "mae": float(MAE(y_pred, y_true)),
        "median_ratio_actual_over_pred": float(np.median(ratio)),
        "p95_ratio_actual_over_pred": float(np.percentile(ratio, 95)),
        "median_underline": float(np.median(under)),
        "p95_underline": float(np.percentile(under, 95)),
        "mean_pred": float(np.mean(y_pred)),
        "mean_actual": float(np.mean(y_true)),
    }


def train_group(rows, out_dir, seed):
    if not rows:
        return {"error": "no samples"}
    X = np.asarray([r["x"] for r in rows], dtype=float)
    Y = np.asarray([r["y"] for r in rows], dtype=float)
    groups = [r["cell"] for r in rows]
    idx = np.arange(len(rows))
    report = {
        "samples": len(rows),
        "sources": dict(Counter(r["source"] for r in rows)),
        "unique_cells": len(set(groups)),
        "shape_counts": {str(k): v for k, v in Counter(r["shape"] for r in rows).items()},
    }
    # Original random split, for compatibility with the framework training script.
    try:
        tr, te = train_test_split(idx, test_size=0.2, random_state=42)
        report["random_split"] = train_test_split_metrics(X, Y, tr, te)
    except Exception as e:
        report["random_split_error"] = str(e)
    # Whole-cell holdout: measures extrapolation to unseen configuration cells.
    unique_groups = set(groups)
    if len(unique_groups) >= 5:
        try:
            gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            tr, te = next(gss.split(idx, groups=groups))
            report["cell_holdout"] = train_test_split_metrics(X, Y, tr, te)
        except Exception as e:
            report["cell_holdout_error"] = str(e)
    else:
        report["cell_holdout"] = {"skipped": f"only {len(unique_groups)} unique cells"}

    # Ensure output group directory exists and train the final pipelines on all
    # available rows (the original framework loader has the same pickle names).
    out_dir.mkdir(parents=True, exist_ok=True)
    for j, target in enumerate(TARGETS):
        pipe = make_pipeline(StandardScaler(), XGBRegressor(
            learning_rate=0.1, max_depth=8, subsample=0.8, reg_lambda=8.0,
            n_estimators=200))
        pipe.fit(X, Y[:, j])
        with open(out_dir / f"BRR_{target}.pkl", "wb") as f:
            pickle.dump(pipe, f)
    report["trained_on"] = "all merged samples"
    return report


def train_test_split_metrics(X, Y, tr, te):
    out = {"train_n": int(len(tr)), "test_n": int(len(te))}
    # Note: TARGETS = DSP, LUT, BRAM, WNS (renamed from the framework's
    # AchievedClockPeriod column), FF.
    for j, target in enumerate(TARGETS):
        pipe = make_pipeline(StandardScaler(), XGBRegressor(
            learning_rate=0.1, max_depth=8, subsample=0.8, reg_lambda=8.0,
            n_estimators=200))
        pipe.fit(X[tr], Y[tr, j])
        pred = np.maximum(pipe.predict(X[te]), 0.0)
        out[target] = metrics(Y[te, j], pred)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default=str(DATASET_DIR / "data_s0_n5000.json"))
    p.add_argument("--augment", action="append", default=[],
                   help="augmented_samples JSON; repeat the flag for multiple batches")
    p.add_argument("--outdir", default=str(ROOT / "runs" / "predictors_augmented"))
    p.add_argument("--report", default="")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    base = pathlib.Path(args.base).resolve()
    aug = [pathlib.Path(a).resolve() for a in args.augment] if args.augment else []
    outdir = pathlib.Path(args.outdir).resolve()
    report_path = pathlib.Path(args.report).resolve() if args.report else outdir / "retrain_report.json"
    merged, added = load_merged(base, aug)
    summary = {
        "schema": "mixq_predictor_retrain_coverage_v1",
        "base_dataset": str(base),
        "augmented_files": [str(x) for x in aug] if aug else [],
        "base_count": sum(1 for k in merged if k.startswith("base:")),
        "augmented_with_syn": added,
        "note": "Targets named WNS are actually AchievedClockPeriod, same as original framework; FF is an extra reporting model.",
        "groups": {},
    }
    for (packing, dw, lut) in GROUPS:
        rows = group_samples(merged, packing, dw, lut)
        gkey = f"{packing}_{dw}_{lut}"
        gdir = outdir / gkey
        print(f"=== {gkey}: {len(rows)} samples ===")
        report = train_group(rows, gdir, args.seed)
        summary["groups"][gkey] = report
        print(json.dumps(report, indent=2, ensure_ascii=False))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {report_path}")


if __name__ == "__main__":
    main()
