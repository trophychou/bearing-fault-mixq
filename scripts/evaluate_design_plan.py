"""Write a dp_resource_plan.json for an already-generated HLS accelerator.

Used to calibrate the generic periphery/interface reserve from existing full
accelerator synthesis reports.  The layer selections are read from the saved
model_param.pkl (the same object Generate_HLS_DP.py saves after DP).  By
default all layers are treated as DSP implementations (matching the project's
MIXQ_DISABLE_LUT=1 runs); pass --allow-lut to infer LUT=True from the saved
models when available.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
FW = ROOT / "src" / "framework"
for p in (SCRIPTS, ROOT / "src", FW / "Generator" / "DAC_SDC",
          FW / "Generator", FW / "DSP_explorer", FW / "Opt_Definition"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from Generate_HLS_DP import RESOURCES, _predict_layer_plan, resolve_opt  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hls-dir", required=True,
                    help="directory containing model_param.pkl")
    ap.add_argument("--pred-path", required=True,
                    help="predictor root (e.g. runs/predictors_augmented)")
    ap.add_argument("--out", required=True, help="output plan JSON")
    ap.add_argument("--cycle", type=float, default=4.0)
    ap.add_argument("--allow-lut", action="store_true")
    args = ap.parse_args()
    hls_dir = pathlib.Path(args.hls_dir).resolve()
    pred_path = pathlib.Path(args.pred_path).resolve()
    model_param = torch.load(hls_dir / "model_param.pkl", map_location="cpu",
                             weights_only=False)
    layers = []
    totals = {k: 0.0 for k in RESOURCES}
    for i, conv in enumerate(model_param):
        last = i == len(model_param) - 1
        if last:
            packing, dw, lut = "Kernel_Packing", False, False
        else:
            dw = conv.w.shape[1] == 1 and conv.ich != 1
            packing = "Kernel_Packing" if getattr(conv, "pack_flag", None) is not None else "Filter_Packing"
            lut = False
        if args.allow_lut:
            lut = bool(getattr(conv, "lut", False))
        opt = resolve_opt(conv, packing, dw, lut, Last=last)
        simd, pe, actp, kpf = (int(getattr(conv, x, 1)) for x in ("simd", "pe", "actp", "kpf"))
        pred = _predict_layer_plan(opt, conv, pred_path, packing, dw, lut,
                                   simd, pe, actp, kpf)
        for k in RESOURCES:
            totals[k] += pred.get(k, 0.0)
        layers.append({
            "layer": i, "packing": packing, "dw": bool(dw), "lut": bool(lut),
            "last_1x1": last, "k": int(getattr(conv, "k", 1)),
            "in_row": int(getattr(conv, "irow", 0)), "in_col": int(getattr(conv, "icol", 0)),
            "in_ch": int(getattr(conv, "ich", 0)), "out_ch": int(getattr(conv, "och", 0)),
            "max_pool": bool(getattr(conv, "max_pool", False)),
            "abit": int(getattr(conv, "abit", 0)), "wbit": int(getattr(conv, "wbit", 0)),
            "obit": int(getattr(conv, "obit", 32)),
            "simd": simd, "pe": pe, "actp": actp, "kpf": kpf,
            "predicted": pred,
        })
    plan = {
        "schema": "mixq_dp_resource_plan_v1",
        "predictor_path": str(pred_path),
        "source_hls_dir": str(hls_dir),
        "budgets": {"raw": {}, "dp_search_budget_effective": {}},
        "calibration": {"factors": {k: 1.0 for k in RESOURCES}, "policy": "evaluation-only"},
        "layers": layers,
        "raw_prediction": totals,
        "estimated_after_calibration": dict(totals),
        "rounding_steps": {},
        "note": "Reconstructed from model_param.pkl for calibration; layer selections are stored attributes.",
    }
    out = pathlib.Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
