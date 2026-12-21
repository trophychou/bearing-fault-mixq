"""Calibrate a generic safety factor for unmodelled accelerator-level overhead.

The MixQ DP resource predictors model a single generated layer operator.  A
complete accelerator also contains inter-layer streaming FIFOs, top-level
control and any per-design glue which is not part of a per-layer feature
vector.  Instead of hard-coding a factor for one design, this script records
full-accelerator synthesis cases (actual csynth report vs. the raw sum of the
layer predictions in dp_resource_plan.json) and fits a conservative factor:

    factor[resource] = max(1.0,
                           max_cases(actual / predicted_sum),
                           p95(actual / predicted) from predictor validation)

The resulting JSON is consumed by scripts/Generate_HLS_DP.py to reduce the DP
budgets before search, so the DP's own objective and 3-D state remain the paper
framework's, while the final selected configuration respects the real budget.
The default calibration uses only complete-accelerator synthesis cases, with
a small default margin for DP step quantization.  The
single-layer hold-out p95 ratios are recorded as diagnostics, and can be
included with --use-validation-p95 for an intentionally extra-conservative
budget; using the worst per-layer p95 over all groups by default would
double-count the residual error already measured by the full-design cases.

Usage:
  # add a complete accelerator synthesis result
  python scripts/resource_calibration.py add-case --name design_name \
      --report <top>_csynth.rpt --plan <dp_resource_plan.json>

  # fit factors after collecting cases and validation metrics
  python scripts/resource_calibration.py fit \
      --validation runs/predictors_augmented/retrain_report.json
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
from hls_report import parse_csynth_report  # noqa: E402

RESOURCES = ["DSP", "LUT", "BRAM", "FF"]
DEFAULT_CASES = ROOT / "calibration" / "calibration_cases.json"
DEFAULT_OUT = ROOT / "calibration" / "resource_calibration.json"


def _plan_prediction(plan: dict) -> dict:
    if "raw_prediction" in plan:
        return plan["raw_prediction"]
    if "total_prediction" in plan:
        return plan["total_prediction"]
    if "totals" in plan:
        return plan["totals"]
    if "prediction" in plan:
        return plan["prediction"]
    raise ValueError("plan file has no raw_prediction/total_prediction field")


def add_case(args):
    cases_path = pathlib.Path(args.cases).resolve()
    cases = {"schema": "mixq_calibration_cases_v1", "cases": []}
    if cases_path.exists():
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
    report = parse_csynth_report(pathlib.Path(args.report).resolve())
    plan_path = pathlib.Path(args.plan).resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    pred = _plan_prediction(plan)
    actual = report["resources"]
    case = {
        "name": args.name,
        "report": str(report["report"]),
        "plan": str(plan_path),
        "actual": {k: float(actual.get(k, 0)) for k in RESOURCES},
        "predicted_sum": {k: float(pred.get(k, 0)) for k in RESOURCES},
        "plan_estimated_after_calibration": plan.get("estimated_after_calibration"),
        "timing": report.get("timing", {}),
    }
    case["ratio_actual_over_pred"] = {
        k: (case["actual"][k] / case["predicted_sum"][k])
        if case["predicted_sum"][k] > 0 else None
        for k in RESOURCES
    }
    cases["cases"] = [c for c in cases.get("cases", []) if c.get("name") != args.name]
    cases["cases"].append(case)
    cases_path.parent.mkdir(parents=True, exist_ok=True)
    cases_path.write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {cases_path}: {case}")
    return cases


def validation_p95(validation_path):
    """Return the largest held-out actual/pred p95 per resource over groups."""
    result = {}
    if not validation_path or not pathlib.Path(validation_path).exists():
        return result
    data = json.loads(pathlib.Path(validation_path).read_text(encoding="utf-8"))
    for resource in RESOURCES:
        vals = []
        for g, group in data.get("groups", {}).items():
            for split in ("cell_holdout", "random_split"):
                metric = group.get(split, {}).get(resource)
                if isinstance(metric, dict):
                    vals.append(float(metric.get("p95_ratio_actual_over_pred", 1.0)))
        if vals:
            result[resource] = max(vals)
    return result


def fit(args):
    cases_path = pathlib.Path(args.cases).resolve()
    cases = []
    if cases_path.exists():
        cases = json.loads(cases_path.read_text(encoding="utf-8")).get("cases", [])
    validation = validation_p95(args.validation)
    margin = max(0.0, float(getattr(args, "margin", 0.0)))
    factors = {}
    sources = {}
    for resource in RESOURCES:
        ratios = [c["ratio_actual_over_pred"][resource] for c in cases
                  if c.get("ratio_actual_over_pred", {}).get(resource) is not None]
        case_scale = max(ratios) if ratios else 1.0
        val_scale = validation.get(resource, 1.0)
        factor = max(1.0, case_scale)
        if getattr(args, "use_validation_p95", False):
            factor = max(factor, val_scale)
        factor *= (1.0 + margin)
        factors[resource] = float(factor)
        sources[resource] = {
            "max_case_ratio": float(case_scale),
            "validation_p95_ratio": float(val_scale),
            "validation_used_in_factor": bool(getattr(args, "use_validation_p95", False)),
            "margin": margin,
            "n_cases": len(ratios),
        }
    out = {
        "schema": "mixq_resource_calibration_v1",
        "generated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        "policy": (
            "factor = max(1, max_cases(actual/predicted_sum))"
            + (" and max_groups(validation p95 actual/pred)"
               if getattr(args, "use_validation_p95", False) else
               " (validation p95 stored for diagnostics only)")
            + f", then multiplied by (1 + margin={margin:.4f})"
        ),
        "margin": margin,
        "cases_file": str(cases_path) if cases else None,
        "validation_file": str(pathlib.Path(args.validation).resolve()) if args.validation else None,
        "factors": factors,
        "sources": sources,
        "notes": [
            "WNS in the framework's target name is actually AchievedClockPeriod in the dataset; it is not a resource.",
            "FF is an extra reporting model trained alongside the framework's DSP/LUT/BRAM/WNS predictors.",
            "The factor is applied only to DP budget reservation; the framework 3-D DP and latency objective are unchanged.",
        ],
    }
    out_path = pathlib.Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_path}")
    print(json.dumps(out["factors"], indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add-case")
    a.add_argument("--name", required=True)
    a.add_argument("--report", required=True)
    a.add_argument("--plan", required=True)
    a.add_argument("--cases", default=str(DEFAULT_CASES))
    a.set_defaults(func=add_case)
    f = sub.add_parser("fit")
    f.add_argument("--cases", default=str(DEFAULT_CASES))
    f.add_argument("--validation", default="")
    f.add_argument("--use-validation-p95", action="store_true",
                   help="also use the worst per-group validation p95 ratio; "
                        "normally unnecessary because complete-design cases "
                        "already include the residual model error")
    f.add_argument("--margin", type=float, default=0.02,
                   help="extra multiplicative safety margin (default 0.02) for "
                        "DP step rounding and unseen designs; 0 disables")
    f.add_argument("--out", default=str(DEFAULT_OUT))
    f.set_defaults(func=fit)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
