"""Audit and extend predictor training coverage without hard-coding model H.

This script is deliberately generic: it derives the list of cells that the
current fixed-bit model needs, checks how many existing training samples have
the same configuration cell, and can generate a target manifest for targeted
HLS sample collection.  A cell is the discrete operator configuration that
determines whether a tree-ensemble resource predictor has seen comparable
shapes/bit-widths/packing choices.  Continuous derived fields such as
lshift/incbit/biasbit are intentionally excluded from the cell key.

Usage:
    python scripts/predictor_coverage.py audit
    python scripts/predictor_coverage.py targets --out D:/AITemp/predictor_augmentation/targets.json

The script only *plans* targeted sampling by default.  Use
``scripts/run_predictor_samples.py`` to run Vitis HLS on the generated
manifest and collect real Syn_Res labels.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import sys
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
FRAMEWORK = SRC / "framework"
SAMPLING = FRAMEWORK / "Sampling"
DEFAULT_DATA = FRAMEWORK / "Dataset" / "6_OPT_5000" / "data_s0_n5000.json"

for p in (SRC, ROOT / "scripts", SAMPLING,
          FRAMEWORK / "Generator" / "DAC_SDC",
          FRAMEWORK / "Generator",
          FRAMEWORK / "DSP_explorer",
          FRAMEWORK / "Opt_Definition"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

CELL_KEYS = ("Packing", "DW", "LUT", "k", "irow", "icol", "ich", "och",
             "max_pool", "abit", "wbit", "obit")


def sample_cell(sample: dict) -> dict:
    typ, cfg = sample["Type"], sample["Config"]
    cell = {
        "Packing": typ["Packing"],
        "DW": bool(typ["DW"]),
        "LUT": bool(typ["LUT"]),
    }
    for key in CELL_KEYS[3:]:
        cell[key] = cfg.get(key)
    return cell


def cell_id(cell: dict) -> str:
    return "|".join(f"{k}={cell[k]}" for k in CELL_KEYS)


def norm_cell(cell: dict) -> tuple:
    out = []
    for key in CELL_KEYS:
        val = cell.get(key)
        if key in ("DW", "LUT", "max_pool"):
            val = bool(val)
        elif key in ("k", "irow", "icol", "ich", "och", "abit", "wbit", "obit"):
            val = int(val) if val is not None else None
        out.append(val)
    return tuple(out)


def dataset_counts(path: pathlib.Path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    valid = [s for s in data.values() if s.get("Syn_Res") is not None]
    counts = Counter(norm_cell(sample_cell(s)) for s in valid)
    by_group = Counter()
    by_shape = defaultdict(Counter)
    for s in valid:
        typ = s["Type"]
        group = (typ["Packing"], bool(typ["DW"]), bool(typ["LUT"]))
        by_group[group] += 1
        cfg = s["Config"]
        if cfg.get("k") == 3 and not typ["DW"]:
            by_shape[group][(cfg.get("irow"), cfg.get("icol"))] += 1
    return data, valid, counts, by_group, by_shape


def model_layers(checkpoint: str, input_shape):
    import torch
    import Generate_HLS as gh
    from specnet.model import BearingFixQ

    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    params = dict(payload.get("model_params", {}))
    params.pop("model", None)
    model = BearingFixQ(**params)
    model.load_state_dict(payload["model"])
    model.eval()
    gh.model = model
    old_cwd = os.getcwd()
    os.chdir(gh.DAC_DIR)
    try:
        layers = gh.extract_model(list(input_shape))
    finally:
        os.chdir(old_cwd)
    # extract_model sets max_pool on the layer when a pooling module is seen.
    out = []
    for i, conv in enumerate(layers):
        out.append({
            "layer": i,
            "k": int(conv.k),
            "irow": int(conv.irow),
            "icol": int(conv.icol),
            "ich": int(conv.ich),
            "och": int(conv.och),
            "max_pool": bool(getattr(conv, "max_pool", False)),
            "abit": int(conv.abit),
            "wbit": int(conv.wbit),
            "obit": int(getattr(conv, "obit", 32)),
            "last": i == len(layers) - 1,
        })
    return out


def make_targets(layers, families, latencies, count_per_cell, seed):
    """Create cells and target config entries for regular (non-1x1) layers.

    The last layer uses the framework's dedicated Conv1x1 template.  Its
    predictor is part of the same pipeline, but it has a different template and
    channel ratio (64->4) which the generic sampling constraints reject.  We
    therefore mark it explicitly as outside this regular-conv manifest; a
    separate, template-faithful sampler is required for it and is deliberately
    not faked by reusing FP/KP samples.
    """
    cells = []
    for layer in layers:
        if layer["last"]:
            continue
        for family in families:
            packing, dw_s, lut_s = family.split("_")
            DW, LUT = bool(int(dw_s)), bool(int(lut_s))
            if DW and layer["ich"] != 1:
                continue
            if LUT and (layer["abit"] > 4 or layer["wbit"] > 4):
                continue
            for latency in latencies:
                cell = {
                    "Packing": packing, "DW": DW, "LUT": LUT,
                    "k": layer["k"], "irow": layer["irow"], "icol": layer["icol"],
                    "ich": layer["ich"], "och": layer["och"],
                    "max_pool": layer["max_pool"],
                    "abit": layer["abit"], "wbit": layer["wbit"], "obit": layer["obit"],
                    "latency": float(latency),
                    "layer": layer["layer"], "count": int(count_per_cell),
                }
                cell["cell_id"] = f"L{layer['layer']}_{family}_lat{latency}"
                cells.append(cell)
    return cells


def generate_configs_for_cell(cell, required, attempts=200000):
    """Use the framework Random_Opt sampler under temporary candidate lists.

    Only discrete candidate variables are constrained; all arithmetic/template
    constraints and packing lookup remain the original framework's.  This is a
    sampling-coverage fix, not a change to the operator model.
    """
    import Sampling as S

    names = ["candidate_Packing", "candidate_DW", "candidate_LUT", "candidate_K",
             "candidate_W", "candidate_CH", "candidate_POOL", "candidate_BIT",
             "candidate_latency", "candidate_lshift"]
    saved = {n: getattr(S, n) for n in names}
    S.candidate_Packing = [cell["Packing"]]
    S.candidate_DW = [bool(cell["DW"])]
    S.candidate_LUT = [bool(cell["LUT"])]
    S.candidate_K = [int(cell["k"])]
    S.candidate_W = sorted({int(cell["irow"]), int(cell["icol"])})
    S.candidate_CH = sorted({int(cell["ich"]), int(cell["och"])})
    S.candidate_POOL = [bool(cell["max_pool"])]
    S.candidate_BIT = sorted({int(cell["abit"]), int(cell["wbit"]), int(cell["obit"])})
    S.candidate_latency = [float(cell["latency"])]
    S.candidate_lshift = list(range(4, 17))

    out = []
    seen = set()
    try:
        for _ in range(attempts):
            if len(out) >= required:
                break
            try:
                flag, conv, Packing, DW, LUT, attr_vec, latency = S.Random_Opt()
            except Exception:
                continue
            if not flag:
                continue
            got = {
                "Packing": Packing, "DW": bool(DW), "LUT": bool(LUT),
                "k": int(conv.k), "irow": int(conv.irow), "icol": int(conv.icol),
                "ich": int(conv.ich), "och": int(conv.och),
                "max_pool": bool(conv.max_pool), "abit": int(conv.abit),
                "wbit": int(conv.wbit), "obit": int(conv.obit),
            }
            if got != {k: cell[k] for k in CELL_KEYS}:
                continue
            cfg = {}
            for attr in S.attr_names:
                if hasattr(conv, attr):
                    val = getattr(conv, attr)
                    try:
                        import numpy as np
                        if isinstance(val, np.integer):
                            val = int(val)
                        elif isinstance(val, np.bool_):
                            val = bool(val)
                    except Exception:
                        pass
                    cfg[attr] = val
            # Include every sampled Config field (parallelism, packing factors,
            # quantizer fields, etc.) in uniqueness.  Keeping only lshift/incbit/
            # biasbit here would silently collapse genuinely different parallel
            # designs into one sample when count > 1.
            uniq = tuple((k, repr(cfg.get(k))) for k in sorted(cfg))
            if uniq in seen:
                continue
            seen.add(uniq)
            out.append({
                "Type": {"Packing": Packing, "LUT": bool(LUT), "DW": bool(DW),
                         "Latency": float(latency)},
                "Config": cfg,
                "_meta": {"cell_id": cell["cell_id"], "layer": cell["layer"]},
            })
    finally:
        for n, v in saved.items():
            setattr(S, n, v)
    return out


def cmd_audit(args):
    data, valid, counts, by_group, by_shape = dataset_counts(pathlib.Path(args.data))
    print(f"dataset={args.data} entries={len(data)} valid={len(valid)}")
    print("groups:")
    for g, n in sorted(by_group.items()):
        tiny = {str(sz): by_shape[g][sz] for sz in [(32, 32), (16, 16), (8, 8), (4, 4), (2, 2)]}
        print(f"  {g}: {n} samples; k=3 shape counts(32/16/8/4/2)={tiny}")
    if args.checkpoint:
        layers = model_layers(args.checkpoint, args.input_shape)
        missing = 0
        print("target cells:")
        for layer in layers:
            if layer["last"]:
                print(f"  L{layer['layer']} LAST 1x1 template (separate from regular sampling)")
                continue
            for family in args.families.split(","):
                pk, dw_s, lut_s = family.split("_")
                cell = {"Packing": pk, "DW": bool(int(dw_s)), "LUT": bool(int(lut_s)),
                        **{k: layer[k] for k in CELL_KEYS[3:]}}
                n = counts.get(norm_cell(cell), 0)
                if n == 0:
                    missing += 1
                print(f"  L{layer['layer']} {family} {layer['irow']}x{layer['icol']} "
                      f"{layer['ich']}->{layer['och']} bits(a/w/o)="
                      f"{layer['abit']}/{layer['wbit']}/{layer['obit']} pool={layer['max_pool']} "
                      f"existing={n}")
        print(f"missing target cells (latency-independent): {missing}")
    if args.out:
        out = pathlib.Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "schema": "mixq_predictor_coverage_audit_v1",
            "dataset": str(pathlib.Path(args.data).resolve()),
            "entries": len(data), "valid": len(valid),
            "groups": {str(k): v for k, v in by_group.items()},
            "shape_counts": {str(g): {f"{k[0]}x{k[1]}": v for k, v in vv.items()}
                             for g, vv in by_shape.items()},
        }
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {out}")


def cmd_targets(args):
    layers = model_layers(args.checkpoint, args.input_shape)
    families = [x.strip() for x in args.families.split(",") if x.strip()]
    latencies = [float(x) for x in args.latencies.split(",") if x.strip()]
    cells = make_targets(layers, families, latencies, args.count, args.seed)
    targets = []
    random.seed(args.seed)
    import numpy as np
    np.random.seed(args.seed)
    random.seed(args.seed)
    for cell in cells:
        cfg_list = generate_configs_for_cell(cell, cell["count"], args.attempts)
        for n, sample in enumerate(cfg_list):
            sample["_meta"]["sample_name"] = f"S{len(targets):05d}_{cell['cell_id']}_{n:03d}"
            targets.append(sample)
        print(f"{cell['cell_id']}: generated {len(cfg_list)}/{cell['count']}")
    out = {
        "schema": "mixq_predictor_coverage_targets_v1",
        "checkpoint": str(pathlib.Path(args.checkpoint).resolve()),
        "input_shape": list(args.input_shape),
        "families": families, "latencies": latencies,
        "note_last_layer": "Last 1x1 head uses Conv1x1 template and is excluded from the regular-conv manifest on purpose.",
        "cells": cells,
        "samples": targets,
    }
    outpath = pathlib.Path(args.out)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {outpath}: {len(targets)} configs across {len(cells)} cells")


def cmd_gen(args):
    """Generate HLS project sources for selected target configs (no synth)."""
    import Gen_Opt_Samples as G
    manifest = json.loads(pathlib.Path(args.targets).read_text(encoding="utf-8"))
    samples = manifest["samples"]
    if args.limit:
        samples = samples[:args.limit]
    work = pathlib.Path(args.workdir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    template = pathlib.Path(args.template).resolve()
    gen_root = work / "generated"
    gen_root.mkdir(exist_ok=True)
    count = 0
    for sample in samples:
        name = sample["_meta"]["sample_name"]
        d = {"Type": sample["Type"], "Config": sample["Config"]}
        try:
            G.gen_pseudo_opt(gen_root, template, name, d)
            count += 1
        except Exception as e:
            print(f"GEN FAIL {name}: {type(e).__name__}: {e}")
    print(f"generated {count}/{len(samples)} under {gen_root}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    def common(sp):
        sp.add_argument("--data", default=str(DEFAULT_DATA))
        sp.add_argument("--checkpoint", default=str(ROOT / "runs" / "fixed_mixq" / "best_fixed.pth"))
        sp.add_argument("--input-shape", type=int, nargs=3, default=[2, 32, 32])
        sp.add_argument("--families", default="FP_0_0,FP_0_1,KP_0_0,KP_0_1")
    a = sub.add_parser("audit")
    common(a)
    a.add_argument("--out", default="")
    a.set_defaults(fn=cmd_audit)
    t = sub.add_parser("targets")
    common(t)
    t.add_argument("--latencies", default="4.0,10.0")
    t.add_argument("--count", type=int, default=4)
    t.add_argument("--attempts", type=int, default=200000)
    t.add_argument("--seed", type=int, default=20261221)
    t.add_argument("--out", default=r"D:\AITemp\predictor_augmentation\targets.json")
    t.set_defaults(fn=cmd_targets)
    g = sub.add_parser("gen")
    g.add_argument("--targets", required=True)
    g.add_argument("--workdir", default=r"D:\AITemp\predictor_augmentation")
    g.add_argument("--template", default=str(FRAMEWORK / "HLS_Templates"))
    g.add_argument("--limit", type=int, default=0)
    g.set_defaults(fn=cmd_gen)
    args = p.parse_args()
    invoke_cwd = pathlib.Path.cwd()
    # Resolve user-supplied paths against the invocation directory before
    # changing cwd for the framework's relative imports.
    for name in ("out", "targets", "workdir"):
        if getattr(args, name, None):
            val = pathlib.Path(getattr(args, name))
            if not val.is_absolute():
                setattr(args, name, str(invoke_cwd / val))
    for name in ("data", "checkpoint", "template"):
        if getattr(args, name, None):
            val = pathlib.Path(getattr(args, name))
            if not val.is_absolute():
                setattr(args, name, str(invoke_cwd / val))
    # The framework Sampling modules use relative imports from Sampling/.
    os.chdir(SAMPLING)
    args.fn(args)


if __name__ == "__main__":
    main()
