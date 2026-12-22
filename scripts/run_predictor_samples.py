"""Generate and synthesize targeted single-layer HLS samples.

The samples come from scripts/predictor_coverage.py targets.  Every sample is
materialized with the original framework Gen_Opt_Samples generator (pseudo
weights, framework opt template, framework HLS_Templates) and then synthesized
with Vitis HLS.  The resulting real csynth report is converted to the same
Syn_Res schema used by Dataset/6_OPT_5000/data_s0_n5000.json, so the existing
MyDataLoader can consume the merged dataset without changing the framework
data format.

Example:
  python scripts/run_predictor_samples.py --targets runs/predictor_augmentation/targets.json \
      --workdir runs/predictor_augmentation --limit 4

Only a working generator/collector is provided here; run the batch on a
machine with Vitis HLS installed to actually add labels.  The script never
hard-codes model-H layer constants: targets are read from the manifest.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

INVOKE_CWD = pathlib.Path.cwd()
ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
FRAMEWORK = ROOT / "src" / "framework"
SAMPLING = FRAMEWORK / "Sampling"
TEMPLATE = FRAMEWORK / "HLS_Templates"
DEFAULT_VPP = r"D:\AMDDesignTools2\2025.2\Vitis\bin\v++.bat"

for p in (SCRIPTS, SAMPLING, FRAMEWORK / "Generator" / "cwru2ch",
          FRAMEWORK / "DSP_explorer", FRAMEWORK / "Opt_Definition"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from hls_report import parse_csynth_report  # noqa: E402


def make_config(sample_dir: pathlib.Path, name: str, part: str, latency: float) -> pathlib.Path:
    src = sample_dir / "src"
    cfg = sample_dir / f"{name}_hls.cfg"
    cfg.write_text(
        f"part={part}\n\n"
        "[hls]\n"
        "flow_target=vivado\n"
        "package.output.format=ip_catalog\n"
        "package.output.syn=false\n"
        f"clock={latency}ns\n"
        "syn.top=conv_operator\n"
        f"syn.file={(src / 'conv_layer.cpp').as_posix()}\n"
        f"syn.file={(src / 'config.h').as_posix()}\n"
        f"syn.file={(src / 'weights.hpp').as_posix()}\n"
        f"syn.cflags=-I {TEMPLATE.as_posix()}\n",
        encoding="utf-8",
    )
    return cfg


def run_vitis(sample_dir: pathlib.Path, cfg: pathlib.Path, vpp: str,
              settings: str, timeout: int):
    work = sample_dir / "csynth"
    work.mkdir(exist_ok=True)
    log = sample_dir / "vitis_hls.log"
    wrapper = sample_dir / "run_vitis.bat"
    call_settings = f'call "{settings}" >nul\r\n' if settings and pathlib.Path(settings).is_file() else ""
    wrapper.write_text(
        "@echo off\r\n" + call_settings +
        f'"{vpp}" -c --mode hls --config "{cfg}" --work_dir "{work}"\r\n',
        encoding="ascii",
    )
    with open(log, "ab") as f:
        f.write(f"\n===== {time.ctime()} =====\n".encode())
        p = subprocess.run(["cmd.exe", "/c", str(wrapper)], cwd=str(sample_dir),
                           stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    return p.returncode, log, work


def find_report(work: pathlib.Path, name: str):
    # Vitis 2025 vip flow: <work>/hls/syn/report/<top>_csynth.rpt
    candidates = list(work.rglob(f"{name}_csynth.rpt"))
    if not candidates:
        candidates = list(work.rglob("*_csynth.rpt"))
    return candidates[0] if candidates else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--targets", required=True)
    p.add_argument("--workdir", default=str(ROOT / "runs" / "predictor_augmentation"))
    p.add_argument("--vpp", default=DEFAULT_VPP)
    p.add_argument("--part", default="xczu3eg-sbva484-1-e")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--sample-name", default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--generate-only", action="store_true")
    p.add_argument("--timeout", type=int, default=7200)
    p.add_argument("--out", default="")
    args = p.parse_args()
    def _resolve(value):
        q = pathlib.Path(value)
        return q.resolve() if q.is_absolute() else (INVOKE_CWD / q).resolve()

    targets_path = _resolve(args.targets)
    workdir = _resolve(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out_path = _resolve(args.out) if args.out else workdir / "augmented_samples.json"
    vpp = _resolve(args.vpp)
    settings = str(pathlib.Path(vpp).parent.parent / "settings64.bat")

    import Gen_Opt_Samples as G
    manifest = json.loads(targets_path.read_text(encoding="utf-8"))
    samples = manifest.get("samples", [])
    if args.sample_name:
        samples = [s for s in samples if s.get("_meta", {}).get("sample_name") == args.sample_name]
    if args.start:
        samples = samples[args.start:]
    if args.limit:
        samples = samples[:args.limit]
    if not samples:
        raise SystemExit("No target samples selected")

    gen_root = workdir / "generated"
    gen_root.mkdir(exist_ok=True)
    results = {}
    if args.resume and out_path.exists():
        try:
            results = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            results = {}

    total = len(samples)
    for idx, sample in enumerate(samples, 1):
        meta = sample.get("_meta", {})
        name = meta.get("sample_name") or f"sample_{idx:05d}"
        out_key = str(gen_root / name)
        sample_dir = gen_root / name
        if args.resume and out_key in results and results[out_key].get("Syn_Res"):
            print(f"[{idx}/{total}] skip {name} (already synthesized)")
            continue
        print(f"[{idx}/{total}] {name} -> {sample_dir}")
        base = {"Type": sample["Type"], "Config": sample["Config"]}
        if args.resume and not args.generate_only and (sample_dir / "csynth").exists():
            existing_report = find_report(sample_dir / "csynth", "conv_operator")
            if existing_report:
                parsed_existing = parse_csynth_report(existing_report)
                res = parsed_existing["resources"]
                timing = parsed_existing["timing"]
                results[out_key] = {
                    "Type": base["Type"], "Config": base["Config"], "_meta": meta,
                    "Syn_Res": {
                        "resources": {"DSP": res["DSP"], "LUT": res["LUT"],
                                      "FF": res["FF"], "BRAM": res["BRAM"], "URAM": res["URAM"]},
                        "timing": {
                            "TargetClockPeriod": timing.get("TargetClockPeriod", sample["Type"]["Latency"]),
                            "AchievedClockPeriod": timing.get("AchievedClockPeriod", 0.0),
                            "PipelineII": parsed_existing.get("PipelineII", 1),
                        },
                    },
                    "_hc": 0, "_log": str(sample_dir / "vitis_hls.log"),
                    "_recovered": True,
                }
                out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"  recovered existing report: {existing_report}")
                continue
        # Do not overwrite an existing generated sample on resume.
        if not (sample_dir / "src" / "conv_layer.cpp").exists():
            try:
                G.gen_pseudo_opt(gen_root, TEMPLATE, name, base)
            except Exception as e:
                print(f"  GEN FAIL: {type(e).__name__}: {e}")
                results[out_key] = {"Type": base["Type"], "Config": base["Config"],
                                    "_meta": meta, "Syn_Res": None,
                                    "_error": f"gen: {type(e).__name__}: {e}"}
                out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
                continue
        if args.generate_only:
            results[out_key] = {"Type": base["Type"], "Config": base["Config"],
                                "_meta": meta, "Syn_Res": None, "_generated": True}
            out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
            continue
        cfg = make_config(sample_dir, name, args.part, float(sample["Type"]["Latency"]))
        rc, log, hls_work = run_vitis(sample_dir, cfg, vpp, settings, args.timeout)
        # The framework samples synthesize the single-operator top `conv_operator`.
        report = find_report(hls_work, "conv_operator")
        entry = {"Type": base["Type"], "Config": base["Config"], "_meta": meta,
                 "Syn_Res": None, "_hc": rc, "_log": str(log)}
        if report:
            parsed = parse_csynth_report(report)
            res = parsed["resources"]
            timing = parsed["timing"]
            entry["Syn_Res"] = {
                "resources": {"DSP": res["DSP"], "LUT": res["LUT"],
                              "FF": res["FF"], "BRAM": res["BRAM"], "URAM": res["URAM"]},
                "timing": {
                    "TargetClockPeriod": timing.get("TargetClockPeriod", sample["Type"]["Latency"]),
                    "AchievedClockPeriod": timing.get("AchievedClockPeriod", 0.0),
                    "PipelineII": parsed.get("PipelineII", 1),
                },
            }
        else:
            entry["_error"] = "no csynth report found"
        results[out_key] = entry
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  done hc={rc} report={'yes' if report else 'no'}")

    print(f"wrote {out_path} with {len(results)} entries")


if __name__ == "__main__":
    os.chdir(SAMPLING)
    main()
