"""Small, dependency-free parser for Vitis/Vivado HLS csynth reports.

Used by both the targeted-sample collector and the overhead calibration script
so report parsing does not depend on the framework's legacy XML layout (which
changed between Vivado HLS and Vitis HLS 2025.2).
"""
from __future__ import annotations

import json
import pathlib
import re
import sys


def parse_csynth_report(path: str | pathlib.Path) -> dict:
    text = pathlib.Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    resources = None
    header = None
    for i, line in enumerate(lines):
        if "|" in line and "BRAM" in line and "DSP" in line and "LUT" in line:
            header = [c.strip() for c in line.strip().strip("|").split("|")]
            # Locate the Total row in the table below the header.
            for row in lines[i + 1:i + 12]:
                if "Total" not in row:
                    continue
                cells = [c.strip() for c in row.strip().strip("|").split("|")]
                if len(cells) < len(header):
                    continue
                vals = {}
                for j, name in enumerate(header):
                    if j == 0 and name == "":
                        continue
                    raw = cells[j] if j < len(cells) else ""
                    m = re.search(r"-?\d+(?:\.\d+)?", raw.replace(",", ""))
                    vals[name] = float(m.group()) if m else raw
                resources = vals
                break
            if resources:
                break

    timing = {}
    m = re.search(
        r"ap_clk\s*\|\s*([0-9.]+)\s*ns\s*\|\s*([0-9.]+)\s*ns\s*\|\s*([0-9.]+)\s*ns",
        text,
    )
    if m:
        timing = {
            "TargetClockPeriod": float(m.group(1)),
            "AchievedClockPeriod": float(m.group(2)),
            "Uncertainty": float(m.group(3)),
        }

    def pick(keys):
        if not resources:
            return 0
        for k in keys:
            for name, val in resources.items():
                if k.lower() in name.lower():
                    try:
                        return int(round(float(val)))
                    except Exception:
                        pass
        return 0

    out = {
        "report": str(pathlib.Path(path).resolve()),
        "resources": {
            "DSP": pick(["DSP"]),
            "LUT": pick(["LUT"]),
            "FF": pick(["FF"]),
            "BRAM": pick(["BRAM"]),
            "URAM": pick(["URAM"]),
        },
        "timing": timing,
        "raw_total": resources,
        "PipelineII": 1,  # top-level dataflow samples are generated under II=1 configs
    }
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: hls_report.py <csynth.rpt>")
    print(json.dumps(parse_csynth_report(sys.argv[1]), indent=2, ensure_ascii=False))
