# Bearing Fault MixQ Accelerator (KV260)

This repository contains a complete, reproducible mixed-precision quantization and HLS accelerator flow for 4-class CWRU bearing fault diagnosis (`Normal`, `IR`, `OR`, `B`) using the AnyPackingNet MixActiv supernet and the MixQ_Gen_Accel DP/HLS framework.

All original framework code is vendored under `src/` without modifying the upstream checkouts. The project-specific scripts only adapt model/data paths and add the bearing task entry points.

## Layout

- `src/specnet/` — CWRU preprocessing windows, MixQ supernet/fixed model, file-level split utilities.
- `src/anypacking/` — local copies of AnyPackingNet quantized operators and DSP packing helpers.
- `src/framework/` — local copies of the MixQ_Gen_Accel DP search, HLS templates and BRR predictors.
- `scripts/` — dataset cache, split, supernet search, fixed-bit retraining, DP/HLS generation.
- `hls/cwru2ch_dp/` — final generated HLS sources (`accelerator.cpp`, `config.h`, `weights.hpp`, `model_param.pkl`).
- `hls/vivado_ws/kv260_cwru2ch/` — Vivado 2025.2 project, block design and exported `kv260_cwru2ch.xsa`.
- `runs/` — search/fixed checkpoints, reports and the file-level split.
- `board/in/infer_ip.py` — board-side UIO/AXI-DMA inference script.

## Environment

Python 3.12 with `torch==2.15.0+cpu`, `numpy==2.5.5`, `scipy==1.18.1` (use `.venv/Scripts/python.exe` in this workspace).
Vivado/Vitis 2025.2 is installed under `D:\AMDDesignTools2\2025.2`.

Intermediates and large run files are intentionally generated outside the repository (`D:\AITemp\sess_5dd4ece2` in this workspace).

## Dataset and split

Place the CWRU `.mat` files under `data/raw/CWRU/` (raw `.mat` files are not committed).

```powershell
.\.venv\Scripts\python.exe scripts\build_cache.py --out D:\AITemp\sess_5dd4ece2\data\cwru_cache.pt
.\.venv\Scripts\python.exe src\specnet\split.py --seed 2026
```

The split is file-level, stratified by fault class, recorded in `runs/splits/split_seed2026.json`.

## Model flow

1. **Supernet search** (`BearingMixQ`): weight bit-widths 2..8 and activation bit-widths 2..8 per layer (first-layer input fixed to 8-bit image input), trained on the train split and selected on val:

```powershell
.\.venv\Scripts\python.exe scripts\search_mixq.py
```

Result: best architecture in `runs/search_mixq/arch.json`, checkpoint `runs/search_mixq/best_supernet.pth`.

2. **Fixed-bit retraining** (`BearingFixQ`): the selected architecture is retrained in the framework's legal signed weight range (the most-negative low-bit code is excluded by the quantization clamp so HLS `FP_Pack_W` does not overflow across packed fields). The final checkpoint was obtained in two stages (30-epoch initial run followed by a 20-epoch fine-tune from that checkpoint; the intermediate initial checkpoint is archived under `D:\AITemp\sess_5dd4ece2\project_intermediates_archive_20261220\fixed_mixq_safe\`). A single 30-epoch run yields 0.9920 test accuracy; the final two-stage model is shipped as `runs/fixed_mixq/best_fixed.pth`:

```powershell
.\.venv\Scripts\python.exe scripts\retrain_fixed.py --supernet runs/search_mixq/best_supernet.pth
.\.venv\Scripts\python.exe scripts\retrain_fixed.py --init-fixed D:\AITemp\sess_5dd4ece2\project_intermediates_archive_20261220\fixed_mixq_safe\best_fixed.pth --epochs 20 --lr 3e-4 --seed 2027 --out D:\AITemp\sess_5dd4ece2\fixed_mixq_final_run
# copy best_fixed.pth from the fine-tune output to runs/fixed_mixq/best_fixed.pth
```

Final model: `runs/fixed_mixq/best_fixed.pth`; report `runs/fixed_mixq/fixed_report.json`.

Test metrics (875 windows): accuracy **0.9989**, balanced accuracy **0.9993**, per-class recall `[1.0, 1.0, 0.9971, 1.0]`, confusion:

```
[[158, 0, 0, 0],
 [  0,185, 0, 0],
 [  0,  0,346, 1],
 [  0,  0,  0,185]]
```

The val split (1007 windows) is 100% for the same checkpoint.

## Full framework DP → HLS

```powershell
.\.venv\Scripts\python.exe scripts\Generate_HLS_DP.py --weight runs\fixed_mixq\best_fixed.pth --out hls\cwru2ch_dp
```

The DP entry now uses the paper framework's default budget settings
(DSP 360 / LUT 70,000 / BRAM 440; steps 20 / 2,000 / 10; 8 threads; 4 ns DP cycle)
with LUT-based low-bit candidates enabled for every eligible layer, exactly as
in the framework's `Generate_HLS_DP.py`.  The project's trained predictor set
(`runs/predictors_augmented`) and periphery calibration factor are applied only
as a budget reservation before the same framework 3-D DP; the 2-channel input
interface adaptation (`inpe=opt.conv.ich` at DP layer 0) and legal weight clamp
are retained.

Current full-framework DP result (`hls/cwru2ch_dp/`): `Best Node [8][12][22][2]`,
estimated latency **21,504 cycles**. The selected per-layer configuration is:

| Layer | Packing | LUT-based | SIMD | PE | ACTP | KPF |
|---|---|---:|---:|---:|---:|---:|
| conv0 | FP | no | 1 | 1 | 1 | 3 |
| conv1 | FP | no | 8 | 1 | 1 | 1 |
| conv2 | FP | yes | 4 | 2 | 1 | 1 |
| conv3 | FP | yes | 4 | 1 | 1 | 3 |
| conv4 | FP | no | 4 | 1 | 1 | 1 |
| conv5 | FP | no | 3 | 2 | 1 | 1 |
| conv6 | FP | yes | 4 | 1 | 1 | 1 |
| conv7 | FP | yes | 4 | 2 | 1 | 1 |
| conv8 | KP | yes | 1 | 2 | 2 | 1 |

Raw per-layer prediction sums: DSP 33.78 / LUT 46,082.74 / BRAM 116.09 /
FF 54,319.66; with calibration factors: DSP 34.58 / LUT 68,814.36 /
BRAM 174.55 / FF 55,406.05 (within the framework's 360 / 70,000 / 440 budget).
For this run the calibrated reservation reduced the DP search budgets to
DSP 340 / LUT 44,000 / BRAM 290; the DP algorithm and latency objective were
not changed.
The complete plan is saved in `hls/cwru2ch_dp/dp_resource_plan.json`.

The fixed model uses per-layer weight/activation bits from `arch.json`, with the first conv input 8-bit and the 1×1 classification head output 32-bit. The head is padded to the framework's required 64-bit AddLast stream requirement via PE=2, Kp=1.

### Project-local fix: predictor coverage and periphery calibration

The original framework predictor was trained mostly on large feature-map configurations. Auditing the framework training set for this model's small feature maps found almost no samples for the relevant (shape, packing, bit-width, target-latency) cells, and the per-layer prediction also does not include global periphery (inter-layer FIFOs, max-pool, head, top-level glue). The fix stays inside this project and does not change the framework's supernet search, fixed-bit retraining, 3-D DP objective, or HLS template logic:

- Brought only the framework pieces needed here into this project: `src/framework/Sampling/{Sampling.py,Gen_Opt_Samples.py}` and `src/framework/Dataset/6_OPT_5000/{MyDataLoader.py,data_s0_n5000.json}` (the original framework directories were not modified).
- `scripts/predictor_coverage.py` audits the training cells and draws random configurations for uncovered (layer shape, family, latency) cells using the framework's own sampling APIs.
- `scripts/run_predictor_samples.py` + `scripts/hls_report.py` generate and synthesize single-layer samples for the missing cells and parse the Vitis HLS reports.
- `scripts/train_predictors_coverage.py` merges the original 5,000 samples with the 60 new small-map samples and writes the retrained predictors to `runs/predictors_augmented/` (with FF included as an extra reporting target, and cell-holdout diagnostics). A summary is in `runs/predictors_augmented/retrain_report.json`.
- `scripts/resource_calibration.py` fits whole-design budget factors from the complete-design synthesis ratios stored in `calibration/calibration_cases.json` (H/G/E plus the mixed-LUT FW_20261221 case); a default 2% margin covers DP step rounding and unseen configurations. Output: `calibration/resource_calibration.json`.
- `scripts/Generate_HLS_DP.py` now defaults to `runs/predictors_augmented` and `calibration/resource_calibration.json`; it reduces the DP budgets by the calibrated factors and writes `dp_resource_plan.json` in the HLS output directory. `Pipeline_DP.py` itself (3-D LUT/DSP/BRAM DP and latency objective) is unchanged apart from the documented 2-channel input interface adaptation at DP layer 0 (`inpe=opt.conv.ich`).
- `scripts/evaluate_design_plan.py` reconstructs and evaluates the plan for any existing `model_param.pkl`.

Reproduce the predictor augmentation and calibration:

```powershell
.\.venv\Scripts\python.exe scripts\predictor_coverage.py audit
# optional: regenerate the 60-sample dataset under D:\AITemp (requires Vitis HLS)
.\.venv\Scripts\python.exe scripts\predictor_coverage.py targets --count 1 --out D:\AITemp\predictor_augmentation\targets.json
.\.venv\Scripts\python.exe scripts\run_predictor_samples.py --targets D:\AITemp\predictor_augmentation\targets.json --workdir D:\AITemp\predictor_augmentation --out D:\AITemp\predictor_augmentation\augmented_samples.json --resume
# retrain from the committed augmented dataset
.\.venv\Scripts\python.exe scripts\train_predictors_coverage.py `
  --augment runs\predictor_augmentation\augmented_samples.json --outdir runs\predictors_augmented
.\.venv\Scripts\python.exe scripts\resource_calibration.py fit
```

The previously synthesized and verified H design (`Best Node [8][13][10][5]`)
is archived at `D:\AITemp\sess_5dd4ece2\verified_H_artifacts_20261221\` (HLS files,
bitstream, XSA and offline package). After restoring the framework's default DP
budgets and applying the augmented/calibrated predictors, the current candidate
in `hls/cwru2ch_dp/` has been synthesized and checked (2026-12-21):

- Vitis HLS 2025.2 reports 82 BRAM_18K, 32 DSP, 36,532 FF, 53,008 LUT, 0 URAM
  at the 10 ns target clock (estimated 7.167 ns, i.e. 139.52 MHz, 2.70 ns
  uncertainty).  This is inside the framework's 360 DSP / 70,000 LUT / 440 BRAM
  budgets.
- C simulation against `expected_beats.bin`: 256/256 beats, 32 frames, 0 mismatches.
- C/RTL co-simulation on the current RTL: PASS, 8/8 beats for 1 frame.

## Synthesis / implementation results

Vitis HLS 2025.2 (xck26-sfvc784-2LV-c, 100 MHz) for the archived verified H design:

- CSynth estimate: 139 BRAM, 139 DSP, 70,420 FF, 79,297 LUT; estimated Fmax ≈137 MHz (7.296 ns).
- Vivado 2025.2 implementation of `bd_cwru2ch_wrapper`:
  - CLB LUT 26,245 / 117,120 (22.41%)
  - FF 29,657 / 234,240 (12.66%)
  - BRAM 64 / 144 (44.44%)
  - DSP 139 / 1,248 (11.14%)
  - Timing met: WNS +3.055 ns (setup), WHS +0.009 ns (hold), 0 failing endpoints.

Current candidate (`hls/cwru2ch_dp/`, calibrated-predictor DP with framework-default budgets,
synth workdir `D:\AITemp\sess_5dd4ece2\csynth_calibrated_20261221`):

- CSynth: 82 BRAM, 32 DSP, 36,532 FF, 53,008 LUT, 0 URAM; estimated Fmax ≈139.52 MHz (7.167 ns).
- This candidate fits the framework's 360 DSP / 70,000 LUT / 440 BRAM budgets.
- C simulation against `expected_beats.bin`: 256/256 beats, 32 frames, 0 mismatches.
- C/RTL co-simulation on current RTL: PASS, 8/8 beats for 1 frame.
- Vivado 2025.2 implementation of current candidate (`bd_cwru2ch_wrapper`):
  - CLB LUTs 21,183 / 117,120 (18.09%)
  - FF 23,705 / 234,240 (10.12%)
  - Block RAM Tile 39 / 144 (27.08%)
  - DSP 32 / 1,248 (2.56%)
  - Routed timing met: WNS +3.175 ns (setup), WHS +0.010 ns (hold), 0 failing endpoints.

Current outputs:
- Bitstream: `hls/vivado_ws/kv260_cwru2ch/kv260_cwru2ch.runs/impl_1/bd_cwru2ch_wrapper.bit`
- XSA: `hls/vivado_ws/kv260_cwru2ch/kv260_cwru2ch.xsa`
- Offline boot package: `board/cwru2ch_offline_pkg_calibrated_20261221.zip` (archive at `D:\AITemp\sess_5dd4ece2\offline_pkg_calibrated_20261221\`)
- Archived verified H design: `D:\AITemp\sess_5dd4ece2\verified_H_artifacts_20261221\`

## Functional verification

- Python fixed model on the exported weight format matches the fixed-point reference emulation on all splits (100% agreement).
- The 32-window test vectors in `D:\AITemp\sess_5dd4ece2\verify_dp\` reproduce the quantized model with 32/32 class predictions.
- Vitis HLS C simulation of `hls/cwru2ch_dp` against `expected_beats.bin`: 256/256 beats match (32 frames), 0 mismatches.
- C/RTL co-simulation (XSIM) on the current generated RTL: PASS, 8/8 beats matched for 1 frame (the 32-frame regression is covered by the C simulation above).

## Board deployment (KV260, Ubuntu 24.04)

1. Copy `cwru2ch` folder from the offline package to `/lib/firmware/xilinx/cwru2ch/` (contains `cwru2ch.bit.bin`, `cwru2ch.dtbo`, `shell.json`).
2. `sudo xmutil unloadapp && sudo xmutil loadapp cwru2ch`
3. Expected UIO: `/dev/uio4` DMA @ `0xa0000000`, `/dev/uio5` cwru2ch @ `0xa0010000`.
4. Run `sudo python3 infer_ip.py /mnt/usb/synthetic_all_shuffled_feat.bin --feat` with features on the USB drive. Outputs go to `/home/ubuntu/hw_pred.csv`, `hw_pred_u8.bin`, `hw_beats_all.bin`, `hw_timing.csv`.

`infer_ip.py` also accepts `--raw` input if `cwru_preprocess.py` is placed alongside it or on `/mnt/usb`; the feature-file mode needs no extra preprocessing script on the board.

Note: the board was not connected to the PC during the final verification run (serial ports available were COM6/COM7 only), so on-board execution after the new bitstream remains the one outstanding hardware-in-the-loop step.
