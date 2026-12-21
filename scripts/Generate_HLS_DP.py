"""Generate HLS accelerator using the MixQ_Gen_Accel DP resource allocator.

This follows the framework flow in ``Generate_HLS_DP.py``:
  1. extract quantized conv/BN/pool operators from the trained fixed-bit model;
  2. run the 3-D DP search for (Packing, LUT/DSP, SIMD, PE, ACTP, KPF) under
     the DSP/LUT/BRAM budget using the framework BRR predictors;
  3. write the framework HLS files (config.h, weights.hpp, accelerator.cpp).
"""
import argparse
import json
import os
import pathlib
import sys
import pickle

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import Generate_HLS as gh  # noqa: E402
from Pipeline_DP import Pipeline_Allocation, resolve_opt  # noqa: E402
from specnet.model import BearingFixQ  # noqa: E402


RESOURCES = ("DSP", "LUT", "BRAM", "FF")


def load_calibration(path):
    """Load the generic resource safety factors (periphery + model tail)."""
    factors = {k: 1.0 for k in RESOURCES}
    data = None
    p = pathlib.Path(path) if path else None
    if p and p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        for k in factors:
            v = float(data.get("factors", {}).get(k, 1.0))
            factors[k] = max(1.0, v)
    return factors, data


def _predict_layer_plan(opt, conv, pred_path, Packing, DW, LUT, simd, pe, actp, kpf):
    """Predict one layer's wrapped-operator resources with the loaded model."""
    PK = "FP" if Packing == "Filter_Packing" else "KP"
    group_dir = pathlib.Path(pred_path) / f"{PK}_{DW}_{LUT}"
    opt.Load_Model(group_dir)
    features = np.asarray([opt.get_feature(simd, pe, actp, kpf)], dtype=float)
    raw = np.asarray(opt.predict_batch(features), dtype=float)[0]
    ff = 0.0
    ff_path = group_dir / "BRR_FF.pkl"
    if ff_path.is_file():
        try:
            with open(ff_path, "rb") as f:
                ff_model = pickle.load(f)
            ff = float(np.maximum(ff_model.predict(features).reshape(-1), 0.0)[0])
        except Exception:
            ff = 0.0
    return {
        "DSP": float(max(raw[0], 0.0)),
        "LUT": float(max(raw[1], 0.0)),
        "BRAM": float(max(raw[2], 0.0)),
        "WNS": float(raw[3]),
        "FF": float(ff),
    }


def gen_opts_DP(model_param, DSP_max, LUT_max, BRAM_max, DSP_step, LUT_step,
                BRAM_step, pred_path, thread_num=8, cycle=4.0,
                raw_budgets=None, calibration_data=None):
    factors = {k: 1.0 for k in RESOURCES}
    if calibration_data:
        for k in factors:
            factors[k] = max(1.0, float(calibration_data.get("factors", {}).get(k, 1.0)))
    pipel_alloc = Pipeline_Allocation(
        model_param, thread_num=thread_num, pred_path=pred_path,
        DSP_max=DSP_max, LUT_max=LUT_max, BRAM_max=BRAM_max,
        DSP_step=DSP_step, LUT_step=LUT_step, BRAM_step=BRAM_step, cycle=cycle)
    print('Begin searching parallelism!')
    pipel_alloc.DP_Search()
    Lat, Packing_list, DW_list, SIMD_list, PE_list, ACTP_list, KPF_list, LUT_list = \
        pipel_alloc.DP_Results(Save=True)
    print('SIMD, PE, ACTP, KPF, Latency:')
    model_opt = []
    layer_plan = []
    totals = {k: 0.0 for k in RESOURCES}
    for i, conv in enumerate(model_param):
        conv.simd = SIMD_list[i]
        conv.pe = PE_list[i]
        conv.actp = ACTP_list[i]
        conv.kpf = KPF_list[i]

        Packing = Packing_list[i]
        DW = DW_list[i]
        LUT = LUT_list[i]

        opt = resolve_opt(conv, Packing, DW, LUT, Last=(i == (len(model_param) - 1)))
        model_opt.append(opt)

        cur_Lat = opt.dsp_operations() / (SIMD_list[i] * PE_list[i] * KPF_list[i])
        try:
            pred = _predict_layer_plan(opt, conv, pred_path, Packing, DW, LUT,
                                       SIMD_list[i], PE_list[i], ACTP_list[i], KPF_list[i])
        except Exception as e:
            pred = {"DSP": 0.0, "LUT": 0.0, "BRAM": 0.0, "WNS": 0.0, "FF": 0.0,
                    "_error": f"{type(e).__name__}: {e}"}
        for k in RESOURCES:
            totals[k] += pred.get(k, 0.0)
        layer_plan.append({
            "layer": i,
            "packing": Packing,
            "dw": bool(DW),
            "lut": bool(LUT),
            "last_1x1": bool(i == (len(model_param) - 1)),
            "k": int(getattr(conv, "k", 1)),
            "in_row": int(getattr(conv, "irow", 0)),
            "in_col": int(getattr(conv, "icol", 0)),
            "in_ch": int(getattr(conv, "ich", 0)),
            "out_ch": int(getattr(conv, "och", 0)),
            "max_pool": bool(getattr(conv, "max_pool", False)),
            "abit": int(getattr(conv, "abit", 0)),
            "wbit": int(getattr(conv, "wbit", 0)),
            "obit": int(getattr(conv, "obit", 32)),
            "kp": int(getattr(conv, "kp", 0)),
            "np": int(getattr(conv, "np", 0)),
            "gb": int(getattr(conv, "gb", 0)),
            "w_sep": int(getattr(conv, "w_sep", 0)),
            "a_sep": int(getattr(conv, "a_sep", 0)),
            "simd": int(SIMD_list[i]),
            "pe": int(PE_list[i]),
            "actp": int(ACTP_list[i]),
            "kpf": int(KPF_list[i]),
            "predicted": pred,
        })
        print(f'Packing: {Packing}, DW: {DW}, LUT: {LUT}, '
              f'SIMD: {SIMD_list[i]}, PE: {PE_list[i]}, '
              f'ACTP: {ACTP_list[i]}, KPF: {KPF_list[i]}, Latency: {cur_Lat}')
    raw_budgets = raw_budgets or {"DSP": DSP_max, "LUT": LUT_max, "BRAM": BRAM_max}
    plan = {
        "schema": "mixq_dp_resource_plan_v1",
        "predictor_path": str(pred_path),
        "cycle": float(cycle),
        "budgets": {
            "raw": raw_budgets,
            "dp_search_budget_effective": {"DSP": DSP_max, "LUT": LUT_max, "BRAM": BRAM_max},
        },
        "calibration": {
            "factors": factors,
            "policy": (calibration_data or {}).get("policy", "no calibration file; factors=1"),
        },
        "layers": layer_plan,
        "raw_prediction": totals,
        "estimated_after_calibration": {k: totals[k] * factors.get(k, 1.0) for k in RESOURCES},
        "rounding_steps": {"DSP": DSP_step, "LUT": LUT_step, "BRAM": BRAM_step},
        "warning": "DP uses predictors for per-layer single-operator resources; "
                   "calibration factors reserve extra budget for unmodelled "
                   "accelerator-level periphery and predictor tail error.",
    }
    return model_opt, Lat, plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--name', default='cwru2ch',
                        help='name for the NN accelerator')
    parser.add_argument('-w', '--weight',
                        default=os.path.join(ROOT, 'runs', 'fixed_mixq', 'best_fixed.pth'),
                        help='fixed-bit checkpoint path')
    parser.add_argument('-o', '--out', default=os.path.join(ROOT, 'hls', 'cwru2ch_dp'),
                        help='output HLS project directory')
    parser.add_argument('--input-shape', type=int, nargs=3, default=[2, 32, 32],
                        metavar=('C', 'H', 'W'), help='model input shape')
    parser.add_argument('--pred-path',
                        default=os.path.join(ROOT, 'runs', 'predictors_augmented'),
                        help='predictor directory (default: augmented project predictors)')
    # Defaults match the paper framework's Generate_HLS_DP.py main entry
    # (DSP 360 / LUT 70000 / BRAM 440, steps 20/2000/10).
    parser.add_argument('--dsp-max', type=int, default=360)
    parser.add_argument('--lut-max', type=int, default=70000)
    parser.add_argument('--bram-max', type=int, default=440)
    parser.add_argument('--dsp-step', type=int, default=20)
    parser.add_argument('--lut-step', type=int, default=2000)
    parser.add_argument('--bram-step', type=int, default=10)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--cycle', type=float, default=4.0,
                        help='cycle constraint (ns) used by the framework DP')
    parser.add_argument('--model', default='BearingFixQ', help='model class name')
    parser.add_argument('--calibration',
                        default=os.path.join(ROOT, 'calibration', 'resource_calibration.json'),
                        help='resource safety factor JSON (empty/missing => factors=1)')
    parser.add_argument('--disable-calibration', action='store_true')
    parser.add_argument('-dp', '--debug-path', default='./debug_path/')
    parser.add_argument('-ip', '--input-path', default='./test/0.bin')
    parser.add_argument('--GenTB', action='store_true')
    opt = parser.parse_args()

    name = str(opt.name)
    weight_path = os.path.abspath(opt.weight)
    pred_path = pathlib.Path(os.path.abspath(opt.pred_path))
    calibration_path = os.path.abspath(opt.calibration)
    dir_output = os.path.abspath(opt.out) + os.sep
    debug_path = os.path.abspath(opt.debug_path)
    input_path = os.path.abspath(opt.input_path)
    os.makedirs(dir_output, exist_ok=True)

    ptfile = torch.load(weight_path, map_location='cpu', weights_only=False)
    params = dict(ptfile.get('model_params', {}))
    params.pop('model', None)
    if opt.model != 'BearingFixQ':
        raise SystemExit(f'Unsupported model class for this project: {opt.model}')
    model = BearingFixQ(**params)
    model.load_state_dict(ptfile['model'])
    model.eval()

    # helper module uses a module-level `model` variable (same convention as
    # the framework Generate_HLS scripts)
    gh.model = model

    # framework template path ../../HLS_Templates is relative to DAC_SDC
    os.chdir(gh.DAC_DIR)
    os.makedirs('./DP_debug', exist_ok=True)

    model_param = gh.extract_model(opt.input_shape)
    # Training uses the same legal weight range as the framework's
    # adjust_weight() clamp (the most-negative low-bit code overflows the
    # signed FP polynomial packing); keep the framework step explicit here.
    gh.adjust_weight(model_param)
    gh.process_batchnorm(model_param)

    factors, cal_data = ({k: 1.0 for k in RESOURCES}, None)
    if not opt.disable_calibration:
        factors, cal_data = load_calibration(calibration_path)
        if cal_data is None:
            print(f"[calibration] not found: {calibration_path}; using factors=1")
        else:
            print(f"[calibration] factors={factors} from {calibration_path}")
    raw_budgets = {"DSP": int(opt.dsp_max), "LUT": int(opt.lut_max),
                   "BRAM": int(opt.bram_max)}
    def _step_budget(raw_budget, factor, step):
        """Round DOWN to the DP grid (the framework uses ceil(max/step))."""
        budget = int(raw_budget / factor)
        return max(step, (budget // step) * step)

    eff_dsp = _step_budget(opt.dsp_max, factors["DSP"], opt.dsp_step)
    eff_lut = _step_budget(opt.lut_max, factors["LUT"], opt.lut_step)
    eff_bram = _step_budget(opt.bram_max, factors["BRAM"], opt.bram_step)
    print(f"[calibration] effective DP budgets DSP={eff_dsp} LUT={eff_lut} BRAM={eff_bram}")
    # DP rounds each layer's predicted resources to its state grid; the sum of
    # rounded per-layer values can differ slightly from the summed raw
    # predictions checked here.  If the calibrated estimate exceeds a raw
    # budget, reduce that effective budget by one DP step and rerun the same
    # framework DP.  This is generic budget reservation, not a per-design patch.
    for _attempt in range(4):
        model_opt, Lat, plan = gen_opts_DP(
            model_param, eff_dsp, eff_lut, eff_bram,
            opt.dsp_step, opt.lut_step, opt.bram_step, pred_path,
            thread_num=opt.threads, cycle=opt.cycle,
            raw_budgets=raw_budgets, calibration_data=cal_data)
        excess = [k for k in ("DSP", "LUT", "BRAM")
                  if plan["estimated_after_calibration"].get(k, 0.0) > raw_budgets[k] + 1e-6]
        if not excess:
            break
        print(f"[calibration] calibrated estimate {plan['estimated_after_calibration']} "
              f"exceeds raw budgets {raw_budgets} for {excess}; tightening one DP step")
        if "DSP" in excess:
            eff_dsp = max(opt.dsp_step, eff_dsp - opt.dsp_step)
        if "LUT" in excess:
            eff_lut = max(opt.lut_step, eff_lut - opt.lut_step)
        if "BRAM" in excess:
            eff_bram = max(opt.bram_step, eff_bram - opt.bram_step)
    else:
        raise SystemExit("[calibration] unable to satisfy calibrated raw budgets")

    gh.validate_model_opt(model_opt)
    torch.save(model_param, dir_output + 'model_param.pkl')
    gh.write_hls_config(model_opt, dir_output)
    gh.write_hls_weights(model_opt, dir_output)
    gh.write_hls_accel(model_opt, dir_output, net_name=name, GenTB=opt.GenTB,
                       debug_path=debug_path, input_path=input_path)
    with open(dir_output + 'dp_resource_plan.json', 'w', encoding='utf-8') as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
    print(f"[resources] raw_prediction={plan['raw_prediction']}")
    print(f"[resources] estimated_after_calibration={plan['estimated_after_calibration']}")
    print(f'Generated HLS files to {dir_output}')
    print(f'Estimated latency: {Lat}')
