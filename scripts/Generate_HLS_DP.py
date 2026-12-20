"""Generate HLS accelerator using the MixQ_Gen_Accel DP resource allocator.

This follows the framework flow in ``Generate_HLS_DP.py``:
  1. extract quantized conv/BN/pool operators from the trained fixed-bit model;
  2. run the 3-D DP search for (Packing, LUT/DSP, SIMD, PE, ACTP, KPF) under
     the DSP/LUT/BRAM budget using the framework BRR predictors;
  3. write the framework HLS files (config.h, weights.hpp, accelerator.cpp).
"""
import argparse
import os
import pathlib
import sys

import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SCRIPT_DIR)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import Generate_HLS as gh  # noqa: E402
from Pipeline_DP import Pipeline_Allocation, resolve_opt  # noqa: E402
from specnet.model import BearingFixQ  # noqa: E402


def gen_opts_DP(model_param, DSP_max, LUT_max, BRAM_max, DSP_step, LUT_step,
                BRAM_step, pred_path, thread_num=8, cycle=4.0):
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
        print(f'Packing: {Packing}, DW: {DW}, LUT: {LUT}, '
              f'SIMD: {SIMD_list[i]}, PE: {PE_list[i]}, '
              f'ACTP: {ACTP_list[i]}, KPF: {KPF_list[i]}, Latency: {cur_Lat}')
    return model_opt, Lat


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
                        default=os.path.join(ROOT, 'src', 'framework', 'Dataset', '6_OPT_5000'),
                        help='BRR predictor directory')
    parser.add_argument('--dsp-max', type=int, default=800)
    parser.add_argument('--lut-max', type=int, default=90000)
    parser.add_argument('--bram-max', type=int, default=220)
    parser.add_argument('--dsp-step', type=int, default=20)
    parser.add_argument('--lut-step', type=int, default=2000)
    parser.add_argument('--bram-step', type=int, default=10)
    parser.add_argument('--threads', type=int, default=8)
    parser.add_argument('--cycle', type=float, default=4.0,
                        help='cycle constraint (ns) used by the framework DP')
    parser.add_argument('--model', default='BearingFixQ', help='model class name')
    parser.add_argument('-dp', '--debug-path', default='./debug_path/')
    parser.add_argument('-ip', '--input-path', default='./test/0.bin')
    parser.add_argument('--GenTB', action='store_true')
    opt = parser.parse_args()

    name = str(opt.name)
    weight_path = os.path.abspath(opt.weight)
    pred_path = pathlib.Path(os.path.abspath(opt.pred_path))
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

    model_opt, Lat = gen_opts_DP(
        model_param, opt.dsp_max, opt.lut_max, opt.bram_max,
        opt.dsp_step, opt.lut_step, opt.bram_step, pred_path,
        thread_num=opt.threads, cycle=opt.cycle)

    gh.validate_model_opt(model_opt)
    torch.save(model_param, dir_output + 'model_param.pkl')
    gh.write_hls_config(model_opt, dir_output)
    gh.write_hls_weights(model_opt, dir_output)
    gh.write_hls_accel(model_opt, dir_output, net_name=name, GenTB=opt.GenTB,
                       debug_path=debug_path, input_path=input_path)
    print(f'Generated HLS files to {dir_output}')
    print(f'Estimated latency: {Lat}')
