import argparse
import time
from typing import Dict, List
import torch
import numpy as np
import sys
import os
import math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_SRC = os.path.join(ROOT, "src")
if PROJECT_SRC not in sys.path:
    sys.path.insert(0, PROJECT_SRC)

FRAMEWORK_ROOT = os.path.join(ROOT, "src", "framework")
DAC_DIR = os.path.join(FRAMEWORK_ROOT, "Generator", "DAC_SDC")
for _p in (DAC_DIR, os.path.join(FRAMEWORK_ROOT, "Generator"),
           os.path.join(FRAMEWORK_ROOT, "DSP_explorer"),
           os.path.join(FRAMEWORK_ROOT, "Opt_Definition")):
    if _p not in sys.path:
        sys.path.append(_p)

from specnet.model import BearingCNN
from quant_dorefa import activation_quantize_fn
from anypacking.quant_module import HWGQ, QuantConv2d, ImageInputQ
from Accelerator_Template import write_hls_config, write_hls_weights, write_hls_accel

from ConvOpt_FP import FP_Opt_Templates
from ConvOpt_FP_LUT import FP_LUT_Opt_Templates
from ConvOpt_FP_DW import FP_DW_Opt_Templates
from ConvOpt_FP_DW_LUT import FP_DW_LUT_Opt_Templates
from ConvOpt_KP import KP_Opt_Templates
from ConvOpt_KP_LUT import KP_LUT_Opt_Templates
from ConvOpt_1x1 import Conv1x1_Opt_Templates

from dsp_eff_search import DSP_Config_Search

class ConvParam: ...

def extract_model(in_shape):
    model_param: List[ConvParam] = []
    feature_map_shape = in_shape
    conv_cnt = 0
    conv_cur = None
    for sub_module in model.modules():
        # expect [QAct] -> [Pooling] -> Conv -> [BN] -> [Pooling], state machine mode
        if isinstance(sub_module, HWGQ) or isinstance(sub_module, ImageInputQ) or isinstance(sub_module, activation_quantize_fn):
            print('  Detected ActQ Layer', end='')
            if conv_cur is None: conv_cur = ConvParam()
            if isinstance(sub_module, HWGQ) or isinstance(sub_module, ImageInputQ):
                conv_cur.abit = sub_module.bit
                conv_cur.astep = sub_module.step
            else:
                conv_cur.abit = sub_module.a_bit
                conv_cur.astep = 1/2**conv_cur.abit
            
            conv_cur.actq_class = type(sub_module).__name__
            print(f', abit {conv_cur.abit}, astep {conv_cur.astep}, class {conv_cur.actq_class}')

            if conv_cnt: # previous.obit = cur.abit
                model_param[conv_cnt-1].obit = conv_cur.abit
                model_param[conv_cnt-1].ostep = conv_cur.astep
            
        elif isinstance(sub_module, torch.nn.Conv2d):
            if conv_cur is None: conv_cur = ConvParam()
            conv_cur.n = conv_cnt
            print('Extract conv_%d'%conv_cnt, end='')

            conv_cur.k = sub_module.kernel_size[0]
            conv_cur.s = sub_module.stride[0]
            conv_cur.p = sub_module.padding[0]
            conv_cur.ich = sub_module.in_channels
            conv_cur.och = sub_module.out_channels
            conv_cur.groups = sub_module.groups if hasattr(sub_module, 'groups') else 1
            conv_cur.irow = feature_map_shape[1]
            conv_cur.icol = feature_map_shape[2]
            
            feature_map_shape[0] = sub_module.out_channels
            feature_map_shape[1] = (feature_map_shape[1] + 2 * sub_module.padding[0] - sub_module.kernel_size[0]) // sub_module.stride[0] + 1
            feature_map_shape[2] = (feature_map_shape[2] + 2 * sub_module.padding[0] - sub_module.kernel_size[0]) // sub_module.stride[0] + 1
            conv_cur.orow = feature_map_shape[1]
            conv_cur.ocol = feature_map_shape[2]

            if sub_module.bias is not None:
                conv_cur.convbias = sub_module.bias.detach().numpy()
                print(', +bias', end='')

            if isinstance(sub_module, QuantConv2d): # New quant
                conv_cur.wbit = sub_module.bit
                conv_cur.w, conv_cur.wstep = sub_module.export_quant() # wstep is not QuantConv2d.step becuause of alpha

            elif type(sub_module).__name__ == 'Conv2d_Q': # Old dorefa quant
                conv_cur.wbit = sub_module.w_bit
                conv_cur.wstep = 1/2**(conv_cur.wbit-1)
                weight = np.tanh(sub_module.weight.detach().numpy())
                weight = weight / np.max(np.abs(weight))
                n = 2**(conv_cur.wbit-1)
                weight_q = weight * n
                weight_q = np.clip(np.round(weight_q),-n, n-1)
                weight_q = weight_q.astype(np.int32)
                conv_cur.w = weight_q
            else:
                raise NotImplementedError(sub_module)
            print(', ich {ich}, och {och}, irow {irow}, icol {icol}, ksp {k}{s}{p}, wbit {wbit}, wstep {wstep}, g {groups}'.format(**vars(conv_cur)))

            conv_cur.max_pool = False
            
            model_param.append(conv_cur)
            conv_cur = None
            conv_cnt += 1
        
        elif isinstance(sub_module, torch.nn.BatchNorm2d):
            print('  Detected BatchNorm2d')
            gamma = sub_module.weight
            beta = sub_module.bias
            mean = sub_module.running_mean
            var = sub_module.running_var
            eps = sub_module.eps
            
            model_param[-1].bn_w = (gamma / (torch.sqrt(var + eps))).detach().numpy()
            model_param[-1].bn_b = (beta - (mean / (torch.sqrt(var + eps)) * gamma)).detach().numpy()

        elif isinstance(sub_module, torch.nn.MaxPool2d):
            feature_map_shape[1] = feature_map_shape[1] // sub_module.kernel_size
            feature_map_shape[2] = feature_map_shape[2] // sub_module.kernel_size
            model_param[-1].max_pool = True
    
    if not hasattr(model_param[0], 'abit'): # train code rescaled [0,255] to [0,1) by /256 default
        model_param[0].abit = 8
    if not hasattr(model_param[0], 'astep'):
        model_param[0].astep = 1/256

    return model_param

def process_batchnorm(model_param):
    '''process_batchnorm(model_param)
    Merge wstep, astep, ostep scale into batchnorm, then quantize. 

    Method:
    Define MAC = Conv(w, a), out = MAC*BN_w + BN_b,
    wq = w/wstep, aq = a/astep, MACq = MAC/MACstep, outq = out/ostep.

    outq = (MAC*BN_w + BN_b) / ostep
         = MACq * (MACstep/ostep)*BN_w + BN_b/ostep
         = MACq *     inc_raw          + bias_raw
    next layer activation a' = ActQ(out), i.e. a'q = clip(round(outq))

    Quantiaztion of inc_raw & bias_raw: 
    outq_real = round((MACq*round(inc_raw*scale) + round(bias_raw*scale)) / scale)         ; where scale=2**T
              = (MACq*round(inc_raw*scale) + round(bias_raw*scale) + 0.5 * scale) // scale ; div floor
              = (MACq*        inc          +         bias          +  2**(T-1)  ) >> T     ; [!] the 2**(T-1) bias is done by hls code

    Params:
    T = (wbit-1)+abit+lshift  # This comes from dorefa quant, not optimal
    MBIT = wbit+abit+ceil(log2(sum_number))
    incbit = len(bit(inc)); biasbit = len(bit(bias))
    larger lshift is better, but MBIT+incbit<48
    '''
    lshift = 8

    for conv in model_param[:-1]:
        print(f'Process bn_{conv.n}, shape {conv.bn_w.shape},', end = ' ')

        # Merge step to BN
        conv.lshift = lshift
        MACstep = conv.wstep * conv.astep
        ostep = conv.ostep
        inc_raw = conv.bn_w * MACstep / ostep
        bias_raw = conv.bn_b / ostep
        conv.inc_raw = inc_raw
        conv.bias_raw = bias_raw

        # Quantization
        T = lshift+conv.wbit+conv.abit-1
        conv.inc = np.round(inc_raw * 2**T).astype(np.int64)
        conv.bias = np.round(bias_raw * 2**T).astype(np.int64)
        conv.lshift_T = T
        # Get bitlength
        bitlength = lambda x: 1 + int(np.abs(x).max()).bit_length()
        conv.incbit = bitlength(conv.inc)
        conv.biasbit = bitlength(conv.bias)
        print(f'incbit {conv.incbit}, biasbit {conv.biasbit}, lshift_T {conv.lshift_T}')
    
    conv_last = model_param[-1] # process lastbias
    conv_last.inc = None
    conv_last.div = 1/(conv_last.wstep * conv_last.astep)
    if hasattr(conv_last, 'convbias'):
        conv_last.bias = np.round(conv_last.convbias * conv_last.div).astype(np.int64)
        conv_last.bias_raw = conv_last.convbias * conv_last.div
        conv_last.biasbit = bitlength(conv_last.bias)
        print(f'conv_last biasbit {conv_last.biasbit}, div {conv_last.div}')


def print_ndarray_recursion(arr, str_func=str, file=sys.stdout, stop=0):
    if not hasattr(arr, '__iter__') or len(arr.shape) == stop:
        print(str_func(arr), file=file, end='')
        return
    ends = '' if (len(arr.shape)==stop+1) else '\n'
    print('{', file=file, end='')
    for i, item in enumerate(arr):
        print_ndarray_recursion(item, str_func, file, stop)
        if i!=len(arr)-1: print(',', file=file, end=ends)
    print(ends+'}', file=file, end='')

def adjust_weight(model_param):
    for conv in model_param:
        print(f'Adjust conv_{conv.n} wbit={conv.wbit}')
        conv.w = np.maximum(conv.w, -2**(conv.wbit-1)+1)

def gen_opts(model_param, array_config):
    DSP_Explorer = DSP_Config_Search(27, 18)
    model_opt = []
    for idx, (conv, extra_para) in enumerate(zip(model_param, array_config)):
        conv.simd = extra_para[0]
        conv.pe = extra_para[1]
        conv.actp = extra_para[2]
        conv.kpf = extra_para[3]
        LUT = bool(extra_para[4])

        if conv.w.shape[1] == 1 and conv.ich != 1:   # depth-width
            acc_num = conv.k
            DW = True
        else:
            acc_num = conv.k * conv.ich
            DW = False

        if idx == (len(model_param) - 1):
            DSP_Config_Lookup = DSP_Explorer.Packing_Exploration(K=conv.k, overlap=1, wbmin=2, wbmax=8, abmin=2, abmax=8, Filter_Packing_EN=False, Kernel_Packing_EN=True, acc_num=acc_num, och=conv.och)
        elif conv.w.shape[1] == 1:        # depth-wise conv
            DSP_Config_Lookup = DSP_Explorer.Packing_Exploration(K=conv.k, overlap=1, wbmin=2, wbmax=8, abmin=2, abmax=8, Filter_Packing_EN=True, Kernel_Packing_EN=False, acc_num=acc_num, och=conv.och)
        else:
            DSP_Config_Lookup = DSP_Explorer.Packing_Exploration(K=conv.k, overlap=1, wbmin=2, wbmax=8, abmin=2, abmax=8, Filter_Packing_EN=True, Kernel_Packing_EN=True, acc_num=acc_num, och=conv.och)

        conv.kp = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['kp']
        conv.np = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['np']
        conv.gb = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['gb']
        conv.w_sep = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['w_sep']
        conv.a_sep = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['a_sep']

        packing_type = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['Packing_Type']

        if idx == (len(model_param) - 1):
            conv.pack_flag = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['Pack_Flag']
            model_opt.append(Conv1x1_Opt_Templates(conv))
        elif packing_type == 'Filter_Packing':
            if DW:
                opt = FP_DW_LUT_Opt_Templates(conv) if LUT else FP_DW_Opt_Templates(conv)
                model_opt.append(opt)
            else:
                opt = FP_LUT_Opt_Templates(conv) if LUT else FP_Opt_Templates(conv)
                model_opt.append(opt)
        elif packing_type == 'Kernel_Packing':
            conv.pack_flag = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['Pack_Flag']

            if DW:
                raise TypeError(f"Kernel_Packing operator cannot be used for Depth-wise Convolution!")
            else:
                opt = KP_LUT_Opt_Templates(conv) if LUT else KP_Opt_Templates(conv)
                model_opt.append(opt)
        else:
            raise TypeError(f"Operator {str(opt_type)} is not defined!")

    return model_opt


def validate_model_opt(model_opt):
    """Check per-operator parallel/on-chip-memory constraints before writing files."""
    for idx, opt in enumerate(model_opt):
        if idx == 0:
            setattr(opt.conv, 'in_pe', int(opt.conv.ich))
        else:
            setattr(opt.conv, 'in_pe', model_opt[idx - 1].get_opf())
        if not opt.opt_constraints_():
            raise ValueError(
                f"operator constraints failed at conv_{idx} "
                f"(simd={opt.conv.simd}, pe={opt.conv.pe}, actp={opt.conv.actp}, "
                f"kp={opt.conv.kp}, np={opt.conv.np}, in_pe={opt.conv.in_pe})"
            )
        if isinstance(opt, Conv1x1_Opt_Templates) and opt.conv.actp != opt.conv.pe * opt.conv.kp:
            raise ValueError(
                f"1x1 head constraint failed at conv_{idx}: "
                f"actp={opt.conv.actp} != pe*kp={opt.conv.pe * opt.conv.kp}"
            )


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-n', '--name', default='cwru2ch', help='name for the NN accelerator')
    parser.add_argument('-w', '--weight', default=os.path.join(ROOT, 'runs', 'cwru_final', 'final.pth'),
                        help='model checkpoint path')
    parser.add_argument('-c', '--config', default=os.path.join(ROOT, 'configs', 'config_cwru2ch.txt'),
                        help='array config txt (simd pe actp kpf lut)')
    parser.add_argument('-o', '--out', default=os.path.join(ROOT, 'hls', 'cwru2ch'),
                        help='output HLS project directory')
    parser.add_argument('--input-shape', type=int, nargs=3, default=[2, 32, 32],
                        metavar=('C', 'H', 'W'), help='model input shape')
    parser.add_argument('-dp', '--debug-path', default='./debug_path/', help='path for debug output')
    parser.add_argument('-ip', '--input-path', default='./test/0.bin', help='.bin file for testing')
    parser.add_argument('--GenTB', action='store_true')
    opt = parser.parse_args()

    name = str(opt.name)
    weight_path = os.path.abspath(opt.weight)
    config_path = os.path.abspath(opt.config)
    dir_output = os.path.abspath(opt.out) + os.sep
    debug_path = os.path.abspath(opt.debug_path)
    input_path = os.path.abspath(opt.input_path)
    os.makedirs(dir_output, exist_ok=True)

    array_config = np.loadtxt(config_path, dtype=int, skiprows=1)

    # load CWRU BearingCNN checkpoint
    ptfile: Dict = torch.load(weight_path, map_location='cpu', weights_only=False)
    model = BearingCNN(**ptfile.get('model_params', {}))
    model.load_state_dict(ptfile['model'])
    model.eval()

    # keep the framework template's relative path ../../HLS_Templates resolvable
    os.chdir(DAC_DIR)

    # extract quantized conv layers and generate optimized operators
    model_param = extract_model(opt.input_shape)
    if array_config.shape != (len(model_param), 5):
        raise SystemExit(
            f'config rows {array_config.shape[0]} != extracted conv layers {len(model_param)}; '
            'expected 9 rows (8 conv + 1x1 head)'
        )
    adjust_weight(model_param)
    process_batchnorm(model_param)  # get bn param before write hls config
    model_opt = gen_opts(model_param, array_config)
    validate_model_opt(model_opt)
    torch.save(model_param, dir_output + 'model_param.pkl')

    write_hls_config(model_opt, dir_output)
    write_hls_weights(model_opt, dir_output)
    write_hls_accel(model_opt, dir_output, net_name=name, GenTB=opt.GenTB,
                    debug_path=debug_path, input_path=input_path)
