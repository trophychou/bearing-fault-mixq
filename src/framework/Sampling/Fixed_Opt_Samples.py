# -*- coding: utf-8 -*-
# ============================================================================
# 文件：Sampling/Fixed_Opt_Samples.py
# 作用：问题样本/固定样本的 HLS 源码骨架生成脚本。复用与 Gen_Opt_Samples.py
#       相同的六类卷积模板、参数还原和文件模板；读取采样 JSON 后，仅对同时位于
#       指定索引区间内、且样本键出现在 problem_list 中的条目，在内存中生成伪权重，
#       并写出 config.h、weights.hpp、conv_layer.cpp 与 hls_proj.tcl。
# 流程位置：采样/检查得到样本和问题键 →【本脚本按问题键生成 HLS 工程骨架】→
#       Run_samples.py 逐样本调用 vivado_hls → Collect_samples.py 采集结果。
# 主要输入：命令行 -s/--sample-file（采样 JSON）、-g/--gen-path（必须已存在的输出
#       根目录）、-t/--template-path（HLS 模板目录，默认 ../HLS_Templates/）、
#       --start-idx（0-based 起始位次）、--num（数量，小于 0 取到末尾）。此外在
#       校验索引后，固定从当前工作目录的 './problem_list.json' 读取键列表；预期为
#       JSON 字符串数组，但代码不校验元素类型/重复项。Type 需含 Packing/DW/LUT/
#       Latency，Config 需含所选模板和伪权重需要的尺寸、通道及位宽字段。
# 主要输出：仅在 <gen-path>/<Sample_key>/ 下创建/复用目录与文件：src/config.h、
#       src/weights.hpp、src/conv_layer.cpp、src/debug/、hls/hls_proj.tcl。不改写
#       输入 JSON 或 problem_list，不创建 gen_path，不启动 Vivado HLS，也不清理旧文件。
# 主要依赖：argparse/time/numpy/json/pathlib/string.Template/sys；通过向 sys.path
#       追加 './Opt_Definition/' 使六个 ConvOpt_*_Opt_Templates 模块可导入；不导入
#       Sampling。模板内的数值、数组布局与 include 字符串保持原样。
# 注意事项：
#   1. 与原版最大的区别在入口过滤：不再生成区间内全部样本，而是要求键命中
#      problem_list。过滤同时检查 idx∈[start_idx,end_idx) 和 k∈problem_list；未知键、
#      超出区间的键会被静默跳过，重复键不会重复生成，空列表则成功生成 0 个样本。
#   2. './problem_list.json' 是相对进程 cwd 的硬编码路径，不支持命令行覆盖，也不随
#      -s 样本文件所在目录变化。注意 Check_Opt_Samples.py 写的是
#      ./Samples/problem_list2.json 与 fixed2 样本 JSON；若使用其检查结果，需在脚本
#      外部按要求准备 problem_list.json（或调整运行约定），本文件不会自动改名/读取。
#      文件缺失会抛 FileNotFoundError，JSON 损坏会抛 JSONDecodeError；代码未捕获这些
#      异常，且它们发生在样本读取和索引校验之后、生成循环之前。
#   3. sys.path 只追加相对 cwd 的 './Opt_Definition/'，不追加 Gen_Opt_Samples.py 使用
#      的 ../DSP_Explorer 与 ../Opt_Definition/。attr_names/name_mapping 在本文件本地
#      定义，所以无需导入 Sampling，但六个模板的导入仍须依赖当前路径配置成功。
#      HLS 模板默认路径同样相对 cwd，执行 absolute() 后还要求目录实际存在。
#   4. 样本索引沿用原版：先验证 0<=start_idx<总条目数；num<0 取到末尾，否则终点为
#      start_idx+num；终点超过总数抛 ValueError。num=0 时仍校验路径/加载问题列表，
#      但范围为空，不会生成样本。此处判断的是 JSON 字典的枚举位次，不是键的数值。
#   5. 伪权重来自未固定种子的 numpy 全局随机数，仅供模板写出代码/权重文件，不代表
#      训练权重或已通过综合；dict_to_conv 固定 n=0，所有宏名以 CONV_0_ 开头。
#   6. 生成文件使用未指定 encoding 的 open('w')；样本键和路径直接进入 C++/Tcl 文本，
#      不转义。键含路径分隔符、绝对路径、不可信内容或 UTF-8 不兼容默认代码页时可能
#      失败/越出预期目录。本文件仅添加注释，不处理这些原实现风险。
#   7. 输出目录采用 is_dir() 后按需创建，不验证已有文件是否来自同一问题/版本，也不
#      回滚中途失败留下的半套目录；counter 仅在 gen_pseudo_opt 成功返回后加一。
#      HLS 模板/占位键/Config 字段缺失或权重尺寸不合法等错误会中断循环，前面的
#      样本仍保留，且不会执行末尾的成功计数打印。
# ============================================================================
# 顶部导入沿用生成器所需模块：argparse/json/pathlib 处理命令行、样本及路径，
# Template 负责文本占位替换，time.ctime 写入生成文件头，numpy 生成伪权重。
# 本文件不导入 Sampling，也不导入 DSP Explorer；math 等为与通用模板代码共用的保留导入。
import argparse
import time
import numpy as np
import math
import json
import pathlib
from string import Template
import sys
# 只追加相对 cwd 的模板定义搜索目录（不是相对本文件）；与 Gen_Opt_Samples.py 的
# ../DSP_Explorer、../Opt_Definition 路径不同。下面导入六个 Opt 模板，必须保证
# './Opt_Definition/' 或已有 sys.path 中能找到对应模块，否则导入阶段即失败。
sys.path.append('./Opt_Definition/')

# 六个模板类：FP 家族（含 DW/LUT 组合）与 KP 家族（含 LUT 变体）；用于 conv_to_opt
# 按样本 Type 还原具体对象，并调用其生成 HLS 算子/权重代码的能力。
from ConvOpt_FP import FP_Opt_Templates
from ConvOpt_FP_LUT import FP_LUT_Opt_Templates
from ConvOpt_FP_DW import FP_DW_Opt_Templates
from ConvOpt_FP_DW_LUT import FP_DW_LUT_Opt_Templates
from ConvOpt_KP import KP_Opt_Templates
from ConvOpt_KP_LUT import KP_LUT_Opt_Templates

# 采样属性白名单在本地定义，无需执行 Sampling.py 的顶层代码或 DSP_Explorer 构造；
# 顺序与 Sampling.py 的 attr_names 保持一致，供 dict_to_conv 按 Config 字段名复制。
attr_names = ['k', 'icol', 'irow', 'ich', 'och', 'max_pool', 'abit', 'wbit', 'obit', 'kp',
             'np', 'gb', 'w_sep', 'a_sep', 'simd', 'pe', 'actp', 'kpf', 'in_pe', 'lshift',
             'incbit', 'biasbit', 'pack_flag']

# Config 字段名→C 宏后缀的显式映射。只有此处列出的 18 个字段会在 config.h 中定义
#（缺失的属性由 opt_config 的 hasattr 跳过）；未映射字段包括 max_pool、w_sep、
# a_sep、in_pe、pack_flag。kp→Kp 的大小写有意与 C++ 模板宏名一致。
name_mapping = {
        'k': 'K',
        'ich': 'IN_CH',
        'irow': 'IN_H',
        'icol': 'IN_W',
        'och': 'OUT_CH',
        'abit': 'IN_BIT',
        'wbit': 'W_BIT',
        'incbit': 'INC_BIT',
        'biasbit': 'BIAS_BIT',
        'obit': 'OUT_BIT',
        'simd': 'SIMD',
        'pe': 'PE',
        'lshift': 'L_SHIFT',
        'actp': 'ACTP',
        'kp': 'Kp',
        'np': 'Np',
        'gb': 'GUARD_BIT',
        'kpf': 'KPF'
    }
    # name_mapping 的键集合固定为 18 项，后续 HLS 宏由它而非 attr_names 决定。


# 目录条目工具：只返回直接子项路径字符串（反斜杠→正斜杠）并排除 debug.hpp；
# 不复制模板、不验证类型/后缀，也不排序，结果顺序随文件系统可能变化。
def get_hls_template_list(path):
    """
    列出 HLS 模板目录中的全部直接条目，并转成正斜杠字符串路径。

    参数：
        path：pathlib.Path 目录；main 中由 -t 参数 absolute() 得到，也可传入相对路径。
    返回：
        list[str]：对 path.iterdir() 的每个直接子项（该函数不检查 is_file/后缀），
        将 str(file) 中的反斜杠替换为 '/'（适配 C++ include/Tcl add_files）；
        只跳过路径拆分后最后一段恰为 'debug.hpp' 的条目；不递归遍历子目录。
    关键步骤：遍历目录→规范化分隔符→排除 debug.hpp→保持 iterdir 的原始顺序输出。
    注意：目录不存在/无权限时 iterdir 抛异常；顺序依赖文件系统，生成的 include/
          add_files 顺序可能变化；若 path 为相对路径，结果也相对而非自动绝对化。
    """
    hls_list = []
    for file in path.iterdir():
        file_name = str(file).replace("\\", "/")
        if file_name.split('/')[-1] == 'debug.hpp':
            continue
        hls_list.append(file_name)

    return hls_list
    # 返回模板路径列表，不改变目录内容；调用方负责转义/顺序只会影响生成文本顺序。

# accel_temp：conv_layer.cpp 的字符串模板（本字符串内容保持原样，仅在外部加注释）。
# 作用：按采样样本生成带 HLS pragma 的顶层函数 conv_operator，包含 AXI stream 输入/
# 输出、reps AXI-Lite 控制、DATAFLOW 与权重/增量/偏置数组 partition，并插入
# ${sampled_opt} 作为具体算子实现；${hls_templates} 为 include 行，${Out_BW} 是
# 输出流元素位宽表达式，${INP_BW} 为输入位宽，${No} 为 conv.n(0)，${debug_path}
# 为调试输出目录，${opt_name}/${computer_time} 仅注释。出现 $ 的占位符由 substitute
# 在 opt_hls 中一次性填值；不要向模板字符串内部插入注释，避免改变生成文本/代码。
accel_temp = Template('''/********************************************************************************
* Operator Name: ${opt_name}
* Filename: conv_layer.cpp
* Date: ${computer_time}
* Description: this file is generated for sampling operator configurations
********************************************************************************/
//#define DEBUG
//#include "debug.hpp"

#include <fstream>
#include <iostream>
#include <string>
using namespace std;
#include "config.h"
#include "weights.hpp"
#include <ap_int.h>
#include <stdint.h>

${hls_templates}

#define INP_BW ${INP_BW}

string output_path = "./${debug_path}/";

void conv_operator(stream<ap_uint<INP_BW> > &conv0_in, stream<ap_uint<${Out_BW}> > &out,
                      const unsigned reps=1){
#pragma HLS INTERFACE axis register both port = out
#pragma HLS INTERFACE axis register both port = conv0_in
#pragma HLS INTERFACE s_axilite port = reps bundle = control
#pragma HLS INTERFACE s_axilite port = return bundle = control

#pragma HLS ARRAY_PARTITION variable = conv_${No}_w complete dim = 1
#pragma HLS ARRAY_PARTITION variable = conv_${No}_inc complete dim = 1
#pragma HLS ARRAY_PARTITION variable = conv_${No}_bias complete dim = 1
#pragma HLS DATAFLOW

${sampled_opt}
}
''')
# accel_temp 定义结束（原模板字符串逐字保留）；其中占位符由 opt_hls 调用填充。

# tcl_template：Vivado HLS 工程脚本模板（保持原样）。${proj_name} 为工程名，
# ${add_templates} 是各 HLS 模板源文件 add_files 行，${clock_cycle} 为时钟周期（ns），
# ${opt_name}/${computer_time} 写头部。固定 set_top conv_operator、solution1、器件
# xczu3eg-sbva484-1-e、csynth_design 与 syn/RTL/verilog/ip_catalog 导出；增加
# add_files 时只替换占位值，不改此模板结构。
tcl_template = Template("""#********************************************************************************
#* Operator Name: ${opt_name}
#* Filename: hls_proj.tcl
#* Date: ${computer_time}
#* Description: script for generating HLS project
#********************************************************************************/
open_project ${proj_name} 
set_top conv_operator

${add_templates}

add_files ../src/conv_layer.cpp
add_files ../src/config.h
add_files ../src/weights.hpp
open_solution "solution1"
set_part {xczu3eg-sbva484-1-e}
create_clock -period ${clock_cycle} -name default
csynth_design
export_design -flow syn -rtl verilog -format ip_catalog
exit
""")
# tcl_template 定义结束；生成工程脚本只写文本，真正的 HLS 综合由 Run_samples.py
# 在工程 hls 目录执行 vivado_hls -f hls_proj.tcl，不在本脚本发生。

# para_template：weights.hpp 的头部（注释、_WEIGHTS_HPP_ 保护、#include <ap_int.h>），
# 在 opt_para 中拼接模板对象的 write_weights() 字符串和 #endif；权重数组的 C++ 语法
# 由外部 Opt 模板生成，原脚本只负责头尾与文件写入。
para_template = Template('''/********************************************************************************
* Operator Name: ${opt_name}
* Filename: weights.hpp
* Date: ${computer_time}
* Description: weights file for the operator
********************************************************************************/

#ifndef _WEIGHTS_HPP_
#define _WEIGHTS_HPP_
#include <ap_int.h>

''')
# para_template 定义结束；文件后续拼接 opt.write_weights() 与 #endif。

# config_template：config.h 的头部（注释、_CONFIG_H_ 保护）；其后的宏由 opt_config
# 按 name_mapping 动态生成，最后追加 #endif。不要在此模板里手写具体算子宏值。
config_template = Template('''/********************************************************************************
* Operator Name: ${opt_name}
* Filename: config.h
* Date: ${computer_time}
* Description: configuration file for the operator
********************************************************************************/

#ifndef _CONFIG_H_
#define _CONFIG_H_

''')
# config_template 定义结束；行 141 的 ConvParam 为动态属性占位容器。

class ConvParam:
    """
    采样参数还原阶段的轻量动态容器类。

    类体仅 `...`，没有显式字段/方法；dict_to_conv 创建实例后先写入 n=0，再按
    attr_names 从样本 Config 复制属性，最后追加 numpy 数组 w、inc、bias。
    模板实现（conv_to_opt 选中的 *_Opt_Templates）会读取这些属性生成 HLS 代码。
    未赋值属性会被 hasattr 跳过或直接触发 AttributeError，类本身不做校验。
    """
    ...

# 样本→算子还原与合成权重：JSON 的 Config 只保存了数值，模板在生成 HLS 时需要
# 实际数组，因此这里用伪随机整型数组补齐 w/inc/bias；随后 conv_to_opt 才能实例化。
def dict_to_conv(sample_dict):
    """
    把样本中的 Type/Config 还原为动态 ConvParam，并生成合成权重数组。

    参数：
        sample_dict：样本 JSON 的一项，至少含 'Type'（Packing 等元信息）和 'Config'
                     （采样器保存的字段）。不会修改输入字典本身。
    返回：
        (conv, opt_type)：
          conv：新 ConvParam；先设 n=0（固定模板索引，用于 CONV_0_* 等宏名），再
                复制 Config 中命中 attr_names 的字段；随后追加伪随机数组：
                  w：shape [och, ich, k, k]（注释 [och, ich, kr, kc]），np.int32；
                  inc：shape [och]，np.int64；
                  bias：shape [och]，np.int64；
          opt_type：原 sample_dict['Type'] 对象引用（不 copy）。
    关键步骤：
        1. 新建容器并 setattr(conv,'n',0)，读取 Type/Config；
        2. 按本文件本地 attr_names（与 Sampling.py 同序）过滤复制 Config 属性，未知键忽略，缺失字段不会补默认；
        3. w = np.round((2**(wbit-1)-1)*(2*U-1)).astype(np.int32)，
           inc = np.round((2**(incbit-1)-1)*(2*U-1)).astype(np.int64)，
           bias = np.round((2**(biasbit-1)-1)*(2*U-1)).astype(np.int64)，
           其中 U 为 numpy.random.rand 产生的 [0,1) 均匀数组，2U-1 映射至 [-1,1)，
           对称量化到约 ±(2^(bit-1)-1)，浮点四舍五入后转固定整数类型；w 同时按 k 与
           och/ich 生成四维卷积核，inc/bias 按输出通道生成一维数组。
    注意：依赖全局 numpy RNG，无随机种子/每次调用结果不同；伪权重可能全为 0 或重复，
          仅用于后续生成 HLS 代码，并不代表训练得到的模型参数。Config 若缺 wbit、
          incbit、biasbit、och、ich、k 等字段，会在此抛 KeyError/AttributeError；
          位宽过大可能使 int32/int64 转换溢出/截断，代码未做范围验证。
    """
    conv = ConvParam()
    # 统一设 n=0：所有算子模板都用这个层编号拼接变量名/宏名（如 CONV_0_PE），
    # 当前流程一次只生成一个独立工程；不来自 JSON 的 n 字段（attr_names 中无 n）。
    setattr(conv, 'n', 0)
    opt_type = sample_dict['Type']
    opt_config = sample_dict['Config']
    # 白名单复制：仅 Config 中 attr_names 命名的属性进入 conv；未知字段丢弃，字段缺失
    # 不报错（到后续伪权重/模板使用时才可能因缺属性异常）。值保持 JSON 反序列化类型。
    for attr in attr_names:
        if attr in opt_config:
            setattr(conv, attr, opt_config[attr])

    # 以下为“伪参数”而非真实训练权重：具体公式、形状与 RNG 说明见函数 docstring；
    # 三行分别生成四维卷积核 w 与每个输出通道的 inc/bias，位宽指数决定对称幅值上限。
    # generate pseudo parameters
    # w 形状 [och, ich, k, k]；np.random.rand 产生 [0,1)，乘2减1映射至 [-1,1)，
    # (2**(wbit-1)-1) 为对称有符号定点最大正幅值；np.round 后 astype(np.int32) 存整数。
    # 注意没有设置 numpy 随机种子，每次执行/重试都会改变伪权重的具体数值。
    conv.w = np.round((2**(conv.wbit-1) - 1) * (np.random.rand(conv.och, conv.ich, conv.k, conv.k)*2 - 1)).astype(np.int32)    # [och, ich, kr, kc]
    # inc（增量/偏置增量）只随输出通道 och 变化，使用 incbit 位宽幅值，np.int64 存储；
    # 与 w 共享全局 numpy RNG，形状/类型与模板 write_weights 的生成约定需一致。
    conv.inc = np.round((2**(conv.incbit-1) - 1) * (np.random.rand(conv.och)*2 - 1)).astype(np.int64)
    # bias（偏置）同样为长度 och 的 int64 数组，幅值由 biasbit 决定；与 inc 分别采样，
    # 二者连同 w 渲染进 weights.hpp。位宽过大时指数/转换可能溢出（无校验）。
    conv.bias = np.round((2**(conv.biasbit-1) - 1) * (np.random.rand(conv.och)*2 - 1)).astype(np.int64)

    return conv, opt_type
    # 返回 opt_type 原字典引用；调用方 gen_pseudo_opt 再读取 Packing 与 Latency。

# 生成 Tcl 工程脚本：模板目录条目转为 add_files；工程名与周期依赖调用参数；
# 文件写入要求 hls_dir 已存在（gen_pseudo_opt 的 hls 子目录），不负责 mkdir。
def opt_tcl(opt_name, hls_dir, template_path, clock_cycle=4):
    """
    用 tcl_template 生成 hls/hls_proj.tcl，配置 HLS 顶层、源文件、目标器件与时钟。

    参数：
        opt_name：样本键，用于注释中的 Operator Name 和工程名 "<opt_name>_hls"。
        hls_dir：pathlib.Path，已存在的 hls 目录（gen_pseudo_opt 创建），文件直接写在其下。
        template_path：模板目录 Path；仅用于 get_hls_template_list 构造 add_files 列表，
                        tcl 模板本身不引用 ${template_path}（substitute 仍可传多余键）。
        clock_cycle：默认 4，通常由 gen_pseudo_opt 传入 opt_type['Latency']（float ns）；
                     经 str() 暂加入模板，最终进入 create_clock -period。
    返回：
        None；成功写 hls_dir/hls_proj.tcl，失败抛异常（不捕获/不清理半文件）。
    关键步骤：
        1. 列出 template_path 条目并拼成每行 "add_files <正斜杠路径>\\n" 的 add_templates；
        2. Template.substitute 填充 proj_name、template_path、clock_cycle、opt_name、
           computer_time=time.ctime() 与 add_templates；模板写死 set_top conv_operator、
           add_files ../src/{conv_layer.cpp,config.h,weights.hpp}、open_solution
           "solution1"、set_part xczu3eg-sbva484-1-e、create_clock、csynth_design、
           export_design -flow syn -rtl verilog -format ip_catalog、exit；
        3. 以默认文本编码 open('w') 并 print(content,file=f) 写文件（补末尾换行）。
    注意：相对路径 ../src 是按 HLS 在 hls_dir 运行时解析；工程名/模板路径未转义，
          含空格或特殊字符可能出问题；缺少模板目录条目/权限/缺占位键都会异常。
    """
    hls_templates_list = get_hls_template_list(template_path)
    add_templates = ''
    # 将每个 HLS 模板文件（绝对路径字符串）拼为 add_files 命令；路径分隔符已规范为 /，
    # 但路径中空格/特殊字符没有 shell/Tcl 引用，来自可信模板目录时才安全。
    for file in hls_templates_list:
        add_templates += f'add_files {file}\n'

    # 填充 Tcl 模板；clock_cycle 显式 str 化，子目录样本键做 proj_name 后缀。模板中
    # 未使用 template_path，但 substitute 允许传入额外关键字；所有占位符必须齐全，
    # 否则 KeyError。computer_time 为本地 ctime 字符串，仅影响文件注释与可重现性。
    content = tcl_template.substitute(proj_name=str(opt_name)+"_hls", template_path=str(template_path).replace("\\", "/"),
                                      clock_cycle=str(clock_cycle), opt_name=str(opt_name), computer_time=time.ctime(), add_templates=add_templates)
    # 以默认编码覆盖写 hls_proj.tcl；print 追加换行；未调用 open(..., encoding=...)。
    with open(hls_dir / 'hls_proj.tcl', 'w') as f:
        print(content, file=f)
        # tcl 文件写完后函数无返回值；Run_samples.py 期望在该 hls 目录找到此 tcl 脚本。

# 生成 HLS C++ 顶层文件：先确定打包方式对应的输出流位宽表达式，再把 include、
# 调试目录、算子模板动态代码与输入位宽填入 accel_temp；最后写 conv_layer.cpp。
def opt_hls(opt, opt_name, Packing, src_dir, template_path):
    # debug 目录位于 src 下供模板 C++ 输出调试数据；只创建空目录，不生成 debug.hpp
    #（get_hls_template_list 还会显式跳过名为 debug.hpp 的条目）。已存在则复用。
    """
    生成 src/conv_layer.cpp：把算子模板的内联 HLS 指令代码与顶层接口封装进 C++ 文件。

    参数：
        opt：conv_to_opt 返回的某个 Opt 模板实例，提供 conv、gen_operator_for_sampling()。
        opt_name：样本键，仅供注释/日志标识。
        Packing：'FP' 或 'KP'，决定输出流位宽宏表达式；其它值会导致 Out_BW 未定义。
        src_dir：pathlib.Path，已存在的 src 目录，写 conv_layer.cpp 并必要时创建 debug 子目录。
        template_path：HLS 模板目录 Path，条目被转换成 #include "<绝对或传入路径>" 行。
    返回：
        None；生成/覆盖 src/conv_layer.cpp，创建空 src/debug/（若不存在）。
    关键步骤：
        1. hls_debug_dir=src_dir/'debug'，不存在则 mkdir()（不递归）；保留供 C++ 输出路径
           引用，但 get_hls_template_list 会排除 debug.hpp，不把它加入 includes；
        2. 依 Packing 计算 Out_BW 字符串：FP 为
           'CONV_<n>_PE * CONV_<n>_OUT_BIT'；KP 为
           'CONV_<n>_PE * CONV_<n>_Kp * CONV_<n>_OUT_BIT'（n 由 conv.n=0 固定，KP 额外
           乘核打包因子 Kp）；这些宏由 opt_config 生成的 config.h 提供（前提映射包含）；
        3. 获取模板列表，拼成每行 '#include "<路径>"' 的 hls_templates；
        4. accel_temp.substitute 填 opt_name、No=str(n)、debug_path（反斜杠转正斜杠）、
           computer_time、Out_BW、hls_templates、sampled_opt=模板生成的内联代码、
           INP_BW=str(in_pe*abit)（输入流位宽）；模板包含 HLS AXI stream/返回/数组
           partition 与 DATAFLOW pragmas，并定义 conv_operator 顶层；
        5. 默认文本编码 open('w') + print 写 src/conv_layer.cpp（覆盖已有文件）。
    注意：时间戳/调试目录来自运行环境，可能影响可重复生成；模板/键特殊字符无转义；
          opt.gen_operator_for_sampling() 的输出和包含路径需后续 HLS 编译器可接受；
          写文件默认编码未指定；若 debug 路径不存在/同名文件则 mkdir 报错。
    """
    hls_debug_dir = src_dir / 'debug'
    if not hls_debug_dir.is_dir():
        hls_debug_dir.mkdir()
    if Packing == 'FP':
        # Out_BW：一个输出流字的位宽表达式。FP 按 PE 个输出位宽并列；KP 还乘核打包 Kp。
        # 这里只是宏表达式字符串，数值由 config.h 的 CONV_0_* 宏在 C++ 编译时展开。
        Out_BW = f'CONV_{opt.conv.n}_PE * CONV_{opt.conv.n}_OUT_BIT'
    elif Packing == 'KP':
        Out_BW = f'CONV_{opt.conv.n}_PE * CONV_{opt.conv.n}_Kp * CONV_{opt.conv.n}_OUT_BIT'

    # hls_templates：将模板目录直接条目的完整路径写成 C++ include 指令，每行一个；
    # 路径已转正斜杠；不检验扩展名，不排序；模板文件缺失/包含路径含空格的风险同上。
    hls_templates_list = get_hls_template_list(template_path)
    hls_templates = ''
    for file in hls_templates_list:
        hls_templates += f'#include "{file}"\n'

    # 用当前样本填充 accel_temp：opt.gen_operator_for_sampling() 产生 ${sampled_opt}
    #（具体算子内联代码/数组划分）；INP_BW=in_pe*abit（输入流元素位宽），Out_BW 为上面
    # 的表达式字符串，No 为 conv.n(0)，debug_path 是 src/debug 的正斜杠字符串。
    # substitute 只替换一次，insert 的值即使含 $ 也不会再次当占位符解释。
    content = accel_temp.substitute(opt_name=opt_name, No=str(opt.conv.n), debug_path=str(hls_debug_dir).replace("\\", "/"),
                                    computer_time=str(time.ctime()), Out_BW=Out_BW, hls_templates=hls_templates,
                                    sampled_opt=opt.gen_operator_for_sampling(), INP_BW=str(opt.conv.in_pe * opt.conv.abit))

    # 写 src/conv_layer.cpp，默认编码覆盖，print 补换行；若失败会抛异常并可能留下半文件。
    with open(src_dir / 'conv_layer.cpp', 'w') as f:
        print(content, file=f)
        # conv_layer.cpp 写完后返回 None；sampled_opt 内容来自 Opt 模板，不由本文件实现。

# weights.hpp：头部来自 para_template，数组/常量内容由 Opt 模板的 write_weights()
# 生成，末尾关闭包含保护。原实现没有对写出的 C++ 做独立语法校验。
def opt_para(opt, opt_name, src_dir):
    """
    生成 src/weights.hpp：写头部注释、包含保护/头文件，并拼接模板导出的权重定义。

    参数：
        opt：Opt 模板实例，必须提供 write_weights() 方法并已具有 dict_to_conv 生成的
             w/inc/bias 等数组/参数；权重文本由该模板的 C++/HLS 逻辑产生。
        opt_name：样本键，仅用于头部 Operator Name 注释。
        src_dir：pathlib.Path，已存在的 src 目录；覆盖写 src/weights.hpp。
    返回：
        None；文件内容 = para_template.substitute（含 _WEIGHTS_HPP_ 保护宏、
              #include <ap_int.h> 和注释）+ opt.write_weights() + '#endif'，
              print 写文件并补末尾换行。
    关键步骤：Template 填 opt_name/computer_time(time.ctime())→追加模板方法生成的
              权重/增量/偏置定义→追加结束保护宏→写文件。
    注意：未显式指定编码；write_weights() 返回字符串的格式/是否含自己的保护宏由外部
          模板决定；文件打不开或方法异常会直接抛出，可能留下不完整文件。
    """
    content = para_template.substitute(opt_name=opt_name, computer_time=str(time.ctime()))
    content += opt.write_weights()
    content += '#endif'

    with open(src_dir / 'weights.hpp', 'w') as f:
        print(content, file=f)
        # weights.hpp 写入结束；若 write_weights 的文本缺少匹配保护/格式错误，由后续 HLS
        # 编译阶段暴露，而非本脚本检查。

# config.h：参数宏由动态 conv 属性生成；宏名使用固定层编号 0，值保持原语言字符串
# 表示（整型的十进制文本）。只有 name_mapping 列出的属性会被导出。
def opt_config(opt, opt_name, src_dir):
    """
    生成 src/config.h：把当前 ConvParam 中已命名映射的参数写成 C 预处理器宏。

    参数：
        opt：Opt 模板实例，使用其 conv 动态属性与 n（固定 0）生成宏名/数值。
        opt_name：样本键，仅写入头部注释。
        src_dir：pathlib.Path，已存在的 src 目录；覆盖写 src/config.h。
    返回：
        None；文件 = config_template.substitute（注释、_CONFIG_H_ 保护宏）+ 若干
        "#define CONV_<n>_<V> <value>\\n" + '#endif'（print 末尾换行）。
    关键步骤：
        1. 按 name_mapping 的插入顺序遍历 (Config 字段名 → 宏后缀)，例如 k→K、
           ich→IN_CH、irow→IN_H、icol→IN_W、och→OUT_CH、abit→IN_BIT、wbit→W_BIT、
           incbit→INC_BIT、biasbit→BIAS_BIT、obit→OUT_BIT、simd→SIMD、pe→PE、
           lshift→L_SHIFT、actp→ACTP、kp→Kp、np→Np、gb→GUARD_BIT、kpf→KPF；
        2. 仅当 hasattr(opt.conv,k) 时输出 `#define CONV_{conv.n}_{v} {getattr(...)}`，
           例如 conv_last 无 incbit 时跳过；值用 Python 字符串格式化隐式 str()；
        3. 写入 src/config.h（默认编码，print 加换行）。
    注意：不是 attr_names 的所有字段都在映射中；max_pool、w_sep、a_sep、in_pe、
          pack_flag 等不在此生成（INP_BW 等由 conv_layer 模板直接填），修改映射会改变
          HLS 可用宏，不能随意增删。字段缺失不发宏，后续编译可能依赖具体模板用法。
    """
    content = config_template.substitute(opt_name=opt_name, computer_time=str(time.ctime()))
    # 先查属性是否存在再生成：例如某些模板/conv_last 没有 incbit，就不会产生对应宏；
    # 循环顺序即 name_mapping 的插入顺序；未发现属性不告知。np.bool 等若有会打印
    # Python 的 True/False，但当前映射主要是整数；本流程不向宏值做额外类型转换。
    for k, v in name_mapping.items():
        if hasattr(opt.conv, k): # e.g. conv_last has no incbit
            content += f'#define CONV_{opt.conv.n}_{v} {getattr(opt.conv, k)}\n'
    content += '#endif'

    with open(src_dir / 'config.h', 'w') as f:
        print(content, file=f)
        # config.h 写入结束；name_mapping 未覆盖的字段不会出现宏定义，见函数说明。

# 模板还原分支：优先判断 Packing 字符串；FP 下再按 DW 与 LUT 选择四个具体类；
# KP 仅看 LUT（采样阶段已约束 DW=False），未知 Packing 抛 NotImplementedError。
# 返回的模板实例将用于后续配置/权重/HLS 代码生成。
def conv_to_opt(conv, opt_type):
    """
    根据样本 Type 的打包标记选择并实例化对应的 Opt 模板类。

    参数：
        conv：已完成采样字段还原及伪权重生成的 ConvParam 动态对象（通常来自 dict_to_conv）。
        opt_type：样本 Type 字典，需含 'Packing'、'DW'、'LUT'；Latency 不参与此选择。
    返回：
        指定模板实例 opt，六种映射与 Sampling.Random_Opt 保持同一套：
          Packing=='FP' 且 DW：LUT ? FP_DW_LUT_Opt_Templates : FP_DW_Opt_Templates；
          Packing=='FP' 非 DW：LUT ? FP_LUT_Opt_Templates : FP_Opt_Templates；
          Packing=='KP'：LUT ? KP_LUT_Opt_Templates : KP_Opt_Templates（不看 DW）；
          其它 Packing：抛 NotImplementedError(f'{Packing} is not defined!')。
    关键步骤：读取三个标记→按 Packing/DW/LUT 分支选择类→以 conv 构造对象→返回。
    注意：KP 分支忽略 DW 字段（采样器对 KP 固定 DW=False）；模板构造函数可能因缺字段
          或约束失败而抛异常；Type 缺键抛 KeyError；Packing/标记类型应为约定字符串/bool。
    """
    Packing = opt_type['Packing']
    DW = opt_type['DW']
    LUT = opt_type['LUT']
    if Packing == 'FP':
        if DW:
            opt = FP_DW_LUT_Opt_Templates(conv) if LUT else FP_DW_Opt_Templates(conv)
        else:
            opt = FP_LUT_Opt_Templates(conv) if LUT else FP_Opt_Templates(conv)
    elif Packing == 'KP':
        opt = KP_LUT_Opt_Templates(conv) if LUT else KP_Opt_Templates(conv)
    else:
        raise NotImplementedError(f'{Packing} is not defined!')

    return opt
    # 返回已构造的 Opt 模板实例（不是前缀开关或类对象）；模板构造可能已消耗伪权重。

# 单样本生成总控：先还原/实例化（会消耗 numpy RNG），再准备目录，最后按
# config.h→weights.hpp→conv_layer.cpp→hls_proj.tcl 顺序生成；没有 catch/回滚。
def gen_pseudo_opt(path, template_path, opt_name, sample_dict):
    """
    为单个样本创建目录树，并生成完整的四类 HLS 源文件（不运行 Vivado HLS）。

    参数：
        path：已存在的生成根目录（pathlib.Path，main 校验后传入并已 absolute）。
        template_path：HLS 模板目录（用于列出 include 与 add_files，不复制模板）。
        opt_name：样本键；作为 <path>/<opt_name> 子目录名并用于工程/注释，未转义/校验。
        sample_dict：该键对应的样本 {Type, Config} 字典。
    返回：
        None；成功时目录布局：
          <path>/<opt_name>/src/config.h      ← opt_config
          <path>/<opt_name>/src/weights.hpp   ← opt_para
          <path>/<opt_name>/src/conv_layer.cpp← opt_hls
          <path>/<opt_name>/src/debug/        ← opt_hls 创建的调试输出占位目录
          <path>/<opt_name>/hls/hls_proj.tcl  ← opt_tcl
        不返回 Opt 对象/路径，不写日志；已有同名目录会被复用和部分文件覆盖，不清理旧文件。
    关键步骤：
        1. dict_to_conv(sample_dict) 还原 conv 并生成本次伪权重；读取 Type.Packing；
           conv_to_opt(conv,opt_type) 实例化模板 opt；
        2. 依次确保 sample_dir=<path>/<opt_name>、src_dir、hls_dir 存在（is_dir→mkdir()，
           不递归、不处理同名文件），不会创建 <path> 根目录；如果键含分隔符/父目录不存在
           或目标为文件会在此失败；
        3. 依次生成 config.h、weights.hpp、conv_layer.cpp（含 include 列表和
           gen_operator_for_sampling 代码）、hls_proj.tcl；
        4. Tcl 的 clock_cycle 取 opt_type['Latency']（通常即采样 latency ns），不是固定
           默认 4；该值只用于 create_clock，不做合法性/范围检查。
    注意：如果中途任一生成步骤异常，已生成的前序文件/目录不回滚；不启动 HLS/不检查
          其是否可编译，不检查目录残留；伪权重随机；模板路径、键、特殊字符未转义。
    """
    conv, opt_type = dict_to_conv(sample_dict)
    Packing = opt_type['Packing']
    opt = conv_to_opt(conv, opt_type)

    # 创建 <gen_path>/<opt_name> 及 src、hls 子目录：仅检查 is_dir 后用单层 mkdir()，
    # 不递归建父目录，也不使用 exist_ok；如果路径被普通文件占用会抛 FileExistsError。
    # gen_path 本身由 main 校验存在，但 opt_name 若包含分隔符/.. 可能越出预期层级。
    sample_dir = path / str(opt_name)
    if not sample_dir.is_dir():
        sample_dir.mkdir()

    src_dir = sample_dir / 'src'
    if not src_dir.is_dir():
        src_dir.mkdir()

    hls_dir =sample_dir / 'hls'
    if not hls_dir.is_dir():
        hls_dir.mkdir()

    # 以下四步依次写出 config.h、weights.hpp、conv_layer.cpp、hls_proj.tcl；
    # 它们只生成文本，不执行 vivado_hls，也不调用 Run_samples.py。
    # Generate files
    opt_config(opt, opt_name, src_dir)
    opt_para(opt, opt_name, src_dir)
    opt_hls(opt, opt_name, Packing, src_dir, template_path)
    # Tcl 时钟周期使用样本 Type['Latency']（浮点 ns）；若 Type 缺 Latency 会 KeyError，
    # 采样默认值来自 candidate_latency。opt_tcl 的 clock_cycle 参数默认 4 仅当直接
    # 调用其时生效，本入口始终显式传入采样值；Latency 不做范围/类型校验。
    opt_tcl(opt_name, hls_dir, template_path, clock_cycle=opt_type['Latency'])
    # 四类文件已全部写完；若前面任一步抛异常，此调用不会执行，可能留下半套产物。

# 仅直接执行本文件时的入口：解析参数、校验目录/起点/终点，再按样本位次切片生成。
# 导入本模块不会自动生成文件（模板/函数定义及 name_mapping 在导入时建立）。
if __name__ == '__main__':
    # 命令行参数：-s/-g 未设 required/default，缺失时为 None 会在后续 open/Path 调用失败；
    # -t 默认相对路径 ../HLS_Templates/，--start-idx 与 --num 为 int 类型（argparse 会做
    # 转换，默认 0 与 -1）。--num<0 表示“到末尾”，不是只取绝对数量或倒数。
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--sample-file', help='file name of operator samples')
    parser.add_argument('-g', '--gen-path', help='path for generating samples')
    parser.add_argument('-t', '--template-path', help='path of hls templates', default='../HLS_Templates/')
    parser.add_argument('--start-idx', help='index for the first sample', default=0, type=int)
    parser.add_argument('--num', help='number of generated samples', default=-1, type=int)
    opt = parser.parse_args()

    sample_file = opt.sample_file
    gen_path = pathlib.Path(opt.gen_path).absolute()
    template_path = pathlib.Path(opt.template_path).absolute()
    
    # 以下检查目录：gen_path 与 template_path 均需已经存在且为目录，不自动创建；
    # absolute() 只按当前 cwd 转为绝对形式，不检查 -s 之后才校验。
    # Check and create paths
    if not gen_path.is_dir():
        raise ValueError(f"Directory {gen_path} doesn't exist!")
    if not template_path.is_dir():
        raise ValueError(f"Directory {template_path} doesn't exist!")

    # 读取样本 JSON（未指定 encoding，使用平台默认），保留文件中的插入顺序；
    # opt_dicts 需为字典，len/items 否则抛异常；total_num 用于下标范围校验。
    with open(sample_file, 'r') as fdict:
        opt_dicts = json.load(fdict)
    total_num = len(opt_dicts)

    # 起点必须满足 0<=start_idx<total_num；空样本集任何 start 都报错（没有 max(0,...)）。
    # 即使 --num 0 也要通过此检查；该限制是原入口行为而非注释新增。
    start_idx = opt.start_idx
    if (start_idx < 0) or (start_idx >= total_num):
        raise ValueError(f"Start idx {start_idx} is illegal or exceeds the maximum length {total_num}.")

    # 结束下标：num<0（任意负值）表示取从 start_idx 到末尾全部剩余；否则为 start+num。
    # 只检查是否超过 total_num，没有对负 num 另算数量；num=0 产生空切片合法但不出产物。
    num = opt.num
    end_idx = total_num if (num < 0) else start_idx + num
    if end_idx > total_num:
        raise ValueError(f'End idx {end_idx} exceeds with start idx {start_idx} and sample number {num}')

    # 过滤结果计数器：只记录成功进入 gen_pseudo_opt 并正常返回的样本数，用于末尾提示。
    # problem_list 的加载放在索引范围校验之后；其路径不取自 -s/-g，而是硬编码相对 cwd。
    counter = 0
    # 固定读取 './problem_list.json'（相对当前工作目录，open 未指定 encoding），
    # 预期 JSON 为问题样本键组成的列表。该文件不由本脚本创建或更新；若 cwd 不存在该
    # 文件会抛 FileNotFoundError。尤其注意 Check_Opt_Samples.py 的输出文件名/目录不同，
    # 不能想当然地认为检查脚本生成的问题清单会在此处自动生效。
    with open('./problem_list.json', 'r') as fdict:
        # 解析问题键集合；此处不做 list 类型、元素为字符串、重复键或键是否存在于样本中的
        # 校验。JSON 语法错误会抛 JSONDecodeError；得到的 problem_list 仅用于下面的成员
        # 判断（若误给非可迭代类型，in 运算可能抛 TypeError），不会修改原 opt_dicts。
        problem_list = json.load(fdict)
    # 先回显整个问题清单，再开始过滤；清单较长时可能输出多行 repr，仅用于人工核对，
    # 不属于成功生成样本的证明，也不依赖排序。
    print('Problem List:')
    print(problem_list)
    # enumerate 的 idx 是样本 JSON 对象中的插入顺序位次，而不是样本 key。即使当前项
    # 不在 problem_list，也消耗 idx；因此区间过滤与键过滤独立，未知键不会报错或占位。
    for idx, (k, v) in enumerate(opt_dicts.items()):
        # 两个条件同时成立才生成：位次落在 [start_idx,end_idx)，且 key 是问题清单的成员。
        # 空清单不会生成任何样本；重复项不会使同一键生成多次；清单中的未知键被静默忽略。
        # 这里的 k in problem_list 是顺序无关的成员测试，不改变原字典的工作流/输出布局。
        if (idx >= start_idx) and (idx < end_idx) and (k in problem_list):
            # 触发与普通生成相同的流程：还原 ConvParam/模板、生成伪权重并写出四类骨架文件。
            # 仅传入命中的键和对应样本字典；任一步失败都会向外抛异常，不会继续后续匹配项。
            gen_pseudo_opt(gen_path, template_path, k, v)
            # 仅在 gen_pseudo_opt 完整返回后计数；计数用于结尾的“成功生成 N 个”提示，并不代表
            # 已综合、已验证或产物可编译，也不会检查目录中是否存在全部目标文件。
            counter += 1

    # 循环结束后打印本次成功生成数；零也是合法的成功完成（如清单为空或区间内无命中）。
    # 若循环中抛异常则不会执行此打印；脚本不返回计数给调用者，也不执行 HLS 综合。
    print(f"Successfully generated {counter} samples!")
    # 主入口结束：没有返回值，也不写入/更新样本 JSON 或问题清单。counter=0 的提示
    # 可能来自空清单/仅未知键/区间为空，应根据筛选条件和产物目录另行核对生成情况。
    # 典型后续是让 Run_samples.py 指向包含这些 <key>/ 的 gen_path 与同批样本。
