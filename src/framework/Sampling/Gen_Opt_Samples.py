# -*- coding: utf-8 -*-
# ============================================================================
# 文件：Sampling/Gen_Opt_Samples.py
# 作用：把 Sampling.py 输出的样本字典（Type+Config）还原为 ConvParam 和具体
#       Opt 模板对象，生成供 Vivado HLS 使用的四类文本文件：src/config.h（参数宏）、
#       src/weights.hpp（权重/偏置/增量 C++ 定义）、src/conv_layer.cpp（顶层 HLS
#       函数与 include）、hls/hls_proj.tcl（HLS 综合工程脚本）。同时在内存中生成
#       伪随机权重，使算子模板能够输出权重文件；不在此处启动综合。
# 流程位置：Sample JSON →【本脚本生成 HLS 源码骨架】→ Run_samples.py 调用
#       vivado_hls 生成解决方案/报告 → Collect_samples.py 采集综合结果。
# 主要输入：命令行 -s 样本 JSON、-g 已存在的生成根目录、-t HLS 模板目录（默认
#       ../HLS_Templates/）、--start-idx（0-based 起始样本位次）、--num（数量，负值
#       表示截至末尾）。输入的 Type 需有 Packing/DW/LUT/Latency，Config 需含所
#       选模板/伪权重所需的尺寸、通道与位宽等字段；另需 ../DSP_Explorer、
#       ../Opt_Definition 下模板以及 ../HLS_Templates 目录可导入/读取。
# 主要输出：在 <gen-path>/<Sample_key>/ 下创建/复用目录：src/config.h、
#       src/weights.hpp、src/conv_layer.cpp、src/debug/ 空目录、hls/hls_proj.tcl；
#       不写样本 JSON、不创建 gen_path、不调用 vivado_hls、不清理旧产物。
# 主要依赖：argparse/time/numpy/python-json/pathlib/string.Template/sys；六个
#       ConvOpt_*_Opt_Templates、Sampling.attr_names；HLS 模板目录中的头文件
#       由 opt.gen_operator_for_sampling()/write_weights() 的实现消费。
# 注意事项：
#   1. sys.path 依据当前 cwd 的相对路径追加；HLS 模板默认路径也是相对 cwd，最终
#      转 absolute()。须按项目约定在 Sampling/ 下运行；模板目录不存在会 ValueError。
#   2. 必须先有 gen_path 目录；样本起点须 0<=start_idx<样本总数（空文件/越界报错），
#      终点超过总数报错；num<0 一律取到末尾，不是从末尾倒数；num=0 不生成但校验路径。
#   3. 伪权重使用 numpy 全局随机数且不设种子，每次生成结果可能不同；w/inc/bias
#      仅用于让 HLS 代码可生成/编译的合成数据，不是训练权重或已综合验证的权重。
#      每次 dict_to_conv 固定给 conv.n=0，因此生成宏名均以 CONV_0_ 开头。
#   4. 原代码打开生成文件未显式指定 encoding，且模板路径/样本键会直接拼入
#      C++/TCL（未做转义）；不要传不可信样本键/含特殊字符路径，UTF-8 路径在
#      Windows 默认 GBK 区域设置可能写入失败（本次仅加注释，不改写代码）。
#   5. 模板串与字符串占位符完全保持原样：accel_temp 生成 conv_layer.cpp，用
#      ${opt_name} ${computer_time} ${Out_BW} ${No} ${debug_path} ${hls_templates}
#      ${sampled_opt} ${INP_BW}；tcl_template 用 ${proj_name} ${add_templates}
#      ${clock_cycle} ${opt_name} ${computer_time} 等；para/config 模板只填头部。
#      Template.substitute 对缺键抛 KeyError；所有文件用 print 写入并追加换行。
#   6. 生成目录复用 is_dir()+mkdir()，若同名文件存在/键含路径分隔符会失败；已有
#      工程不清理，可能留下过期的附加文件。单样本生成中途异常会留下不完整目录且
#      不会回滚，前面的样本产物保留；没有进度日志或返回值。
#   7. 样本 Type/Latency 同时决定 Tcl 的 create_clock 周期；字段缺失、模板不匹配、
#      权重数组尺寸/位宽非法等可能导致本脚本或后续 HLS 综合失败。
# ============================================================================
# 顶部导入：argparse/json/pathlib 处理入口与路径，Template 做文本替换，time.ctime
# 写入生成文件头部，numpy 生成伪权重；math 等为原脚本保留导入。
import argparse
import time
import numpy as np
import math
import json
import pathlib
from string import Template
import sys
# 相对 cwd 注册 DSP 搜索器与模板所在目录（不是相对本文件），因此须在项目约定的
# Sampling/ 目录运行；接下来六类模板用于 conv_to_opt 的还原分支。
sys.path.append('../DSP_Explorer/')
sys.path.append('../Opt_Definition/')

# 六个模板类：FP 家族（含 DW/LUT 组合）与 KP 家族（含 LUT 变体）；与原采样器保持
# 相同的类型集合，后续用 opt.gen_operator_for_sampling()/write_weights() 生成代码。
from ConvOpt_FP import FP_Opt_Templates
from ConvOpt_FP_LUT import FP_LUT_Opt_Templates
from ConvOpt_FP_DW import FP_DW_Opt_Templates
from ConvOpt_FP_DW_LUT import FP_DW_LUT_Opt_Templates
from ConvOpt_KP import KP_Opt_Templates
from ConvOpt_KP_LUT import KP_LUT_Opt_Templates

# 只导入采样属性名列表作还原白名单；导入本模块会先执行 Sampling.py 的顶层导入和
# DSP_Explorer 构造，所以需要其依赖可导入。
from Sampling import attr_names

# Config 字段名→C 宏后缀的显式映射。只有此处列出的 18 个字段会在 config.h 中定义
#（缺失的属性由 opt_config 的 hasattr 跳过）；未映射字段包括 max_pool、w_sep、
# a_sep、in_pe、pack_flag。kp→Kp 的大小写是有意与 C++ 模板宏名一致。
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
# config_template 定义结束；行 140 的 ConvParam 为动态属性占位容器。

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
        2. 按 Sampling.attr_names 过滤复制 Config 属性，未知键忽略，缺失字段不会补默认；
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

    hls_dir = sample_dir / 'hls'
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

    # 遍历所有字典项并只对 idx∈[start_idx,end_idx) 调用 gen_pseudo_opt；键 k 作为输出
    # 子目录名，值 v 必须为完整 Type+Config 字典。某样本失败会中断整个循环且不回滚。
    for idx, (k, v) in enumerate(opt_dicts.items()):
        if (idx >= start_idx) and (idx < end_idx):
            gen_pseudo_opt(gen_path, template_path, k, v)
            # 主循环结束：不输出总结日志、不验证生成目录中四类文件是否齐全，也不启动 HLS。
            # 后续典型命令：python Run_samples.py -s 同一 JSON -g 同一 gen_path -b 批大小。
