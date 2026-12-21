# -*- coding: utf-8 -*-
# ============================================================================
# 文件：Sampling/Check_Opt_Samples.py
# 作用：检查优化算子样本的权重形状是否超过 4096 约束；对越界样本调用
#       Random_Opt 重抽并替换，输出修复后的 JSON 与问题样本键列表。
# 流程位置：位于生成/采样之后、HLS 生成或训练数据集整理之前，是 Sampling
#       目录的离线数据质检脚本；依赖同目录 Sampling.py 与 Gen_Opt_Samples.py。
# 主要输入：命令行 -s/--sample-file 指定的样本 JSON（键为 Sample_x，值含 Type、
#       Config）；依赖相对路径 ../DSP_Explorer 与 ../Opt_Definition 下的模板。
# 主要输出：固定写 ./Samples/opt_10000_fixed2.json（缩进 4）及
#       ./Samples/problem_list2.json（问题样本键数组）；同时打印列表与数量。
# 注意事项：
#   1. 必须从含 Samples/ 和相应相对目录的目录（通常为 Sampling/）运行；源文件
#      读取未显式指定编码，输出固定为 UTF-8、固定文件名且会覆盖已有文件。
#   2. 硬编码跳过前 1896 个样本（idx<1896），不会检查也不输出这些样本的变化。
#   3. 问题样本最多重抽 100 次；失败时打印信息后 exit(0)，不回写任何结果文件。
#   4. 仅比较重复性与新样本的 constraint_flag，不重新检查 weight_shape 上界；
#      成功替换后不把新 attr_vec 加入 sample_tuple，替换项之间可能重复。
#   5. 依赖脚本相对 sys.path 能导入 ConvOpt 模板；缺少模块时导入即失败。
# ============================================================================
# 标准库：argparse 解析命令行，json 读写样本，pathlib 仅为原始导入保留。
import argparse
import time
import numpy as np
import math
import json
import pathlib
from string import Template
import sys
# 依赖 Dinog 模板时 sys.path.append 指向相对于当前 cwd 的路径，不会自动相对本文件；
# 必须在项目约定目录运行，否则下面六个 Opt_Definition 导入可能失败。
sys.path.append('../DSP_Explorer/')
sys.path.append('../Opt_Definition/ConvOpt_FP/')
sys.path.append('../Opt_Definition/ConvOpt_FP_DW/')
sys.path.append('../Opt_Definition/ConvOpt_FP_DW_LUT/')
sys.path.append('../Opt_Definition/ConvOpt_FP_LUT/')
sys.path.append('../Opt_Definition/ConvOpt_KP/')
sys.path.append('../Opt_Definition/ConvOpt_KP_LUT/')

# 导入六种 Packing/资源组合的模板类：FP、FP_LUT、FP_DW、FP_DW_LUT、KP、KP_LUT；
# 由 conv_to_opt 根据 Type 中的 Packing/DW/LUT 选择对应具体类。
from ConvOpt_FP import FP_Opt_Templates
from ConvOpt_FP_LUT import FP_LUT_Opt_Templates
from ConvOpt_FP_DW import FP_DW_Opt_Templates
from ConvOpt_FP_DW_LUT import FP_DW_LUT_Opt_Templates
from ConvOpt_KP import KP_Opt_Templates
from ConvOpt_KP_LUT import KP_LUT_Opt_Templates

# 复用采样工具的候选枚举/属性元组，以及样本生成器的双向转换函数；
# attr_to_tuple 的输出顺序由 Sampling.attr_names 决定，并附加 latency。
from Sampling import attr_names, attr_to_tuple, Random_Opt
from Gen_Opt_Samples import dict_to_conv, conv_to_opt
# 导入绑定后，check_opt 每次都会按输入重建 conv/opt，不在模块级共享对象。

def check_opt(sample_dict):
    """
    将单个样本字典还原为算子并检查权重形状是否超过 4096。

    参数：sample_dict 为样本 JSON 的一项，必须含 Type（Packing/Latency 等）和
          Config（各轴/并行度/位宽字段），由本文件 import 的 Gen_Opt_Samples 解析。
    返回：三元组 (flag, conv, latency)：
          flag=True 表示 max(opt.weight_shape())>4096，需要修复；
          conv 为 dict_to_conv 得到的算子参数对象；latency=float(Type['Latency'])。
    关键步骤：dict_to_conv 还原 conv/Type；conv_to_opt 按 Packing 新建相应 Opt 对象，
              调用 weight_shape() 取形状集合的最大值并与 4096 比较。
    注意：仅检查最大权重形状，不检查缓存/并行因子约束；conv_to_opt 对不支持的
          Packing 会抛 NotImplementedError；输入缺失字段同样会直接抛 KeyError。
    """
    conv, opt_type = dict_to_conv(sample_dict)
    Packing = opt_type['Packing']
    opt = conv_to_opt(conv, opt_type)
    # debug
    # 越界判定：权重形状分量最大值大于 4096 即标记为问题样本（严格大于，不含等于）。
    if max(opt.weight_shape()) > 4096:
        flag = True
    else:
        flag = False

    return flag, conv, float(opt_type['Latency'])
    # 返回标志、还原后的 conv 与浮点 latency；Packing 在此仅作局部变量未返回。

# 以下为顶层主流程：解析样本文件，检查除硬编码前缀以外的样本，再尝试逐项重抽。
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 唯一启用的命令行参数：待修复样本 JSON 路径；其它参数在原文件中被注释。
    parser.add_argument('-s', '--sample-file', help='file name of operator samples')
    # parser.add_argument('-g', '--gen-path', help='path for generating samples')
    # parser.add_argument('-t', '--template-path', help='path of hls templates', default='../HLS_Templates/')
    # parser.add_argument('--start-idx', help='index for the first sample', default=0, type=int)
    # parser.add_argument('--num', help='number of generated samples', default=-1, type=int)
    opt = parser.parse_args()

    sample_file = opt.sample_file
    # gen_path = pathlib.Path(opt.gen_path).absolute()
    # template_path = pathlib.Path(opt.template_path).absolute()
    
    # # Check and create paths
    # if not gen_path.is_dir():
    #     raise ValueError(f"Directory {gen_path} doesn't exist!")
    # if not template_path.is_dir():
    #     raise ValueError(f"Directory {template_path} doesn't exist!")

    # 读取源样本 JSON（未指定 encoding，使用平台默认编码）并保留原始字典结构。
    with open(sample_file, 'r') as fdict:
        opt_dicts = json.load(fdict)
    total_num = len(opt_dicts)

    # sample_tuple 用 tuple 保存已见属性向量；problem_list 记录需替换的样本键。
    sample_tuple = ()
    problem_list = []
    for idx, (k, v) in enumerate(opt_dicts.items()):
        # 原脚本硬编码跳过前 1896 项：这些项保持原样、不进入重复性记录，也不参与检查。
        if idx < 1896:
            continue
        # 解析并检查该样本；flag 为权重形状是否超界，latency 转为 float 供属性向量使用。
        flag, conv, latency = check_opt(v)

        # attr_vec 暂存原始已检查样本以进行重复检测；原代码每次 list/tuple 重建，
        # 仅影响效率，不改变顺序。注意只收集 idx>=1896 的样本属性向量。
        attr_vec = attr_to_tuple(conv, latency)
        temp_list = list(sample_tuple)
        temp_list.append(attr_vec)
        sample_tuple = tuple(temp_list)

        # 只把权重超界的样本键加入修复列表；未超界的样本不会重新采样。
        if flag:
            problem_list.append(k)

    print(problem_list)
    print(len(problem_list))
    # 打印问题键列表及数量，便于人工核对后续修复的目标集合。

    # 逐个问题键尝试最多 100 次 Random_Opt，直到满足约束且属性向量未在已见集合中。
    for key in problem_list:
        for i in range(100):
            # Random_Opt 返回 (constraint_flag, conv, Packing, DW, LUT, attr_vec, latency)；
            # C1 表示采样器报告满足所有约束，C2 表示新属性向量未与已收集样本重复。
            constraint_flag, conv, Packing, DW, LUT, attr_vec, latency = Random_Opt()

            C1 = constraint_flag
            C2 = not attr_vec in sample_tuple

            if C1 and C2:
                # 成功时构造与原始样本兼容的 Type/Config 字典；注意原文件允许 LUT/DW 等字段直接
                # 来自 Random_Opt，不改写为字符串，保持原数据类型。Config 仅保存 conv 真正拥有
                # 的 attr_names 属性，np.integer 被转换成内置 int 以便 json.dump 序列化。
                dict_elem = {'Type': {'Packing': Packing, 'LUT': LUT, 'DW': DW, 'Latency': latency}}
                Config = {}
                for attr in attr_names:
                    if hasattr(conv, attr):
                        val = getattr(conv, attr)
                        if isinstance(val, np.integer):
                            val = int(val)
                        Config[attr] = val
                        
                dict_elem['Config'] = Config

                # 原地覆盖该键对应的样本；替换后没有把新 attr_vec 追加到 sample_tuple，所以
                # 后续重抽/多问题项之间仍可能产生重复（原实现局限，仅注释）。
                opt_dicts[key] = dict_elem

                break

            # 第 100 次（i==99）仍未找到合格新样本：打印失败并以状态码 0 正常退出，
            # 此时前面的内存替换不会保存到任何文件，输入/旧输出文件保持不变。
            if i == 99:
                print(f"Failed to re-sample a new opt within 100 attempts. Exit!")
                exit(0)

    print(f"Finished fixing {len(problem_list)} samples!")
    # 所有问题键都已处理（或未进入修复）：打印修复数量，然后写入两个输出文件。

    # 修复完成才写回：固定相对路径 ./Samples/opt_10000_fixed2.json，indent=4、UTF-8；
    # 目录不存在或不可写会抛异常，不自动 mkdir。
    with open('./Samples/opt_10000_fixed2.json', 'w', encoding='utf-8') as f:
        json.dump(opt_dicts, f, indent=4)

    # 另写问题样本键列表 ./Samples/problem_list2.json（无缩进、UTF-8），便于追踪。
    with open('./Samples/problem_list2.json', 'w', encoding='utf-8') as f:
        json.dump(problem_list, f)


