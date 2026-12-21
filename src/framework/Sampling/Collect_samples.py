# -*- coding: utf-8 -*-
# ============================================================================
# 文件：Sampling/Collect_samples.py
# 作用：收集 Vivado/HLS 已生成工程的两类报告：从 C 综合报告目录的 XML 中取
#       PipelineII 最大值，从综合实现报告 conv_operator_export.xml 中读取
#       AreaReport/Resources 与 TimingReport 数值，合并成 Syn_Res。
# 流程位置：Sampling 的 HLS 运行（Run_samples.py）之后、模型训练/数据分析之前；
#       为每个算子样本附加真实的资源与时序标签，输出带标签的数据集 JSON。
# 主要输入：-s 样本 JSON、-g 生成根目录、--start-idx/--num 区间、-d 输出 JSON；
#       工程路径约定 gen_path/<key>/hls/<key>_hls/solution1/...。
# 主要输出：写入 -d 的 JSON（UTF-8、indent=4），项含 Type、Config、Syn_Res；
#       不生成 HLS 工程，不修改样本 JSON；标准输出报告缺失目录/非法 II 警告。
# 注意事项：
#   1. -g 被转换为绝对路径；必须从预期 cwd 运行以便相对样本路径/输出路径解析。
#   2. start_idx 必须满足 0<=start_idx<样本总数；num<0 表示取到末尾，否则终点为
#      start_idx+num 且不得超出总数；num==0 合法但输出空字典。
#   3. 缺失样本/hls/proj 目录时打印后 continue；报告目录缺失时 collect_sample
#      返回 None，但该样本仍以 Syn_Res=None 写入数据集，后续使用需过滤。
#   4. XML 结构或 int/float 转换失败会抛异常；无 XML 时 II=0 并告警但继续。
#   5. Find_Num=10 未使用；没有递归处理多层 solution，路径/报告命名固定。
# ============================================================================
# 导入说明：argparse/json/pathlib/subprocess/multiprocessing/time 等大多未被直接使用，
# 但作为原入口脚本环境保留；本文件真正使用 pathlib、argparse、json、os、ET。
import argparse
import time
import json
from string import Template
import pathlib
import subprocess
from multiprocessing import Process
import sys
import os
import math
import time

import os
import xml.etree.ElementTree as ET
# ElementTree 以受限 XML 解析器读取本地报告；若报告来自不可信来源，应额外校验。


# XML 解析口径：一个目录可有多个 .xml 子报告，逐个读取并保留最大的 PipelineII。
def search_II(cur_II, report_xml):
    """
    解析一个 XML 报告文件，并更新当前找到的最大 PipelineII。

    参数：cur_II 为已扫描文件中的最大 II（int）；report_xml 为待解析 XML 路径
          （pathlib.Path 或字符串，传给 ElementTree.parse）。
    返回：max(cur_II, 本文件中所有 <PipelineII> 文本的整数值)；没有该标签时原样返回。
    关键步骤：ET.parse 建立树，tree.iter(tag='PipelineII') 递归枚举所有匹配元素，
              逐个 int(elem.text) 后取最大值。
    注意：假设每个 PipelineII 文本都能 int 转换；格式错误/空文本会抛 ValueError，
          XML 不合法会 ParseError；不修改文件、不保存全局状态。
    """
    tree = ET.parse(report_xml)
    II = cur_II
    for elem in tree.iter(tag='PipelineII'):
        II = max(II, int(elem.text))

    return II

def get_II(xml_path):
    """
    扫描一个综合报告目录下当前层级的 .xml 文件，返回其中最大的 PipelineII。

    参数：xml_path 为 pathlib.Path 目录（只遍历 iterdir 的直接成员，不递归子目录）。
    返回：int，所有后缀为 ".xml" 的文件中 PipelineII 的最大值；无 XML 或无标签时 0。
    关键步骤：II 初值 0；逐项判断 f.suffix == ".xml"（区分大小写），调用 search_II
              累积最大值。目录不存在/无权限时 iterdir/解析会抛异常。
    注意：PipelineII 可能缺失（返回 0 后续仅告警）；重复标签取最大是保守口径。
    """
    II = 0
    # 仅扫描该目录直接包含的 .xml 文件（suffix 精确匹配，大小写敏感），不递归子目录。
    for f in xml_path.iterdir():
        if f.suffix == ".xml":
            II = search_II(II, f)

    return II
    # 返回累计最大 II；未找到 PipelineII 或目录内无 .xml 时保持传入值（初值 0）。


# 工程目录布局固定为 solution1/{impl/report/verilog,syn/report}，缺失报告返回 None。
def collect_sample(opt_name, proj_dir):
    """
    从单个 HLS 工程的综合报告中收集资源、时序和 PipelineII。

    参数：opt_name 为样本键（仅用于提示信息）；proj_dir 为工程目录
          <gen>/<key>/hls/<key>_hls（pathlib.Path）。
    返回：成功时为 dict {'resources': {...}, 'timing': {...}}；report_dir 或 csyn_dir
          任一不存在时打印错误并返回 None（不抛异常）。resources 子节点整数、
          timing 子节点浮点数，另加入 timing['PipelineII']（int，由 get_II 取最大）。
    关键步骤：
        1. 验证 solution1/impl/report/verilog 与 solution1/syn/report 存在；
        2. 用 os.path.normpath 拼出并解析 conv_operator_export.xml；
        3. 遍历 AreaReport/Resources 的每个子项，把其直接子元素 tag→int(text) 写入；
        4. 遍历 TimingReport 子项，把其子元素 tag→float(text) 写入；
        5. 调用 get_II(csyn_dir) 并将结果写入 timing['PipelineII']；II==0 时打印警告。
    注意：报告 XML 缺失/结构变化/数值无法转换时异常会向上传播；缺失两个目录之一
          返回 None，main 仍会把 None 存入 Syn_Res；get_II 仅返回最大值。
    """
    report_dir = proj_dir / 'solution1' / 'impl' / 'report' / 'verilog'
    if not report_dir.is_dir():
        print(f"Error! Case {opt_name} does not have any Vivado Synthesis report!")
        return None
    csyn_dir = proj_dir / 'solution1' / 'syn' / 'report'
    if not csyn_dir.is_dir():
        print(f"Error! Case {opt_name} does not have any HLS C-Synthesis report!")
        return None
    # 将路径规范化为字符串后交给 ElementTree；文件必须存在于 report_dir。
    syn_res_xml = os.path.normpath(str(report_dir / 'conv_operator_export.xml'))    

    # vivado syn res
    # 结果字典：resources 保存 AreaReport/Resources 下的整数资源项，
    # timing 保存 TimingReport 下的浮点时序项，后续再补入 C 综合的最大 PipelineII。
    syn_res = {"resources":{},"timing":{}}
    tree = ET.parse(syn_res_xml)
    # iterfind 只按给定路径查找；外层 child 的每个直接子节点名作为资源名，文本转 int。
    resources = tree.getroot().iterfind("AreaReport/Resources")
    for child in resources:
        for res_node in child:
            syn_res["resources"][res_node.tag] = int(res_node.text)
    # TimingReport 结构与资源类似，但数值按浮点数读取；同名子项后写会覆盖前值。
    timing = tree.getroot().iterfind("TimingReport")
    for child in timing:
        for tim_node in child:
            syn_res["timing"][tim_node.tag] = float(tim_node.text)

    # read II from csyn res
    # C 综合报告中的 PipelineII 为整数；get_II 汇总目录内所有 XML 的最大值。
    II = int(get_II(csyn_dir))
    syn_res["timing"]["PipelineII"] = II
    # II==0 通常意味着未找到合法 PipelineII/报告；仅打印警告，仍返回 syn_res。
    if II == 0:
        print(f"Warning! Case {opt_name} does not have a valid II!")

    return syn_res
    # 返回资源/时序字典；若前面任一关键目录缺失则此处返回 None。


# 顶层主流程：读取样本清单，按区间遍历并检查对应工程目录，最后写带标签数据集。
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # 命令行参数：样本文件、生成工程根目录、起始下标、数量（-1 表示到末尾）、输出路径。
    parser.add_argument('-s', '--sample-file', help='file name of operator samples')
    parser.add_argument('-g', '--gen-path', help='path for generating samples')
    parser.add_argument('--start-idx', help='index for the first sample', default=0, type=int)
    parser.add_argument('--num', help='number of generated samples', default=-1, type=int)
    parser.add_argument('-d', '--dataset', help='save path for the dataset')
    opt = parser.parse_args()
    sample_file = opt.sample_file
    # gen_path 转为绝对路径，消除后续样例路径；请确保该目录与样本 JSON 的生成产物一致。
    gen_path = pathlib.Path(opt.gen_path).absolute()
    save_dataset = opt.dataset

    with open(sample_file, 'r') as fdict:
        opt_dicts = json.load(fdict)
    total_num = len(opt_dicts)
    # 样本总量用于下标边界校验；源 JSON 可为大文件，读取后整体保存在内存。

    # 起始下标必须落在 [0,total_num) 内；空文件/非法起点直接抛 ValueError 终止。
    start_idx = opt.start_idx
    if (start_idx < 0) or (start_idx >= total_num):
        raise ValueError(f"Start idx {start_idx} is illegal or exceeds the maximum length {total_num}.")

    num = opt.num
    # num<0 视为读取 start_idx 之后全部样本；否则终点为 start_idx+num，越界报错。
    end_idx = total_num if (num < 0) else start_idx + num
    if end_idx > total_num:
        raise ValueError(f'End idx {end_idx} exceeds with start idx {start_idx} and sample number {num}')

    # 输出只收集区间内成功找到工程目录的样本；Find_Num=10 是遗留未用变量。
    opt_syn_dicts = {}
    Find_Num = 10
    for idx, (opt_key, sample_dict) in enumerate(opt_dicts.items()):
        # 按 enumerate 的 0-based 位次筛选区间；源字典顺序决定哪些样本被采集。
        if not ((idx >= start_idx) and (idx < end_idx)):
            continue
        # 依次验证 <gen>/<key>、其 hls 子目录、以及 hls/<key>_hls 工程目录；缺少任一
        # 都只打印并 continue（本层并非真正 exit），因此最终数据集可能少于请求区间。
        sample_dir = gen_path / str(opt_key)
        if not sample_dir.is_dir():
            print(f"Cannot find the directory: {sample_dir}. Exit this case!")
            continue

        hls_dir = sample_dir / 'hls'
        if not hls_dir.is_dir():
            print(f"Cannot find the directory: {hls_dir}. Exit this case!")
            continue

        proj_dir = hls_dir / (str(opt_key)+"_hls")
        if not proj_dir.is_dir():
            print(f"Cannot find the directory: {proj_dir}. Exit this case!")
            continue

        # 用原始 Type/Config 加上 collect_sample 的 Syn_Res 组成数据集项；即使报告缺失
        # 使 Syn_Res 为 None 也会写入该键，下游训练前需另行过滤/检查。
        opt_syn_dicts[opt_key] = {'Type': sample_dict['Type'], 'Config': sample_dict['Config'], 'Syn_Res': collect_sample(opt_key, proj_dir)}

    # 以 UTF-8、indent=4 写出目标 JSON；目标父目录不存在或不可写时抛异常。
    with open(save_dataset, 'w', encoding='utf-8') as f:
        json.dump(opt_syn_dicts, f, indent=4)
        # 采集流程结束：未写日志/未做 schema 校验；不存在的工程键只提示不写入。
