# -*- coding: utf-8 -*-
# ============================================================================
# 文件：Sampling/Run_samples.py
# 作用：批量调度 Vivado HLS 综合：把样本 JSON 的键映射到 HLS 工程目录，按批次
#       创建多进程，在每个工程目录内执行 `vivado_hls -f ./hls_proj.tcl`。
# 流程位置：Sampling 中位于 Gen_Opt_Samples.py 生成工程文件之后、Collect_samples.py
#       收集报告之前；本脚本只启动工具并等待，不解析资源报告。
# 主要输入：-s 样本 JSON、-g 工程根目录、--start-idx/--num 区间、-b 批大小；
#       隐式依赖 PATH 中 vivado_hls、各 <gen>/<key>/hls/hls_proj.tcl 与 HLS 环境。
# 主要输出：不写结果 JSON，仅生成 HLS 工具自身产物，并在标准输出打印每批时序；
#       child 的 stdout 被 PIPE 捕获后丢弃，stderr 非空时才解码打印。
# 主要依赖：argparse、json、pathlib、subprocess、multiprocessing.Process 等。
# 注意事项：
#   1. run_hls_batch 未把 processes 作为参数或局部变量，而是读取调用方脚本在
#      模块全局创建的 processes=[]；从本文件直接运行可工作，若被其它模块导入后
#      单独调用且尚未定义全局 processes，会触发 NameError（原实现缺陷）。
#   2. main 的 Batch_Num=ceil(Sample_Num/Batch_Size) 直接使用原始 num；num 为 -1
#      （默认“到末尾”）时 ceil(-1/Batch_Size)=0，循环一次也不执行，日志虽称
#      全部完成却不运行任务；只有显式传入非负数量才正确。原式不修改。
#   3. 不校验 start_idx 范围或 num 是否使终点超出样本总数；越界时索引会抛异常。
#   4. shell=True 拼 command 字符串，路径中的 shell 元字符会被解释，应仅用于
#      可信的本地路径；不检查子进程 returncode，stderr 为空不代表综合成功。
#   5. join 无超时，长时间运行需要外部管理；脚本没有生成工程/恢复中断逻辑。
# ============================================================================
# 顶层依赖；其中 Template、time 的重复导入等为原脚本保留，不改变导入顺序。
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
# 重复的 time 导入不影响功能；脚本使用 subprocess.Popen 与 multiprocessing.Process。

# run_hls 在每个子进程内运行一次 HLS：cd 到工程目录并调用 vivado_hls 的 tcl 脚本。
def run_hls(opt_name, hls_path):
    """
    在指定 HLS 工程目录内同步运行 Vivado HLS 脚本，并报告 stderr。

    参数：opt_name 为样本键（仅用于日志）；hls_path 为工程目录（str 或 Path），
          预期其中存在 hls_proj.tcl。
    返回：None；不主动检查子进程退出码/返回值，也不返回stdout内容。
    关键步骤：打印已提交；用 subprocess.Popen 执行 shell 命令
              "cd <路径反斜杠转斜杠> && vivado_hls -f ./hls_proj.tcl"，
              stdout/stderr 都设为 PIPE；process.communicate() 等待结束并取回输出；
              若 stderr 非空则 decode 后打印带样本键的错误行。
    注意：路径由字符串拼接且 shell=True，包含 shell 元字符时会被解释；依赖
          vivado_hls 在 PATH 中；stdout 被读取后丢弃，stderr 非空不等于返回码非零；
          error.decode() 默认 UTF-8，非 UTF-8 诊断可能抛 UnicodeDecodeError。
    """
    print("Job Case "+ str(opt_name)+" submitted.")
    # Windows 路径反斜杠先转成斜杠以适配 shell；stdout/stderr 均重定向到管道，
    # communicate 读取可避免大量输出填满管道阻塞。shell=True 的安全边界见文件头。
    process = subprocess.Popen("cd "+str(hls_path).replace('\\', '/')+" && vivado_hls -f "+"./hls_proj.tcl", stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
    output, error = process.communicate()
    # 仅 stderr 非空时打印错误；未检查 process.returncode，因此非零退出但无 stderr
    # 也会静默，且 stdout 诊断被丢弃（原实现行为）。
    if error:
        print("[ERROR Case "+str(opt_name)+"]: "+error.decode())
        # run_hls 此处隐式返回 None；父进程无法从此处获得 HLS 成功/失败状态。

# 批处理：每个合格工程创建一个 Process（并发度等于批大小），最后统一 join 等待。
def run_hls_batch(opt_list, gen_path, batch_begin_idx, batch_end_idx):
    """
    在给定样本切片上启动一批 HLS 子进程，并等待本批全部结束。

    参数：opt_list 为样本字典的 items() 列表 [(key, sample_dict), ...]；
          gen_path 为工程根路径（pathlib.Path）；batch_begin_idx 为起始下标（含）；
          batch_end_idx 为结束下标（不含），范围需在 opt_list 长度内。
    返回：None；依赖调用方随后读取模块全局列表 processes 的长度/内容。
    关键步骤：
        1. 对 range(batch_begin_idx,batch_end_idx) 取 opt_key，依次检查
           gen_path/opt_key 与 gen_path/opt_key/hls 是否存在，缺失打印并 continue；
        2. 以 Process(target=run_hls,args=(opt_key,hls_dir)) 创建独立子进程并 start；
           将对象 append 到 free variable `processes`（不是形参、也不是局部赋值）；
        3. 循环 processes 逐个 join()，无超时地等待所有已启动子进程结束。
    重要风险：`processes` 在本函数内未定义/未形参化，直接运行本文件时它是 __main__
          模块中循环前创建的全局变量，故可工作；若本模块被导入后从其它模块调用，
          或直接调用本函数而没有先把名称放入本模块全局字典，会抛 NameError。
          此外：本批启动前不自动清空 processes；重复调用会把旧进程再次 join；
          子进程内异常不会抛到父进程；无 returncode 检查；缺少目录时仅 continue。
    """
    for idx in range(batch_begin_idx, batch_end_idx):
        opt_key, _ = opt_list[idx]
        sample_dir = gen_path / str(opt_key)
        # 目录验证：样本根目录/hls 工程子目录必须都存在；否则打印并跳过该项。
        if not sample_dir.is_dir():
            print(f"Cannot find the directory: {sample_dir}. Exit this case!")
            continue
        hls_dir = sample_dir / 'hls'
        if not hls_dir.is_dir():
            print(f"Cannot find the directory: {hls_dir}. Exit this case!")
            continue
       
        # 子进程 target=run_hls，仅传样本键与 hls 目录；子进程会再次做 cd/运行 HLS。
        process = Process(target=run_hls, args=(opt_key, hls_dir))
        # 关键：processes 依赖模块全局列表（由 __main__ 中每批赋值为 []），并非本函数参数；
        # 这就是导入后单独调用可能 NameError 的原因，注释说明而不修改代码。
        processes.append(process)
        process.start()

    # 等待已启动的进程；若列表未被清理，重复调用还可能 join 到上一批已经结束的对象。
    for process in processes:
        process.join()
        # 本批所有已启动子进程已 join；没有返回进程列表，调用方读取全局 processes。

# 顶层命令行入口：解析区间/批大小，按批调用 run_hls_batch 并统计总耗时。
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-s', '--sample-file', help='file name of operator samples')
    parser.add_argument('-g', '--gen-path', help='path for generating samples')
    parser.add_argument('--start-idx', help='index for the first sample', default=0, type=int)
    parser.add_argument('--num', help='number of generated samples', default=-1, type=int)
    parser.add_argument('-b', '--batch-size', help='batch size for generation', default=8, type=int)
    opt = parser.parse_args()
    sample_file = opt.sample_file
    gen_path = pathlib.Path(opt.gen_path).absolute()

    with open(sample_file, 'r') as fdict:
        opt_dicts = json.load(fdict)
    total_num = len(opt_dicts)

    Batch_Size = opt.batch_size
    Begin_Idx = opt.start_idx
    Sample_Num = opt.num
    # End_Idx 仅供后面的 min 截断：num<0 取全部剩余；num>=0 则起点+数量（此处未校验
    # End_Idx 是否超过 total_num，超出会导致 run_hls_batch 索引 opt_list 时报错）。
    End_Idx = total_num if (Sample_Num < 0) else Begin_Idx + Sample_Num

    opt_list = list(opt_dicts.items())
    # 转成 items 列表后可通过位置下标访问；样本字典值只作占位，不参与运行命令。
    # 注意原式直接用 Sample_Num（默认 -1）：ceil(-1/Batch_Size)=0，所以默认不启动任何批；
    # 只有显式 num>=0 时批数才能正确覆盖任务。此历史行为保持原样，不应误以为 -1 会全跑。
    Batch_Num = math.ceil(Sample_Num / Batch_Size)
    period = 0
    for batch in range(0,Batch_Num):
        # 每批新建模块级 processes=[]；run_hls_batch 会向这个全局列表 append，日志再取 len。
        processes = []
        print(f"Batch {batch} begins. Current time: {str(time.ctime())}")
        # 当前批的 0-based 样本下标区间 [batch_begin_idx,batch_end_idx)，末批由 End_Idx 截断。
        batch_begin_idx = Begin_Idx + batch*Batch_Size
        batch_end_idx = min(batch_begin_idx + Batch_Size, End_Idx)

        t1 = time.time()  
        # 同步等待本批全部子进程；耗时包含进程启动、所有 HLS 运行以及 join。
        run_hls_batch(opt_list, gen_path, batch_begin_idx, batch_end_idx)
        t2 = time.time()
        # 日志中的任务数为全局 processes 列表长度（只统计实际启动的进程，跳过的目录不计）。
        print(f"Batch {batch} consisting of {len(processes)} tasks was completed within {(t2 - t1) / 60} minutes. Current time: {str(time.ctime())}")
        period += (t2 - t1)

    print(f"All {Sample_Num} tasks were completed within {period / 60} minutes")
    # 汇总打印用累计 period/60（分钟）；即使零批也会打印 All -1 tasks（见 Batch_Num 说明）。
    
