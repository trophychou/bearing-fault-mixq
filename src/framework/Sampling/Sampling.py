# -*- coding: utf-8 -*-
# ============================================================================
# 文件：Sampling/Sampling.py
# 作用：MixQ_Gen_Accel 的优化算子随机样本生成器。随机组合 Packing（FP/KP）、
#       DW/LUT、卷积尺寸/通道、量化位宽、DSP 查找表配置和并行因子，构造候选；
#       再检查并行度、片上存储近似占用、维度上界及模板自身约束，把合格且属性
#       向量不重复的候选去重收集，成功后保存为 JSON 样本集。
# 流程位置：位于 Sampling 数据生成的起点。Gen_Opt_Samples.py 读取本文件输出的
#       Type/Config 并还原为具体 Opt 模板；Check_Opt_Samples.py 也复用本文件的
#       attr_names、attr_to_tuple、Random_Opt。生成后可接 Run_samples.py 做 HLS。
# 主要输入：仅命令行参数（无外部输入文件）：-rn 目标成功样本数、-an 最大尝试次数、
#       -f 输出文件名（写到 ./Samples/<file-name>）。另隐式依赖当前工作目录下的
#       ../DSP_Explorer、../Opt_Definition（通过相对 sys.path 导入）及随机种子。
# 主要输出：成功时写 ./Samples/<file-name> 的 UTF-8 JSON，indent=4：顶层为
#       Sample_0、Sample_1、... 的字典；每项 {'Type': {'Packing','LUT','DW',
#       'Latency'}, 'Config': {参数字段...}}。Config 只保存对象实际具有的属性。
# 主要依赖：标准库 argparse/json/pathlib/random/time/numpy；DSP_Config_Search
#       (27,18) 的 Packing_Exploration 查找表；六个 ConvOpt_*_Opt_Templates 类。
# 注意事项（原代码行为，全部保持原样）：
#   1. 必须在含 ../DSP_Explorer 与 ../Opt_Definition 的目录（通常 Sampling/）运行，
#      相对路径不相对本文件解析；导入失败/缺类名会在启动时立即报错。
#   2. 未固定随机种子；sample_from_list 使用模块 random.choice 全局状态，结果随
#      运行环境/调用顺序变化；candidate_CH 等形式上的重复列表项代表加权概率。
#   3. Random_Opt 的约束只是采样筛选；DSP_Config_Lookup 缺少 f'w{wbit}a{abit}'
#      键、划分不整除/为负、模板 shape 为空等都可能抛异常，没有显式校验。
#   4. Opt_Sampling.Sampling 的循环使用模块全局 attempt_num 而非 self.attempt_num；
#      由本文件 __main__ 直接运行时全局变量已赋值所以可工作，外部导入且未定义该
#      全局名时调用会 NameError。重复调用不重置 sample_tuple/sample_dict/find_num。
#   5. 约束内存储单位为按位折算的近似 KiB（公式见下），非精确 BRAM/DSP 综合结果；
#      去重向量只取 attr_names 前 19 项加 latency，不代表完整 Type/Config 唯一性。
#   6. 只有恰好达到要求数量才写文件；失败只打印而不保存部分结果，也不删除旧文件。
#      输出目录 ./Samples 仅在不存在时 mkdir（不递归，不处理同名文件），父目录不可写
#      等会抛异常。文件为 JSON 而非 pickle，不保存模板对象本身。
# ============================================================================
# 顶层模块说明：以下每个导入都服务采样器的随机选择、JSON/路径处理或模板查询。
import argparse
from random import choice, sample
import json
import pathlib
import math
import numpy as np
import sys
# 用相对当前工作目录的路径加入模块搜索路径，以便导入 DSP 搜索器与模板；
# 不是相对本文件定位，因此运行前必须处于含这些兄弟目录的 Sampling/ 目录。
sys.path.append('../DSP_Explorer/')
sys.path.append('../Opt_Definition/')
# DSP 查找模块：给出不同位宽组合下 FPGA DSP 打包映射（kp/np/gb 等参数）。
from dsp_eff_search import DSP_Config_Search
import time

# 六类参数模板分别对应 FP/KP × 普通/DW × 是否 LUT；下方 Random_Opt 按分支选用。
from ConvOpt_FP import FP_Opt_Templates
from ConvOpt_FP_LUT import FP_LUT_Opt_Templates
from ConvOpt_FP_DW import FP_DW_Opt_Templates
from ConvOpt_FP_DW_LUT import FP_DW_LUT_Opt_Templates
from ConvOpt_KP import KP_Opt_Templates
from ConvOpt_KP_LUT import KP_LUT_Opt_Templates

# 延迟候选（代码注释写明单位 ns）：六个取值等概率抽取，后续作为 Type.Latency
# 并进入去重向量；不参与时间预算计算，也没有实测测量。
candidate_latency = [10.0, 6.667, 4.667, 4.0, 3.333, 2.667]     # lacency (ns)

# 卷积核尺寸候选：只列奇数 1/3/5/7（按列表等概率抽取，非按权重连续整数）。
candidate_K = [1, 3, 5, 7]
# candidate_W = list(np.arange(8, 640 + 1, 2))
# 输入宽/高、通道等候选：candidate_W 混合 2 的幂(8..512)、10 的倍数(10..640)、
# 14 的倍数(14..448)，每个列表项等概率被 choice 选中，因此每个具体值的权重相同但
# 覆盖的尺度不同；下方 irow 还会追加几何比例筛选，改掉此列表会改变架构空间。
candidate_W = [8, 16, 32, 64, 128, 256, 512, 10, 20, 40, 80, 160, 320, 640, 14, 28, 56, 112, 224, 448]
# candidate_CH = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 384, 512]   # 768 and 1024 seem too large
# candidate_CH 的重复拼接是有意/历史形成的加权：1,2,4,6,8,12 各出现 1 次；
# 3,16,24,36,384,512 各 16 次；32,48,64,96,128,192,256 各 32 次。choice 会把
# 32/48/... 及 3/16/... 抽得更频繁，保留原样避免改变样本分布。
candidate_CH = [1, 2, 4, 6, 8, 12] + [3, 16, 24, 36, 384, 512] * 16 + [32, 48, 64, 96, 128, 192, 256] * 32
# 量化位宽 atit/wbit/obit 共用候选：2..8 共 7 个整数值（np.arange 生成 numpy 标量）。
candidate_BIT = list(np.arange(2, 8 + 1, 1))
candidate_POOL = [True, False]
# 左移位数候选：4..16 共 13 个整数；与量化位宽共同决定定点扩张 T 和偏置位宽。
candidate_lshift = list(np.arange(4, 16 + 1, 1))
# 两种打包方案：浮点打包 FP（可进一步 DW）与核打包 KP（可进一步按核内并行）。
candidate_Packing = ['FP', 'KP']
# overlap 候选 [0,1] 虽在此抽取，但下方 Packing_Exploration 两次都固定传 overlap=1，
# 所以该随机值实际不进入 DSP 查询；保留声明/抽取不改变原设计。
candidate_overlap = [0, 1]
# LUT/DW 用重复项实现加权（各 8 个 False + 2 个 True）：False 约 80%、True 约 20%，
# DW 只有在 Packing=='FP' 时才会采用此抽样，KP 分支强制 DW=False。
candidate_LUT = [False] * 8 + [True] * 2
candidate_DW = [False] * 8 + [True] * 2
# 全局 DSP 搜索器预构造：数字 27 与 18 是原代码传给 DSP_Config_Search 的构造参数，
# 后续随机查询都复用它（可能含内部缓存）；无随机种子设置，不改其返回结构。
DSP_Explorer = DSP_Config_Search(27, 18)

attr_names = ['k', 'icol', 'irow', 'ich', 'och', 'max_pool', 'abit', 'wbit', 'obit', 'kp',
			 'np', 'gb', 'w_sep', 'a_sep', 'simd', 'pe', 'actp', 'kpf', 'in_pe', 'lshift',
			 'incbit', 'biasbit', 'pack_flag']

def attr_to_tuple(conv, latency):
	"""
	把采样参数对象的关键属性与延迟拼成用于去重的固定长度元组。

	参数：
	    conv：随机采样得到的 ConvParam 对象，需拥有 attr_names 前 19 项属性
	          （从 k 到 in_pe，含量化位宽、DSP 映射参数和并行因子等）。
	    latency：float，来自 candidate_latency 的延迟（单位 ns）。
	返回：
	    tuple，长度 20：按 attr_names[:19] 顺序取 getattr(conv, elem) 的值，最后附加
	    latency。可用于 tuple 的成员判断（Opt_Sampling.C2）或列表/JSON 前处理。
	关键步骤：遍历 attr_names 前 19 项追加属性值，再追加 latency，返回 tuple。
	注意：有意不含 lshift、incbit、biasbit、pack_flag，也不含 Packing、DW、LUT；
	      因此两个这些字段不同但其余关键特征相同的候选会被视为重复，去重并非整个
	      Type/Config 的唯一标识。缺任一属性会抛 AttributeError，不做类型检查。
	"""
	attr_list = []
	# 仅取前 19 项（k..in_pe，含 DSP 映射与所有并行因子），故意跳过 lshift/incbit/
	# biasbit/pack_flag；第 45 行再附加 latency 成为 20 维去重键。改变切片会改变去重
	# 语义与后续 Check_Opt_Samples 的 attr_vec 顺序，不能随意修改。
	for elem in attr_names[:19]:                     # lshift, incbit, biasbit are not important
		attr_list.append(getattr(conv, elem))

	attr_list.append(latency)

	return tuple(attr_list)
	# 返回 20 维元组；前面循环仅在函数内部构造 list，不缓存到 conv。

class ConvParam:
    """
    随机采样参数的轻量动态容器类。

    它没有字段声明/方法/校验，类体仅 Ellipsis `...`；Random_Opt 创建实例后通过
    属性赋值为它补充架构/位宽/DSP/并行字段，再传给 Opt 模板。主要动态属性包括：
    k, icol, irow, ich, och, max_pool, abit, wbit, obit, lshift, incbit, biasbit,
    kp, np, gb, w_sep, a_sep, simd, pe, actp, kpf, in_pe；KP 分支还会设 pack_flag。
    读取不存在的属性（例如 FP 的 pack_flag）会抛 AttributeError，因此 Config 收集
    和 attr_to_tuple 分别用 hasattr/固定列表假定这些字段。此占位类不改变原有动态
    属性语义；增加的仅是文档字符串。
    """
    ...

def sample_from_list(candidate_list):
    """
    从候选序列中等概率随机取一个值。

    参数：
        candidate_list：非空序列/列表（本文件传入模块级 candidate_* 或因子列表）。
    返回：
        random.choice(candidate_list) 选中的单个元素；可能为 numpy 标量。
    关键步骤：直接委托给模块 random 的全局伪随机数生成器（该模块从 random 导入
              choice），未接收 rng/seed，也未加权。
    注意：空列表时 choice 抛 IndexError；列表中的重复项尤其 candidate_CH 的拼接
          表示按重复次数加权；该函数不修改输入。
    """
    return choice(candidate_list)
    # choice 的返回值可为 numpy 标量；调用方按数值参与运算/最终转 JSON 时再处理。

def get_factors(m):
    """
    计算正整数 m 的全部正因子（包括 1 与 m）。

    参数：
        m：待分解的正整数（一般为并行度基数，如 pe/k 等）。
    返回：
        list[int]，从 1 到 m 依次扫描，凡 m % i == 0 的 i 按升序追加。
    关键步骤：枚举 i∈[1,m]，整除则加入 factors；无提前终止或 sqrt(m) 优化。
    注意：O(m) 逐个取模，m 很大时较慢；m<=0 时 range 产生空列表，m=1 返回 [1]；
          本函数不校验输入类型，m 非 int 时会在 range 或取模处抛 TypeError。
    """
    factors = []
    # 朴素逐个枚举；下面用取模判断整除，保持升序返回以便调用方选择。
    for i in range(1, m + 1):
        if m % i == 0:
            factors.append(i)

    return factors
    # 返回升序全部正因子（列表长度等于约数个数）；调用方不排序则直接 choice。

def get_pf(m):
    """
    按“中间因子加权”策略构造 m 的因子候选列表，供随机并行度采样使用。

    参数：
        m：正整数基数（如 ich、och、och//kp 等，要求能取得至少一个因子）。
    返回：
        list[int]：low_freq + high_freq * 8。遍历 i∈[1,m]，仅保留 m%i==0 的因子：
          - i < 4 或 i >= 64：放入 low_freq，在返回列表中出现 1 次（小/大边界因子）；
          - 4 <= i < 64：放入 high_freq，并重复连接 8 次（中间区间因子权重 ×8）。
        因而 sample_from_list(get_pf(m)) 是带权采样，中间因子被抽中的概率约 8 倍。
    关键步骤：扫描并分类因子→合并重复列表→返回给 choice 采样（本函数不直接随机）。
    注意：m<=0 时返回空列表，调用 choice 会 IndexError；若 m=2/3 仅边界因子；
          m=1 返回 [1]。重复项用于权重，调用方不应误当作去重后的因子集合。
    """
    low_freq = []
    high_freq = []
    # 把因子按区间分两组：i<4 或 i>=64 为边界因子（出现 1 次），4<=i<64 为中间因子
    # 并重复 8 次，从而在随机 choice 时提高中间并行因子的权重。
    for i in range(1, m + 1):
        if m % i == 0:
            if(i < 4) or (i >= 64):
                low_freq.append(i)
            else:
                high_freq.append(i)

    factors = low_freq + high_freq * 8
    return factors
    # 返回的是带重复的加权候选列表，不是数学意义上的因子集合；m=0/负数返回空列表。

# 候选生成第一步之外的整个过程都封装在此函数：每一步的局部变量生成后写入 conv，
# 最后只返回七元组；函数不写文件、不登记去重集合，也不固定随机种子。
def Random_Opt():
    """
    随机构造一个卷积算子候选，汇总模板与近似约束并返回其参数。

    参数：无。完全使用模块级候选集 candidate_*、全局 DSP_Explorer 和六个 Opt 模板；
          随机性来自 sample_from_list/random.choice 的全局状态，没有独立参数/种子。
    返回：七元组 (constraint_flag, conv, Packing, DW, LUT, attr_vec, latency)：
          - constraint_flag：bool，五项条件 [...] 的逻辑与（并行/存储/模板/维度）；
          - conv：ConvParam，保存尺寸、通道、量化、查找表映射、并行因子等属性；
          - Packing：'FP' 或 'KP'；DW、LUT：bool；latency：float（ns）；
          - attr_vec：attr_to_tuple(conv, latency) 生成的 20 维去重向量。
    关键步骤：
        1. 选 Packing；仅 FP 时从 candidate_DW 抽 DW，KP 强制 DW=False；LUT 独立抽样；
        2. 选 k、icol；irow 仅在候选 W 中与 icol 之比落在 [1/2.5, 2.5] 的集合里抽；
           och 从加权 candidate_CH 抽；ich 候选需满足 och/ich∈[1/8,8]，DW 时强制 1；
        3. 量化位宽 abit/wbit/obit∈{2..8}；lshift∈{4..16}；T=abit+wbit+lshift-1；
           skew=min(8,T-2)；incbit/biasbit 从 [T-skew,T+skew] 与 T 的整数范围抽，
           incbit 再 min(...,27)、biasbit min(...,40)；两者不在去重 attr_vec 内；
        4. 调用 DSP_Explorer.Packing_Exploration 查映射；FP 用 Filter_Packing_EN=True、
           Kernel_Packing_EN=False，KP 相反；overlap=1 固定（抽到的 overlap 未使用）。
           以 f'w{wbit}a{abit}' 取 kp、np、gb、w_sep、a_sep；KP 另存 pack_flag；
        5. 抽并行因子并检验约束：
           pf_constraints = (w_sep*a_sep)*simd*kpf*pe <= 150；
           存储近似（单位约为 KiB，按 bit/(8*1024)）：
             s2p_buffer = (k+1)*icol*ich_or_och*abit/(8*1024)（DW 用 och，否则 ich）；
             weight_rom = k*k*ich*och*wbit/(8*1024)；
             para_rom = (biasbit+incbit)*och/(8*1024)；
             storage_constraints = (s2p_buffer+weight_rom+para_rom) < 600；
        6. 依据 Packing/DW/LUT 实例化 FP_* / KP_*_Opt_Templates 模板对象 opt；
           dim_constraints = max(max(opt.weight_shape()), max(opt.S2P_buffer_shape()),
                                conv.och // conv.actp) <= 4096（原注释阈值曾为 8192）；
        7. constraint_flag = pf_constraints and storage_constraints and
                             opt.opt_constraints_() and dim_constraints；
           attr_vec = attr_to_tuple(conv, latency)，最后返回七元组。
    注意事项：
        - DSP_Config_Lookup 的键依赖 wbit/abit，若查找表缺少该组合会 KeyError；
        - KP 下 och//kp 为整数除法，隐含 kp 正当且整除假设；候选因子为空时 choice
          会 IndexError，模板构造/约束方法/形状方法也可能因实现而抛错；
        - 抽到 overlap 但两次查询固定传 overlap=1；LUT 不参与 DSP 查找分支；
        - DW=True 时 ich=1、acc_num=k；否则 acc_num=k*ich，传入 DSP 搜索；
        - 约束通过只代表被本采样器接受，并非器件资源/时序的最终保证。
    """
    conv = ConvParam()
    # packing
    Packing = sample_from_list(candidate_Packing)
    # 注释原代码中 DW 可独立抽取的写法被注释掉，实际按 Packing 分支：FP 才采样候选 DW，
    # KP 强制 False；LUT 与 Packing/DW 独立抽样，随后用于选模板和约束。
    if Packing == 'FP':
        # DW = sample_from_list([True, False])
        DW = sample_from_list(candidate_DW)
    else:
        DW = False
    LUT = sample_from_list(candidate_LUT)

    # sample architecture
    # 架构采样：k、icol 直接 choice；irow 不是任意候选，而是按长宽比例筛选的列表。
    conv.k = sample_from_list(candidate_K)
    conv.icol = sample_from_list(candidate_W)
    # conv.irow = sample_from_list(candidate_W)
    # 用列表推导筛选 irow：要求 0.4 <= icol/irow <= 2.5（即 1/2.5 与 2.5），避免
    # 极端长宽比；irow=icol 总满足，正常候选集内集合不应为空（空则 choice 抛错）。
    irow_list = []
    for irow in candidate_W:
        if ((conv.icol / irow) >= (1.0 / 2.5) and ((conv.icol / irow) <= 2.5)):
            irow_list.append(irow)
    conv.irow = sample_from_list(irow_list)
    # conv.ich = 1 if DW else sample_from_list(candidate_CH)
    # 输出通道 och 从加权 candidate_CH 抽；输入通道 ich 也须与 och 保持比例约束。
    conv.och = sample_from_list(candidate_CH)
    ich_list = []
    # 筛选 ich 候选：要求 0.125 <= och/ich <= 8（1/8 与 8），保证通道尺度不过分失衡；
    # 对普通卷积在合法列表中随机抽，对 DW（Depthwise）强制 ich=1（每通道独立卷积核）。
    for ich in candidate_CH:
        if ((conv.och / ich) >= (1.0 / 8.0) and ((conv.och / ich) <= 8.0)):
            ich_list.append(ich)
    conv.ich = 1 if DW else sample_from_list(ich_list)
    # DW 强制 ich=1，普通卷积从合法 ich 列表抽样；下方 acc_num 因此分两种累积口径。
    conv.max_pool = sample_from_list(candidate_POOL)
    # DSP 累加器数量估计：普通卷积每个输出通道累加 k*k*ich 个乘加？此处 acc_num
    # 取 k*ich（传给 DSP_Explorer 的近似口径）；DW 每个输出通道只累加 k 个位置，故为 k。
    acc_num = conv.k if DW else conv.k * conv.ich

    # sample bit-width
    # 量化位宽独立均匀抽取 abit/wbit/obit ∈ 2..8；值来自 numpy 的 candidate_BIT，
    # 后续 JSON 序列化 Config 时通过 np.integer→int 转换。
    conv.abit = sample_from_list(candidate_BIT)
    conv.wbit = sample_from_list(candidate_BIT)
    conv.obit = sample_from_list(candidate_BIT)

    # lshift 控制定点小数对齐/扩张的移位；T 为乘法累加所需的临时定点总位宽估计，
    # skew 允许偏置/增量位宽在 T 周围波动，但限制范围 [-8,8] 且不超过 T-2 以保正界。
    conv.lshift = sample_from_list(candidate_lshift)
    T = conv.abit + conv.wbit + conv.lshift - 1
    skew = min(8, T - 2)
    # 生成以 T 为中心、步长 1 的 2*skew+1 个整数候选（numpy 数组）；incbit、biasbit
    # 从中分别抽一个，再各自受 27/40 的上限裁剪。两者进入存储公式并写入 Config，
    # 但它们不在 attr_to_tuple 去重向量内。
    inc_bias_skew = list(np.arange(-skew, skew + 1) + T)
    conv.incbit = min(sample_from_list(inc_bias_skew), 27)
    # incbit 上限 27、biasbit 上限 40：即使 numpy 产生更大值也分别截断；两者仍是
    # numpy 标量，存进 conv 后在 Config 收集时转 int。随机构造中没有对 bit 排序约束。
    conv.biasbit = min(sample_from_list(inc_bias_skew), 40)

    # dsp search
    # overlap 在这里抽到后没有参与下面实际查询（两分支都固定 overlap=1）；保留说明
    # 以免误以为此随机值会影响 DSP 映射结果。
    overlap = sample_from_list(candidate_overlap)
    if Packing == 'FP':
        # FP 分支：Filter_Packing_EN=True、Kernel_Packing_EN=False，允许过滤器打包但不允许
        # 核打包；传入 k、累加器数、输出通道及位宽范围 2..8，返回按位宽组合索引的查找表。
        DSP_Config_Lookup = DSP_Explorer.Packing_Exploration(K=conv.k, overlap=1, wbmin=2, wbmax=8, abmin=2, abmax=8,
                                                             Filter_Packing_EN=True, Kernel_Packing_EN=False, acc_num=acc_num,
                                                             och=conv.och)
    else:
        # KP 分支：与 FP 相反，允许 Kernel_Packing、不允许 Filter_Packing；仍然 overlap=1；
        # 因此两种分支得到的 kp/np/gb/w_sep/a_sep 含义依赖 DSP_Explorer 的内部约定。
        DSP_Config_Lookup = DSP_Explorer.Packing_Exploration(K=conv.k, overlap=1, wbmin=2, wbmax=8, abmin=2, abmax=8,
                                                             Filter_Packing_EN=False, Kernel_Packing_EN=True, acc_num=acc_num,
                                                             och=conv.och)
    # 查找键 f'w{wbit}a{abit}' 必须存在于返回字典；下面重复五次索引同一行数据。
    # 查询值包括打包相关 kp/np/gb 与分离因子 w_sep/a_sep，随后进入约束/Config。
    conv.kp = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['kp']
    conv.np = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['np']
    conv.gb = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['gb']
    # if not LUT:
    conv.w_sep = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['w_sep']
    conv.a_sep = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['a_sep']
    # 将 DSP 查找表中的 w_sep/a_sep 也存入 conv；注意这两项与并行度约束直接相关，
    # 而 Packing 本身不在这里保存，由返回值和下方实例化分支使用。

    # 并行因子抽样：get_pf 返回带权因子列表，choice 按权重抽取；get_factors 返回
    # 升序全部因子，等概率抽取。KP/DW 分支使用不同的基数，下面逐项注释。
    # sample parallelism factors
    # simd：从输入通道 ich 的带权因子中抽，表示输入通道方向并行规模候选。
    candidate_ICH_PF = get_pf(conv.ich)
    conv.simd = sample_from_list(candidate_ICH_PF)
    # pe：普通打包在 och 的因子中抽；KP 先把 och 除以核打包因子 kp 后再求因子；
    # 整数除法隐含 kp 能整除 och 且结果为正的前置假设（由 DSP 查找/候选设计保证）。
    candidate_OCH_PF = get_pf(conv.och // conv.kp) if Packing == 'KP' else get_pf(conv.och)
    conv.pe = sample_from_list(candidate_OCH_PF)
    # actp：KP 时从 pe*kp 的全部因子中抽，其它从 pe 的因子中抽；后续维度约束用
    # och // actp 限制，因 actp 为整除因子，理论上能覆盖通道分组（模板也会再校验）。
    candidate_ACTP = get_factors(conv.pe * conv.kp) if Packing == 'KP' else get_factors(conv.pe)
    conv.actp = sample_from_list(candidate_ACTP)
    # kpf：每次只在卷积核尺寸 k 与 1 之间二选一，用于乘入并行因子总乘积约束。
    conv.kpf = sample_from_list([conv.k, 1])
    # kpf 可能取 k，也可能取 1；它乘入 pf_constraints 并被存入 Config，但
    # 不在 attr_names[:19] 中（因此不参与去重向量），尽管仍影响模板行为/约束。
    # in_pe：深度可分离卷积时用输出通道 och 的加权因子，否则用输入通道 ich 的；
    # 注意与 get_pf(ich) 的 simd 相互独立抽取；最终存 conv.in_pe 并进入 attr_vec。
    candidate_INPE = get_pf(conv.och) if DW else get_pf(conv.ich)
    conv.in_pe = sample_from_list(candidate_INPE)

    # latency (or frequency)
    # 延迟从六个固定候选等概率抽样（见 candidate_latency），只在返回/Type/去重向量中
    # 使用，不参与 constraint_flag 的任何不等式。
    latency = sample_from_list(candidate_latency)

    # constraints for parallelism factor
    # 并行度近似上界：把 DSP 写/读分离因子 w_sep、a_sep 与 simd、kpf、pe 连乘，必须
    # <=150（包含等号）；该式乘数较多且 kpf 可能为 k，实际会明显收紧多数大核组合。
    pf_constraints = (conv.w_sep * conv.a_sep) * conv.simd * conv.kpf * conv.pe <= 150

    # constraints for on-chip buffer storage
    # 片上缓存近似（所有量先按位计算，再除 8*1024 折为约 KiB）：
    # s2p_buffer 按 (k+1)*icol*通道数*abit 估计输入/行缓存；DW 用 och，普通用 ich。
    # 注意不计算 k*k 因为缓冲为单核行缓冲模型；此处仅作采样筛选而非精确 BRAM 公式。
    s2p_buffer = ((conv.k + 1) * conv.icol * conv.och * conv.abit / (8 * 1024)) if DW else ((conv.k + 1) * conv.icol * conv.ich * conv.abit / (8 * 1024))
    # weight_rom：全部卷积核权重 k*k*ich*och 个，每个 wbit 位的位总量折 KiB；
    # para_rom：每输出通道的 bias+增量位宽 (biasbit+incbit)*och 位折 KiB。
    weight_rom = conv.k * conv.k * conv.ich * conv.och * conv.wbit / (8 * 1024)
    para_rom = (conv.biasbit + conv.incbit) * conv.och / (8 * 1024)
    # 三者之和须严格小于 600（约 600 KiB 口径）；不包含输出缓存、对齐等开销，且
    # 该条件为布尔表达式而非硬性综合报告；与并行条件、模板约束、维度条件取逻辑与。
    storage_constraints = (s2p_buffer + weight_rom + para_rom) < 600

    # 按 Packing/DW/LUT 选择具体 Opt 模板类：FP 分 DW 与非 DW、LUT 与非 LUT 四种；
    # KP 分 LUT 与非 LUT 两种，且在构造前把 DSP 查找的 Pack_Flag 写入 conv.pack_flag
    #（FP 分支不写 pack_flag，故其 Config 通常不含该键，attr_to_tuple 也不含）。
    if Packing == 'FP':
    	if DW:
    		opt = FP_DW_LUT_Opt_Templates(conv) if LUT else FP_DW_Opt_Templates(conv)
    	else:
    		opt = FP_LUT_Opt_Templates(conv) if LUT else FP_Opt_Templates(conv)
    else:
    	conv.pack_flag = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['Pack_Flag']
    	opt = KP_LUT_Opt_Templates(conv) if LUT else KP_Opt_Templates(conv)

    # 维度约束：模板的权重形状集合、S2P 缓存形状集合各自取最大（多组内 max），再与
    # och//actp 一起必须全部 <=4096（原代码注释标出的旧阈值 8192 已被替换为 4096）。
    # 若模板返回空形状集合，对空集合 max 会抛 ValueError；此处不吞异常。
    dim_constraints = max(max(opt.weight_shape()), max(opt.S2P_buffer_shape()), conv.och // conv.actp) <= 4096     # 8192

    # 最终合格标志为四项布尔条件的短路逻辑与：并行因子乘积<=150、近似存储<600、
    # 模板内部 opt_constraints_()、模板权重/S2P/输出维度<=4096。不会单独返回失败原因。
    constraint_flag =  pf_constraints and storage_constraints and opt.opt_constraints_() and dim_constraints
    attr_vec = attr_to_tuple(conv, latency)

    return constraint_flag, conv, Packing, DW, LUT, attr_vec, latency
    # 返回顺序是调用方解包契约：(标志, conv, Packing, DW, LUT, 属性向量, 延迟)；
    # Check_Opt_Samples.py 和 Sampling 方法都依赖这一顺序，不能更改。


class Opt_Sampling:
	"""
	样本收集器：反复调用 Random_Opt，在尝试预算内筛选合格且去重的候选并保存。

	状态字段（__init__ 建立）：
	    sample_tuple：已接受候选的 attr_vec 元组（用于线性成员检查，避免重复特征）；
	    find_num：已成功收集数；sample_dict：Sample_i → {'Type','Config'} 映射；
	    require_num：目标成功样本数；attempt_num：初始化时保存的尝试预算。
	注意：原实现的循环/收尾使用模块全局 attempt_num 的语义（见 Sampling 方法），
	      且 budget/数量不做正数校验；对象可重复调用 Sampling，状态不会自动清空。
	"""
	def __init__(self, require_num, attempt_num):
		"""
		初始化空的采样状态与预算，不在此处生成或校验样本。

		参数：
		    require_num：int，目标成功收集数（应由命令行正整数给出；类内未验证）。
		    attempt_num：int，最大尝试次数，保存为 self.attempt_num。
		返回：None。
		关键步骤：sample_tuple 置空元组；find_num 归零；sample_dict 置空字典；保存两个
		          预算参数。此方法不重置全局随机数，也不创建输出目录或验证参数合法性。
		注意：实际 Sampling 循环未读取 self.attempt_num（使用全局 attempt_num 的历史
		      实现缺陷），因此初始化保存值本身不控制循环；require_num 0/负值语义未定义。
		"""
		self.sample_tuple = ()
		self.find_num = 0
		self.sample_dict = {}
		self.require_num = require_num
		self.attempt_num = attempt_num

	def Sampling(self, save_path):
		# 注意：循环上限直接使用全局 attempt_num（不是 self.attempt_num）；直接运行脚本时
		# 该全局在 __main__ 第 230 行赋值，所以成立；从其它模块导入后单独调用且未赋值时
		# 会 NameError，这是原代码的隐式全局依赖。每次尝试最多产生/接受一个样本。
		"""
		执行随机采样→约束/去重筛选→接受并累计→达标后写出 JSON 的主收集循环。

		参数：
		    save_path：str 或 pathlib.Path，输出 JSON 路径；父目录须已存在。
		返回：None。成功时副作用为写 save_path；失败只打印并保留已有文件不变。
		关键步骤：
		    1. 循环 range(attempt_num)：注意这里读取的是模块全局 attempt_num（从本文件
		       __main__ 运行时存在且为 int），而不是 self.attempt_num；外部导入单独调用
		       而本模块全局未赋值时会抛 NameError；
		    2. 每次调用 Random_Opt() 解包七元组，C1=constraint_flag；
		       C2=not attr_vec in self.sample_tuple（线性查重，attr_vec 见 attr_to_tuple）；
		    3. 仅当 C1 and C2：用 list 重建 sample_tuple 并追加 attr_vec；构造
		       Type={'Packing','LUT','DW','Latency'}；遍历所有 attr_names，仅对 conv 实际
		       拥有的属性取值，若是 np.integer 转内置 int 以确保 json 可序列化，写入
		       Config；赋给 self.sample_dict['Sample_'+str(self.find_num)] 后递增 find_num；
		    4. find_num == self.require_num 时打印成功尝试数 i+1 并 break（先成功再检查相等，
		       所以 require_num<=0 时通常不会按预期停止，应使用正目标值）；
		    5. 循环结束后仅当 find_num == self.require_num，才以 UTF-8、indent=4
		       写 save_path（打开 'w' 会截断旧文件，失败则不会进入写文件分支）；
		       否则打印仅收集数量和抱歉信息，不写部分结果、不删除旧文件、不抛异常。
		注意：去重向量只覆盖部分字段，pack_flag/lshift/incbit/biasbit 等差异不参与判重；
		      无文件锁/原子替换，不设置 ensure_ascii=False；成功时保存字段顺序依插入顺序。
		"""
		for i in range(attempt_num):
			# 每次尝试都是独立的 Random_Opt；不合格(flag False)或属性向量已重复(C2 False)
			# 都不增加 find_num，但仍占用一次尝试名额；合格且新向量才会进入下方接受分支。
			constraint_flag, conv, Packing, DW, LUT, attr_vec, latency = Random_Opt()

			C1 = constraint_flag
			C2 = not attr_vec in self.sample_tuple

			if C1 and C2:
				# tuple 不可变：以 list 复制旧向量后 append 新向量，再转回 tuple 存回字段，
				# 每次都重建（O(n)），但避免了对外共享可变列表；C2 的成员检查同样是 O(n)。
				temp_list = list(self.sample_tuple)
				temp_list.append(attr_vec)
				self.sample_tuple = tuple(temp_list)

				# Type 保存原始类型标记，用于下游还原优化模板；Latency 原始为浮点 ns，
				# Packing/DW/LUT 都为 JSON 可序列化基本类型。Config 是动态字典，不是 conv 对象。
				dict_elem = {'Type': {'Packing': Packing, 'LUT': LUT, 'DW': DW, 'Latency': latency}}
				# 按 attr_names 固定顺序收集 conv 的动态属性：hasattr 过滤掉当前分支未设置的
				#（例如 FP 的 pack_flag）；numpy 整数标量转 int 避免 json.dump TypeError；
				# np.bool_ 不属于 np.integer（若出现需要上游另行处理），本脚本转换范围仅此判断。
				Config = {}
				for attr in attr_names:
					if hasattr(conv, attr):
						val = getattr(conv, attr)
						if isinstance(val, np.integer):
							val = int(val)
						Config[attr] = val
						
				dict_elem['Config'] = Config

				# 键从 Sample_0 开始递增且只在接受时自增；同一轮内按插入顺序写入 sample_dict。
				self.sample_dict['Sample_' + str(self.find_num)] = dict_elem

				self.find_num += 1
				# 到达目标数量即停止采样；判断为 == 而非 >=：若 require_num<=0，接受分支会让
				# find_num 超过目标而不再命中，最终不保存。正常应传正目标且尝试次数足够。
				if self.find_num == self.require_num:
					print(f"Successfully collected {self.require_num} samples within {i + 1} attempts!")
					break

		# 收尾条件必须是恰好达到目标（未达或超出均失败）；成功才写文件，失败仅打印，
		# 不写部分结果也不清理历史上同名文件。json.dump 未指定 ensure_ascii=False。
		if (self.find_num == self.require_num):
		# 保存只发生在此 if 内：文件写入 UTF-8、indent=4，json 默认 ASCII 转义；写失败
		#（如磁盘/权限）异常向上抛；未做原子写，进程中断可能留下截断的半文件。
			with open(save_path, 'w', encoding='utf-8') as f:
				json.dump(self.sample_dict, f, indent=4)
		else:
			print(f"Failed to collect required samples within {self.attempt_num} attempts, only collected {self.find_num} samples. Sorry!")
			# 失败信息只给出已收集数量与尝试预算；不保存部分 self.sample_dict，也不抛异常，
			# 因此调用者应检查目标输出是否存在/重新运行来判定是否达标。


# 仅作为脚本直接执行时进入命令行入口：参数为字符串，未设 required/default，
# 缺参数时 opt.xxx 为 None，下一段 int(None) 会抛 TypeError；未校验正负/范围。
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-rn', '--require-num', help='required number of samples')
    parser.add_argument('-an', '--attempt_num', help='number of sampling attenpts')
    parser.add_argument('-f', '--file-name', help='file name for saving generated samples')
    opt = parser.parse_args()

    # 输出目录 './Samples' 是相对当前工作目录（不是相对脚本文件）；is_dir 对不存在的
    # 路径为 False，随后 mkdir() 不递归、不带 exist_ok，若同名文件存在或权限不足会抛错。
    sample_dir = pathlib.Path('./Samples')
    if not sample_dir.is_dir():
        sample_dir.mkdir()

    # 这两个变量在模块全局命名空间赋值；尤其 attempt_num 会被 Opt_Sampling.Sampling
    # 通过全局查找读取（该方法内未用 self.attempt_num），所以直接运行本脚本才能工作。
    # 二者允许用户输入任意可转 int 字符串，没有检查正/负或 require_num<=attempt_num。
    attempt_num = int(opt.attempt_num)
    require_num = int(opt.require_num)
    # 输出路径为 ./Samples/<str(file_name)>；file_name 若是绝对路径/含目录分隔符，
    # pathlib 的拼接可能改变目标/需要已有子目录；不会为文件名中的子目录自动建目录。
    save_path = sample_dir / str(opt.file_name)
    # 先构造采集器再打印路径，此时还没有任何样本/输出文件生成。
    opt_samp = Opt_Sampling(require_num=require_num, attempt_num=attempt_num)

    print(save_path)

    # 用全局 time.time 墙钟测总耗时，计时只覆盖 Sampling（不包括导入/DSP 搜索器构造/
    # 目录创建和打印）；调用成功或异常退出都能观察到时间差计算的位置。
    t1 = time.time()
    opt_samp.Sampling(save_path)
    # 若采样失败，此调用不会抛异常（仅打印 Sorry）；脚本仍打印总耗时并正常结束。
    t2 = time.time()
    print(f'Spent {t2 - t1} seconds in total.')
