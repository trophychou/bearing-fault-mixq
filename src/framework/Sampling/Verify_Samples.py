# -*- coding: utf-8 -*-
# ============================================================================
# 文件：Sampling/Verify_Samples.py
# 作用：虽然文件名为 Verify_Samples，但此源码并不读取已有样本做验证，也没有权重/
#       余弦相似度/硬件精度检查；实际是另一套随机算子采样生成脚本（Sampling.py 的
#       变体）：随机组合打包方式、尺寸/通道/位宽、DSP 映射与并行因子，按约束及
#       属性向量去重，达到固定目标数量后写出 ./Samples/opt_10000.json。
# 流程位置：采样数据生成阶段的备选/变体工具；输出 Type+Config 形态与 Sampling.py
#       兼容，可交给 Gen_Opt_Samples.py 生成 HLS 源码并接 Run_samples/Collect_samples。
# 主要输入：无命令行参数/无输入文件；尝试数、目标样本数和输出文件名硬编码在
#       __main__（attempt_num=30000、require_num=10000、file_name='opt_10000.json'、
#       sample_dir=Path('./Samples')）。隐式依赖 cwd 相对路径 ../DSP_Explorer 与
#       ../Opt_Definition/ConvOpt_* 下的模块/模板，以及随机数全局状态。
# 主要输出：成功时覆盖写 ./Samples/opt_10000.json（UTF-8、indent=4）：Sample_0...
#       每项 {'Type': Packing/LUT/DW/Latency, 'Config': 采样参数}；失败仅打印 Sorry，
#       不写部分结果也不清理旧文件；目录仅在成功分支按需创建。
# 主要依赖：random.choice、json、pathlib、numpy、sys；DSP_Config_Search(27,18,8)
#       （注意比 Sampling.py 多传一个 8）和六个 ConvOpt_* Opt 模板类；import 时会
#       执行候选列表与 DSP_Explorer 构造。不需要 argparse/time/pandas。
# 与 Sampling.py 的关键差异（保留为原代码行为，注释不改逻辑）：
#   1. candidate_W 是 8..640 的全部偶数（317 个，均匀抽取）；icol 与 irow 各自独立
#      抽取且不做长宽比例约束；ich/och 从 19 个不重复通道值均匀抽，不做 och/ich 比例
#      筛选（DW 仍强制 ich=1）。Sampling.py 则采用混合加权 W、比例窗口与重复权重 CH。
#   2. LUT=True 比例 5/20=25%，DW=True 比例 4/10=40%（仅在 FP 分支抽 DW）；
#      candidate_W/CH 的候选范围与 Sampling.py 的并非完全相同（如 W 连续全偶数）。
#   3. 所有并行因子（simd/pe/actp/in_pe）用 get_factors 枚举因子后均匀 choice，
#      不存在 Sampling.py 的 get_pf 中间因子×8 加权；DSP_Explorer 构造参数为
#      (27,18,8)；没有 overlap 候选，查询固定 overlap=1，FP/KP 的过滤开关同采样器。
#   4. Random_Opt 的维度约束阈值为 <=8192（Sampling.py 版本为 <=4096），其余条件
#      形式相同：pf 乘积<=150、近似存储和<600、模板 opt_constraints_() 与维度上界。
#   5. Opt_Sampling.__init__ 多接收 sample_dir 并保存；Sampling() 不接收参数且输出
#      依赖模块全局 attempt_num、sample_dir、file_name（而不是 self.attempt_num 或
#      仅 self.sample_dir）。直接运行本脚本时这些全局在 __main__ 已赋值故能工作；
#      被其它模块导入后直接调用而本模块全局未赋值时，会 NameError。
#   6. 文件末尾固定采集 10000 个样本/30000 次尝试、固定文件名，无 CLI、无 seed；
#      不同时满足目标时正常打印失败，不抛异常，也不输出部分 JSON。
# 其它注意事项：DSP 查找 f'w{wbit}a{abit}' 缺键、因子/除法前置假设不满足、模板
#       约束/形状方法异常均未捕获；随机结果不可复现；全局 DSP_Explorer 可能带缓存。
#       写入默认 json.dump 的 ensure_ascii=True；写失败/权限异常向上传播。注释遵循
#       原文件混用空格与 Tab 的缩进，只加注释/docstring，不改模板以外的任何代码。
# ============================================================================
# random.choice 用于候选抽样；json 读写（本文件只写）、pathlib 拼输出目录；
# numpy 提供位宽/移位候选及随机标量类型；argparse/time 未导入（固定入口参数）。
from random import choice, sample
import json
import pathlib
import math
import numpy as np
import sys
# 将 ../DSP_Explorer 与 ../Opt_Definition/ConvOpt_* 六个子目录追加进 sys.path：
# 这些路径都相对当前 cwd（不是相对本文件），用于导入 DSP 搜索器与模板类；
# 必须在约定的 Sampling/ 目录运行，否则后续导入可能失败。
sys.path.append('../DSP_Explorer/')
sys.path.append('../Opt_Definition/ConvOpt_FP/')
sys.path.append('../Opt_Definition/ConvOpt_FP_DW/')
sys.path.append('../Opt_Definition/ConvOpt_FP_DW_LUT/')
sys.path.append('../Opt_Definition/ConvOpt_FP_LUT/')
sys.path.append('../Opt_Definition/ConvOpt_KP/')
sys.path.append('../Opt_Definition/ConvOpt_KP_LUT/')
# DSP 效率搜索器，给出位宽组合下的 FPGA DSP 打包/分离参数；与 Sampling.py 不同，
# 这里全局实例化传三个参数 (27,18,8)，多出的 8 由 DSP_Config_Search 自己解释。
from dsp_eff_search import DSP_Config_Search

# 六个 Opt 模板类，分别对应 FP 的普通/DW/LUT 组合及 KP 的普通/LUT；下方
# Random_Opt 按 Packing/DW/LUT 选择，类内部约束/形状方法也参与采样筛选。
from ConvOpt_FP import FP_Opt_Templates
from ConvOpt_FP_LUT import FP_LUT_Opt_Templates
from ConvOpt_FP_DW import FP_DW_Opt_Templates
from ConvOpt_FP_DW_LUT import FP_DW_LUT_Opt_Templates
from ConvOpt_KP import KP_Opt_Templates
from ConvOpt_KP_LUT import KP_LUT_Opt_Templates

# 延迟候选（原注释单位 ns）：六值等概率抽取，进入 Type.Latency 与去重向量，
# 不参与 constraint_flag 的计算，也没有计时/实测含义。
candidate_latency = [10.0, 6.667, 4.667, 4.0, 3.333, 2.667]     # lacency (ns)

# 卷积核尺寸候选：奇数 1/3/5/7，等概率四选一。
candidate_K = [1, 3, 5, 7]
# 本变体的 W 候选是 np.arange(8,641,2) 展开的列表：8..640 的全部偶数（317 个），
# 每个值被 choice 选中的概率相同；icol、irow 独立抽取，不设长宽比例窗口，
# 因此可能产生很狭长/扁平的结构（与 Sampling.py 的混合列表+比例筛选不同）。
candidate_W = list(np.arange(8, 640 + 1, 2))
# 通道候选为 19 个互不重复的值（1,2,3,4,6,8,12,...,512）；choice 对每个值等概率，
# 没有 Sampling.py 的重复项加权；代码注释说明 768/1024 被认为太大而未列入。
# DW 为 True 时 ich 会强制为 1，否则 ich/och 都从本表独立抽，不检查二者比例。
candidate_CH = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 384, 512]   # 768 and 1024 seem too large
# 量化位宽候选 2..8 共 7 个整数值（numpy.arange 产生 numpy 整数标量）；
# abit/wbit/obit 分别独立等概率抽取。
candidate_BIT = list(np.arange(2, 8 + 1, 1))
candidate_POOL = [True, False]
# 左移位数候选 4..16（13 个整数）；在后续用于估计 T=abit+wbit+lshift-1 与偏置位宽。
candidate_lshift = list(np.arange(4, 16 + 1, 1))
# 打包方案候选：浮点打包 FP（可再做 DW）或核打包 KP（可再做核内并行）；二者等概率。
candidate_Packing = ['FP', 'KP']
# 原注释保留了 candidate_LUT=[False,True] 的旧设想；实际用 15 个 False + 5 个 True
# 的重复列表实现 LUT=True 的 25% 抽样权重。重复元素是概率权重而非集合去重。
# candidate_LUT = [False, True]
candidate_LUT = [False] * 15 + [True] * 5
# DW 候选同理为 6 个 False + 4 个 True：列表项抽样使 DW=True 权重 40%；
# 但只有 Packing=='FP' 才会抽 DW，KP 强制 DW=False，因此 FP 分支内的条件概率仍 40%。
candidate_DW = [False] * 6 + [True] * 4
# 全局 DSP 搜索器构造参数 (27,18,8)：后两项/第三项不是本文件定义的几何常量，
# 具体含义由 DSP_Config_Search 内部决定；与 Sampling.py 的 (27,18) 不同，若其
# 影响打包搜索空间/缓存则样本分布也不同；未设置随机种子。
DSP_Explorer = DSP_Config_Search(27, 18, 8)

attr_names = ['k', 'icol', 'irow', 'ich', 'och', 'max_pool', 'abit', 'wbit', 'obit', 'kp',
			 'np', 'gb', 'w_sep', 'a_sep', 'simd', 'pe', 'actp', 'kpf', 'in_pe', 'lshift',
			 'incbit', 'biasbit', 'pack_flag']

def attr_to_tuple(conv, latency):
	"""
	把参数对象的关键属性与延迟拼成去重用的固定 20 维元组（与 Sampling 模块同口径）。

	参数：
	    conv：采样得到的 ConvParam 动态对象，需有 attr_names 前 19 项属性
	          （k、icol、irow、ich、och、max_pool、abit/wbit/obit、kp/np/gb、
	           w_sep/a_sep、simd/pe/actp/kpf/in_pe）。
	    latency：float，从 candidate_latency 选出的延迟（ns）。
	返回：
	    tuple，长度为 20：依次 getattr(conv, elem)（elem∈attr_names[:19]）后再追加
	    latency；供 Opt_Sampling 的 C2 成员检查使用。
	关键步骤：遍历前 19 个属性名 append→append latency→tuple()。
	注意：有意跳过 attr_names 后四项（lshift、incbit、biasbit、pack_flag），也不含
	      Packing/DW/LUT；这些字段不同的候选可能被去重为同一向量，去重并非完整配置
	      唯一性。缺属性抛 AttributeError；不检查 latency 类型。
	"""
	attr_list = []
	# 与 Sampling.py 相同：只取 attr_names[:19]（k..in_pe，含 DSP 映射/并行因子），
	# 不含 lshift/incbit/biasbit/pack_flag；第46行追加 latency 得20维去重键。
	# 即使本变体修改了候选/阈值，去重语义也与旧采样器保持一致。
	for elem in attr_names[:19]:                     # lshift, incbit, biasbit are not important
		attr_list.append(getattr(conv, elem))

	attr_list.append(latency)

	return tuple(attr_list)
	# 返回 20 维 tuple（19 个参数属性 + latency）；调用方将它存入 sample_tuple 判重。

class ConvParam:
    """
    采样参数的轻量动态容器类。

    类体仅 Ellipsis，不声明字段/方法；Random_Opt 创建对象后动态赋予 k/icol/irow、
    ich/och、max_pool、abit/wbit/obit、lshift/incbit/biasbit 以及 kp/np/gb/w_sep/
    a_sep、simd/pe/actp/kpf/in_pe；KP 分支还设置 pack_flag。模板/约束方法读取这些
    属性，缺失时 AttributeError 或 hasattr 跳过；类不做类型/范围校验。
    """
    ...

def sample_from_list(candidate_list):
    """
    从候选序列中随机取一个元素（调用模块 random.choice 的全局 RNG）。

    参数：
        candidate_list：非空列表/序列，如 candidate_*、get_factors 的结果或 [k,1]。
    返回：
        choice(candidate_list) 选中的单个元素，可能是 numpy 数值标量。
    关键步骤：直接委托 choice，没有显式 seed/rng 参数，也没有额外加权。
    注意：空列表抛 IndexError；候选列表中的重复项（如 candidate_LUT/DW）在 choice
          看来就是增加权重的重复元素；不修改输入。若要让结果可复现须由外部设置
          random.seed；本脚本没有设置。
    """
    return choice(candidate_list)

# 因子工具：本文件没有 get_pf，所有并行因子候选都来自此函数的升序全因子列表；
# 因此因子选择是等概率的（与采样主版本对中间因子×8 加权不同）。
def get_factors(m):
    """
    枚举正整数 m 的所有正因子（含 1 与 m），按从小到大返回。

    参数：
        m：正整数基（如 ich、och、och//kp、pe*kp 等；隐含可正常整除/取模）。
    返回：
        list[int]：遍历 i∈[1,m]，若 m % i == 0 则追加 i，否则跳过；结果为升序
        全因子列表，无重复项。
    关键步骤：朴素 O(m) 枚举取模；不提前 break，不检查输入范围/类型。
    注意：m=1 返回 [1]；m<=0/非整型时：负数或 0 的 range 为空若先到 range，浮点
          取模可能得到空/异常；下游 choice 对空列表会 IndexError。本函数不提供
          Sampling.py 中 get_pf 的带权重复列表，因此调用方对因子是等概率抽取。
    """
    factors = []
    for i in range(1, m + 1):
        if m % i == 0:
            factors.append(i)

    return factors
    # 返回升序全部正因子；与 Sampling.py 的 get_pf 不同，这里不复制中间因子加权重。

# 候选构造器（无参数）：尺寸/通道/位宽的分布、DSP 映射与阈值都是本变体的独立配置；
# 返回值与 Sampling.py 同为 7 元组，外部还原/生成代码可复用同一 Type/Config 约定。
def Random_Opt():
    """
    随机构造一个候选卷积算子，按模板/近似资源约束评估后返回七元组（采样变体）。

    参数：无。使用本模块的 candidate_* 全局候选集、DSP_Explorer(27,18,8) 和六个
          Opt 模板类；依赖 random 全局状态，无显式参数/随机种子。
    返回：七元组 (constraint_flag, conv, Packing, DW, LUT, attr_vec, latency)：
          - constraint_flag：bool，并行、存储、模板约束、维度四类的逻辑与；
          - conv：ConvParam，保存架构/位宽/DSP 查找映射/并行因子等动态属性；
          - Packing∈{'FP','KP'}；DW/LUT 为 bool；latency float（ns）；
          - attr_vec：长度 20 的 attr_to_tuple(conv, latency) 去重向量。
    关键步骤：
        1. 选 Packing；仅 FP 时从 candidate_DW（False 6 份、True 4 份）抽 DW，KP 强制
           DW=False；LUT 从 False 15 份、True 5 份中抽（True≈25%），不依赖 Packing；
        2. 架构：k∈{1,3,5,7}；icol、irow 各从候选 W=8..640 的全部偶数均匀独立抽取
           （不限制 irow/icol 长宽比）；DW 时 ich=1，否则从 19 个不重复通道候选均匀抽；
           och 独立均匀抽；max_pool∈{True,False}；acc_num=k(DW) 或 k*ich(普通)；
        3. 量化：abit/wbit/obit∈2..8；lshift∈4..16；T=abit+wbit+lshift-1；
           skew=min(8,T-2)；incbit/biasbit 从 [T-skew,T+skew] 的整数候选各抽一次后
           分别 min(...,27)/min(...,40) 封顶；
        4. DSP：固定 overlap=1；FP 用 Filter_Packing_EN=True、Kernel_Packing_EN=False，
           KP 相反；wbmin/wbmax/abmin/abmax=2/8/2/8，传 k、acc_num、och；用
           f'w{wbit}a{abit}' 查 kp、np、gb、w_sep、a_sep；KP 另存 pack_flag；
        5. 并行因子（全部 get_factors 均等抽因子，不做 get_pf 加权）：
           simd=get_factors(ich) 的因子；KP 时 pe=get_factors(och//kp) 的因子，否则
           get_factors(och)；actp 取自 get_factors(pe*kp)（KP）或 get_factors(pe)；
           kpf 在 [k,1] 等概率选；in_pe=DW ? get_factors(och) : get_factors(ich)；
        6. 约束：
           pf_constraints = (w_sep*a_sep)*simd*kpf*pe <= 150；
           存储（按 bit/(8*1024) 折算约 KiB）：
             s2p_buffer=(k+1)*icol*(DW?och:ich)*abit/(8*1024)，
             weight_rom=k*k*ich*och*wbit/(8*1024)，
             para_rom=(biasbit+incbit)*och/(8*1024)，
             storage_constraints = 三者之和 < 600；
           按 Packing/DW/LUT 实例化 Opt 模板；KP 设 conv.pack_flag=Pack_Flag；
           dim_constraints = max(max(opt.weight_shape()), max(opt.S2P_buffer_shape()),
                                conv.och // conv.actp) <= 8192（本变体阈值 8192）；
           constraint_flag = pf_constraints and storage_constraints and
                             opt.opt_constraints_() and dim_constraints；
        7. latency 从六值 candidate_latency 等概率抽取；attr_vec=attr_to_tuple(...)。
    注意事项：DSP 查找缺键/模板构造/约束方法/空形状集合皆可能抛异常；och//kp、
          och//actp 等整数除法隐含因子可整除假设；约束只是采样期近似筛选用非最终
          综合/精度结论；抽样的实际分布还受随机 RNG 状态影响。
    """
    conv = ConvParam()
    # packing
    # 打包方式先选；然后 FP 才抽 DW（40% True 权重），否则 DW=False；LUT 独立抽（25%）。
    Packing = sample_from_list(candidate_Packing)
    if Packing == 'FP':
        # DW = sample_from_list([True, False])
        DW = sample_from_list(candidate_DW)
    else:
        DW = False
    LUT = sample_from_list(candidate_LUT)
    # 此处 LUT 抽样（25% True）独立于 Packing/DW；DW 的权重仅在 Packing=='FP' 才用到。

    # sample architecture
    # 架构：k 与 W/CH/POOL 各自独立取样；与采样主版本相比，这里 irow 直接取 W 候选，
    # 无 irow_list 比例筛选，ich/och 都均匀取不重复的 CH 候选，也不检查 och/ich 比例。
    # 极端通道比或长宽比因此可能出现，由后续模板约束/维度筛选处理，采样器不做保证。
    conv.k = sample_from_list(candidate_K)
    conv.icol = sample_from_list(candidate_W)
    conv.irow = sample_from_list(candidate_W)
    # DW 强制输入通道 ich=1（每个输出通道独立卷积核）；普通卷积从 candidate_CH 均匀抽，
    # 不再与 och 做 [1/8,8] 比例筛选；och 在两种情况都独立从 candidate_CH 抽取。
    conv.ich = 1 if DW else sample_from_list(candidate_CH)
    conv.och = sample_from_list(candidate_CH)
    conv.max_pool = sample_from_list(candidate_POOL)
    # 传入 DSP 搜索的累加器估计：DW 取 k，普通卷积取 k*ich；不是 k*k*ich 的展开写法，
    # 保持与主版本相同的近似口径（其具体解释由 DSP_Explorer 实现决定）。
    acc_num = conv.k if DW else conv.k * conv.ich

    # sample bit-width
    # 量化位宽各独立抽 2..8；以下与主版本公式相同，使用 numpy 候选产生的标量，
    # 在最终 Config 收集时由 np.integer→int 转成 JSON 可写类型。
    conv.abit = sample_from_list(candidate_BIT)
    conv.wbit = sample_from_list(candidate_BIT)
    conv.obit = sample_from_list(candidate_BIT)

    # lshift 抽 4..16；T 是乘法/偏置定点的扩张位宽估计；skew 限制偏置/增量可在 T 周围
    # 波动最多 ±8 且保证 T-2 非负（本候选最小 T=2+2+4-1=7，故 skew=min(8,T-2)）。
    conv.lshift = sample_from_list(candidate_lshift)
    T = conv.abit + conv.wbit + conv.lshift - 1
    skew = min(8, T - 2)
    # inc_bias_skew 为以 T 为中心、±skew 范围的整数候选列表（numpy 数组转 list）；
    # incbit、biasbit 分别随机取一个候选，再按 27/40 上限裁剪（min 返回 numpy 标量），
    # 两者写入 Config 并参与 para_rom，但不在 attr_to_tuple 的去重向量内。
    inc_bias_skew = list(np.arange(-skew, skew + 1) + T)
    conv.incbit = min(sample_from_list(inc_bias_skew), 27)
    conv.biasbit = min(sample_from_list(inc_bias_skew), 40)
    # incbit/biasbit 上限分别为 27/40；之后存储近似使用它们，最终也作为 Config 字段。

    # dsp search
    # DSP 查询分支：FP（过滤打包启用、核打包禁用）与 KP（过滤禁用、核打包启用）
    # 都固定 overlap=1、位宽范围 wb 2..8/ab 2..8，并把 K=k、acc_num、och 传给搜索器；
    # 这里没有随机 overlap 变量，与主版本不同（主版本抽了 overlap 却也没传）。
    if Packing == 'FP':
        DSP_Config_Lookup = DSP_Explorer.Packing_Exploration(K=conv.k, overlap=1, wbmin=2, wbmax=8, abmin=2, abmax=8,
                                                             Filter_Packing_EN=True, Kernel_Packing_EN=False, acc_num=acc_num,
                                                             och=conv.och)
    else:
        DSP_Config_Lookup = DSP_Explorer.Packing_Exploration(K=conv.k, overlap=1, wbmin=2, wbmax=8, abmin=2, abmax=8,
                                                             Filter_Packing_EN=False, Kernel_Packing_EN=True, acc_num=acc_num,
                                                             och=conv.och)
    # 以 f'w{wbit}a{abit}' 索引查找表；键缺失会 KeyError。kp/np/gb 及分离因子分别在
    # 下面 5 行取出，并存入 conv 供模板/约束与 Config 导出（同样的重复索引保持原样）。
    conv.kp = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['kp']
    conv.np = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['np']
    conv.gb = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['gb']
    # 原注释掉的 'if not LUT:' 表明曾考虑按 LUT 分支取 w_sep/a_sep；现实现无分支，
    # 任何 Packing/LUT 都采用查找表的 w_sep/a_sep。不要因注释误读为 LUT 会改变取值。
    # if not LUT:
    conv.w_sep = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['w_sep']
    conv.a_sep = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['a_sep']
    # 将查找表结果写入 conv；注意 conv.pack_flag 仅 KP 分支设置，FP 无该属性。

    # 并行因子候选：与 Sampling.py 不同，这里全部调用 get_factors，得到升序、无重复的
    # 全部正因子列表并等概率抽取，没有 get_pf 的中间因子加权。
    # sample parallelism factors
    # simd 从 ich 的全部因子均匀抽；DW 的 ich=1 时因子只有 [1]，故 simd 必为 1；
    # 普通卷积则取决于 ich 的约数个数。
    candidate_ICH_PF = get_factors(conv.ich)
    conv.simd = sample_from_list(candidate_ICH_PF)
    # pe：KP 时先对 och//kp 取因子（假设 kp 整除且结果为正），否则对 och 取因子；
    # 注意 KP 下 pe 候选基于 och/kp，与随后 actp 的基数 pe*kp 相呼应。
    candidate_OCH_PF = get_factors(conv.och // conv.kp) if Packing == 'KP' else get_factors(conv.och)
    conv.pe = sample_from_list(candidate_OCH_PF)
    # actp：KP 时从 pe*kp 的所有因子抽，否则从 pe 的所有因子抽；它为 pe 或 pe*kp 的因子，
    # 后续维度检查使用 och // actp（KP 时因 pe 整除 och//kp，乘积整除 och 的前提同前）。
    candidate_ACTP = get_factors(conv.pe * conv.kp) if Packing == 'KP' else get_factors(conv.pe)
    conv.actp = sample_from_list(candidate_ACTP)
    # kpf 在卷积核尺寸 k 与 1 间等概率二选一；它进入并行乘积 pf_constraints 与 Config，
    # 但不在去重 attr 切片中；当 k=1 时两个候选值相同，实际恒为1。
    conv.kpf = sample_from_list([conv.k, 1])
    # in_pe：DW 时从 och 的因子抽，普通时从 ich 的因子抽；均等概率（因子个数多者各因子
    # 概率较低）。随后保存到 conv.in_pe，进入去重向量与 HLS 输入位宽计算。
    candidate_INPE = get_factors(conv.och) if DW else get_factors(conv.ich)
    conv.in_pe = sample_from_list(candidate_INPE)

    # latency (or frequency)
    # 延迟六选一（等概率，ns），仅进入返回元组、Type.Latency 与 attr_vec；不影响
    # constraint_flag；与候选延迟的具体值精度（如 6.667）原样保留。
    latency = sample_from_list(candidate_latency)

    # constraints for parallelism factor
    # 并行度约束：(w_sep*a_sep)*simd*kpf*pe <=150（含等号）；与 Sampling.py 同式但因子
    # 抽自均匀全因子候选，分布不同；kpf 可能等于1（k=1时必为1）或 k，会收紧大核组合。
    pf_constraints = (conv.w_sep * conv.a_sep) * conv.simd * conv.kpf * conv.pe <= 150
    # pf_constraints 是布尔值，可能是 numpy bool（若因子为 numpy 标量）；最终逻辑与
    # 可能得到 numpy.bool_，返回给调用方作为 C1 真值使用；本脚本不对其强制 bool。

    # constraints for on-chip buffer storage
    # 存储近似（按位折算/8192，约 KiB）：s2p_buffer 在 DW 下用 och 否则 ich；weight_rom
    # 为 k*k*ich*och*wbit；para_rom 为每输出通道 (biasbit+incbit) 位折 KiB；三者相加
    # 严格小于 600。这里仅是采样筛选公式，不含所有硬件开销，也不是综合实测。
    s2p_buffer = ((conv.k + 1) * conv.icol * conv.och * conv.abit / (8 * 1024)) if DW else ((conv.k + 1) * conv.icol * conv.ich * conv.abit / (8 * 1024))
    weight_rom = conv.k * conv.k * conv.ich * conv.och * conv.wbit / (8 * 1024)
    para_rom = (conv.biasbit + conv.incbit) * conv.och / (8 * 1024)
    storage_constraints = (s2p_buffer + weight_rom + para_rom) < 600
    # storage_constraints 与 pf_constraints 都是采样近似筛选；阈值 600 与主版本一致，
    # 单位为按位折算的 KiB 口径，不是 Vivado 实测 BRAM/DSP 结果。

    # 模板选择分支与主版本一致：FP 按 DW/LUT 四选一；KP 按 LUT 二选一并在构造前写入
    # conv.pack_flag（来自查找表 Pack_Flag）；FP 不写 pack_flag，因此其 Config 通常
    # 不含该 attr，而 attr_names 循环使用 hasattr 会跳过缺失项。
    if Packing == 'FP':
    	if DW:
    		opt = FP_DW_LUT_Opt_Templates(conv) if LUT else FP_DW_Opt_Templates(conv)
    	else:
    		opt = FP_LUT_Opt_Templates(conv) if LUT else FP_Opt_Templates(conv)
    else:
    	conv.pack_flag = DSP_Config_Lookup[f'w{conv.wbit}a{conv.abit}']['Pack_Flag']
    	opt = KP_LUT_Opt_Templates(conv) if LUT else KP_Opt_Templates(conv)

    # 维度上界：模板权重形状集合取最大、S2P 缓存形状集合取最大，再加 och//actp；
    # 三者均 <=8192（注意采样主版本是 <=4096，本变体放宽）。对空形状集合 max 会抛
    # ValueError；没有捕获模板内部错误；形状返回须为可 max 的可迭代数值。
    dim_constraints = max(max(opt.weight_shape()), max(opt.S2P_buffer_shape()), conv.och // conv.actp) <= 8192
    # 本变体维度阈值 8192；与 Sampling.py 的 4096 不同，可能接受更大的权重/缓存形状，
    # 下游 HLS 可综合性与实际资源不受此采样阈值保证。

    # 最终合格标志：并行、存储、模板自身约束与维度上界四项的逻辑与；短路求值可能
    # 使后面的 opt_constraints_() 不执行，但无副作用要求。attr_vec 始终按 conv 与
    # latency 计算（无论约束是否通过），返回值由调用方决定是否接受。
    constraint_flag =  pf_constraints and storage_constraints and opt.opt_constraints_() and dim_constraints
    attr_vec = attr_to_tuple(conv, latency)

    # 返回顺序 (constraint_flag, conv, Packing, DW, LUT, attr_vec, latency) 与
    # Sampling.py 一致；下方 Sampling 方法与 Check_Opt_Samples 等按此顺序解包。
    return constraint_flag, conv, Packing, DW, LUT, attr_vec, latency
    # 返回七元组契约；constrained=False 的 conv 仍被返回（供调用方观察/拒绝），
    # 本文件 Opt_Sampling 仅在 C1 and C2 时才保存它。


class Opt_Sampling:
	"""
	样本收集器（变体）：在尝试预算内反复采样，接受合格且去重的新候选并写样本 JSON。

	状态字段（在 __init__ 建立）：
	    sample_tuple：已接受候选的 attr_vec 元组，用于线性判重；
	    find_num：已接受样本数；sample_dict：Sample_i→{'Type','Config'} 映射；
	    sample_dir：调用方传入的输出目录 Path（保存但保存分支实际混用模块全局）；
	    require_num：目标成功数；attempt_num：最大尝试次数（仅用于失败信息/初始化）。
	注意：Sampling 方法没有参数且依赖模块全局 attempt_num、sample_dir、file_name；
	      重复调用不重置状态；具体缺陷与原因见 Sampling/__init__ 的 docstring。
	"""
	def __init__(self, sample_dir, require_num, attempt_num):
		"""
		初始化采样状态与预算，并记录输出目录对象。

		参数：
		    sample_dir：输出目录（通常为 pathlib.Path('./Samples')），保存为 self.sample_dir；
		    require_num：int，目标成功收集数；
		    attempt_num：int，最大尝试次数，保存为 self.attempt_num。
		返回：None。状态初始值为 sample_tuple=()、find_num=0、sample_dict={}。
		关键步骤：仅做字段赋值，不验证正数/目录是否存在，不创建目录，不设随机种子。
		注意：Sampling() 的循环不读取 self.attempt_num，而读模块全局 attempt_num；
		      收尾保存时 sample_dir/file_name 也主要依赖模块全局，因此仅靠本构造参数
		      并不足以让类在任意导入场景下独立工作（见方法说明）。
		"""
		self.sample_tuple = ()
		self.find_num = 0
		self.sample_dict = {}
		self.sample_dir = sample_dir
		self.require_num = require_num
		self.attempt_num = attempt_num

	def Sampling(self):
		# 关键隐式全局：attempt_num 不是方法参数/实例属性，此处按模块全局查找；直接
		# 运行本脚本时 __main__ 第200行已在模块命名空间赋值，故正常；如导入后单独调用
		# 且未定义 attempt_num 则 NameError（与 Sampling.py 的 Sampling 方法同型缺陷）。
		"""
		执行随机采样→接受去重候选→达标写出 JSON 的采样循环（依赖模块全局变量）。

		参数：无（self 之外无 save_path/file_name/attempt_num 参数）。
		返回：None；成功时写 JSON 并打印成功信息，失败仅打印 Sorry。
		关键步骤：
		    1. 循环 for i in range(attempt_num)：attempt_num 是自由引用，不是 self.attempt_num；
		       直接运行本脚本时由 __main__ 顶层赋值 30000 所以可查全局；被导入后调用而
		       未在本模块全局定义 attempt_num 时会 NameError；
		    2. Random_Opt() 解包七元组；C1=constraint_flag；
		       C2=not attr_vec in self.sample_tuple（O(n) 线性检查）；
		    3. C1 and C2 时接受：用 list 复制 sample_tuple、append attr_vec、转 tuple 存回；
		       构 Type={'Packing','LUT','DW','Latency'}；按 attr_names 遍历 conv，
		       hasattr 存在的属性复制进 Config，np.integer 转 int（供 json 序列化）；
		       Type+Config 存入 sample_dict['Sample_'+str(self.find_num)]，然后 find_num+=1；
		    4. find_num == self.require_num 时打印成功（i+1 为实际尝试次数）并 break；
		       == 而非 >=，require_num<=0 时接受会越过等号导致最终不保存（正常应正数）；
		    5. 循环结束若 find_num == self.require_num（恰好达标）：
		         if not sample_dir.is_dir(): sample_dir.mkdir()
		         with open(self.sample_dir / file_name,'w',encoding='utf-8') as f:
		             json.dump(self.sample_dict,f,indent=4)
		       其中 sample_dir、file_name 均是自由全局名（不是方法参数，也不是
		       self.sample_dir 的检查/命名！）；直接运行时由 __main__ 设置为
		       sample_dir=Path('./Samples')、file_name='opt_10000.json'，故可工作。
		       这造成：外部导入调用若未设置本模块全局就会 NameError；检查 mkdir 用全局
		       sample_dir，而 open 用 self.sample_dir / 全局 file_name，两者可能不一致；
		       mkdir 不递归、不带 exist_ok，父目录缺失/同名文件存在会失败；
		       open('w') 覆盖已有文件，默认 JSON ASCII 转义。
		    6. 未达标则 print 使用 self.attempt_num 的失败信息（只打印，不抛异常、不写
		       部分结果、不删除旧输出文件）。
		注意：去重向量只含 19 个属性+latency，不覆盖 lshift/incbit/biasbit/pack_flag/
		      Packing/DW/LUT，故不是完整配置唯一性；循环可能耗时且不可中断/无进度条；
		      没有随机种子，重复运行可能得到不同样本；成功后无返回值/无文件校验。
		"""
		for i in range(attempt_num):
			# 每轮独立随机采样七元组；C1=是否满足约束，C2=属性向量是否未出现过；任一不满足
			# 只耗一次尝试，不改变 find_num/字典。接受后才把新向量加入去重集合。
			constraint_flag, conv, Packing, DW, LUT, attr_vec, latency = Random_Opt()

			C1 = constraint_flag
			C2 = not attr_vec in self.sample_tuple

			if C1 and C2:
				# tuple 不可变，用 list 复制后 append 再转回 tuple；O(n) 重建避免共享可变对象，
				# 同时 C2 的成员检查也是 O(n)，样本数大时累计成本明显，但原实现语义保持不变。
				temp_list = list(self.sample_tuple)
				temp_list.append(attr_vec)
				self.sample_tuple = tuple(temp_list)

				# Type 保存四个元信息字段（Packing/DW/LUT 是采样时的 bool/字符串，Latency 为 ns
				# 浮点）；Config 则按 attr_names 保存动态参数：仅 hasattr 为真才写，np.integer
				# 转 Python int 以防 json.dump 不支持 numpy 标量；其它类型（如 bool/float/str）
				# 原样。FP 缺 pack_flag 时自然跳过；lshift/incbit/biasbit 若存在会进入 Config。
				dict_elem = {'Type': {'Packing': Packing, 'LUT': LUT, 'DW': DW, 'Latency': latency}}
				Config = {}
				for attr in attr_names:
					if hasattr(conv, attr):
						val = getattr(conv, attr)
						if isinstance(val, np.integer):
							val = int(val)
						Config[attr] = val
						
				dict_elem['Config'] = Config

				# 样本键从 Sample_0 递增，仅在 C1 and C2 接受时写入和自增；字典保持插入顺序。
				self.sample_dict['Sample_' + str(self.find_num)] = dict_elem

				self.find_num += 1
				# 达目标即打印并 break；采用 == 而非 >=：若传入非正目标 require_num<=0，接受使
				# find_num 递增会越过0/负值，不会命中该判断，循环可能跑完且最终不满足保存条件。
				# 故目标应为正整数且尝试次数应足够；本脚本入口硬编码 10000/30000。
				if self.find_num == self.require_num:
					print(f"Successfully collected {self.require_num} samples within {i + 1} attempts!")
					break

		# 收尾仅 find_num==require_num 才保存，未达标（含超过目标的历史异常输入）只打印
		# 失败；该 if 引用模块全局 sample_dir、file_name（而非全部 self属性），见下文注释
		# 与 docstring；保存写入 UTF-8、indent=4、默认 ensure_ascii=True，失败不写部分结果。
		if (self.find_num == self.require_num):
			# 目录检查/创建使用自由变量 sample_dir（模块全局），不是 self.sample_dir；直接
			# 运行脚本时 __main__ 第203行给全局 sample_dir 赋值，所以成立；外部导入且未在
			# 本模块全局定义 sample_dir 时 NameError。is_dir False 且路径不存在才 mkdir()，
			# 不递归、不带 exist_ok；若同名普通文件存在则 mkdir 抛 FileExistsError。
			if not sample_dir.is_dir():
				sample_dir.mkdir()
			# 路径混用：检查用全局 sample_dir，打开却用 self.sample_dir / file_name；file_name
			# 也是模块全局（直接运行时为 'opt_10000.json'），不是方法参数。若调用者构造时传入
			# 的目录与模块全局不同，可能检查一处却写另一处；open('w') 默认会覆盖旧文件。
			with open(self.sample_dir / file_name, 'w', encoding='utf-8') as f:
				json.dump(self.sample_dict, f, indent=4)
		else:
			# 失败分支使用 self.attempt_num（而不是循环里的全局 attempt_num）打印预算；
			# 只打印信息，不抛异常、不删除旧同名文件、不写部分 JSON。
			print(f"Failed to collect required samples within {self.attempt_num} attempts, only collected {self.find_num} samples. Sorry!")
			# 失败只打印 Sorry，不抛异常、不写部分 sample_dict，也不清理之前同名输出文件；
			# 之后脚本结束（若在交互式导入中调用，则由调用者处理该状态）。


# 仅脚本作为 __main__ 直接运行时执行：顶部缩进为 Tab 顶层脚本块；这里给
# attempt_num/require_num/file_name/sample_dir 赋模块全局变量，正是 Opt_Sampling
# 内部自由引用能工作的前提。没有命令行参数解析或随机种子/时间统计。
if __name__ == '__main__':
	# 固定预算：总尝试 30000 次，目标成功收集 10000 个；此全局 attempt_num 被
	# Sampling 循环使用（self.attempt_num 仅同值保存并在失败信息中使用）。不保证一定
	# 能在预算内凑满，失败只会打印 Sorry。
	attempt_num = 30000     # 50000
	# 固定目标成功数 10000；不是尝试数，接受数达到它即停。越高的目标/尝试比越可能
	# 因约束与去重导致采样失败；原代码保留意图数值，不在注释中调整。
	require_num = 10000       #5000
	# 固定输出文件名（模块全局）：Sampling() 用自由变量 file_name 与 self.sample_dir
	# 拼接；不能仅通过构造函数修改此外部文件名。会被写到 ./Samples/opt_10000.json
	#（如用了不同全局 sample_dir 则写到 self.sample_dir/该文件名）。
	file_name = 'opt_10000.json'
	# 输出目录对象 ./Samples 也是模块全局，用于成功分支的存在检查/mkdir；self.sample_dir
	# 接收同一对象。目录仅在成功时创建（与 Sampling.py 入口总是在运行前创建不同）。
	sample_dir = pathlib.Path('./Samples')
	# 实例化：传入全局 sample_dir 与两个预算；此时不读磁盘/不采样/不创建目录。
	opt_samp = Opt_Sampling(sample_dir=sample_dir, require_num=require_num, attempt_num=attempt_num)
	# 开始采样：依靠模块全局 attempt_num、sample_dir、file_name（见上）；成功后写
	# ./Samples/opt_10000.json，随后脚本自然结束，无返回值/无总结计时/无错误捕获。
	opt_samp.Sampling()
