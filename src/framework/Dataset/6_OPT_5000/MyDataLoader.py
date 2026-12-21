# -*- coding: utf-8 -*-
# =============================================================================
# 文件：Dataset/6_OPT_5000/MyDataLoader.py
# 作用：读取 OPT/HLS 综合结果 JSON，筛选指定算子类型，提取配置特征与硬件标签。
# 流程位置：位于 Dataset/6_OPT_5000 数据准备层，是 BayesianRidge.py 的直接上游。
# 主要输入：JSON 字典(每个算子含 Type、Config、Syn_Res)；Packing/LUT/DW 过滤条件；
#           test_size；Include_II_violation 是否保留 PipelineII 不为 1 的样本。
# 主要输出：X_train、Y_train、X_test、Y_test；Y 的 5 列依次是 DSP、LUT、BRAM、
#           时钟周期(AchievedClockPeriod)与是否满足 II 的布尔标记。
# 依赖：numpy、sklearn.model_selection.train_test_split；JSON 由 json 模块读取。
# 注意：attr_names 已移除 in_pe；只有 JSON 中实际出现的字段才进入特征向量。
#       默认只保留 PipelineII==1 且 Syn_Res 非空的样本；划分固定随机种子 42。
# =============================================================================
import os
import json
import numpy as np
import math
from sklearn.model_selection import train_test_split

# 特征字段的固定顺序：卷积核/输入形状、通道、池化、位宽、打包参数、并行因子与标志。
# 注意这里的 in_pe 已被移除；pack_flag 位于末尾，是否出现由 Config 字典决定。
attr_names = ['k', 'icol', 'irow', 'ich', 'och', 'max_pool', 'abit', 'wbit', 'obit', 'kp',
             'np', 'gb', 'w_sep', 'a_sep', 'simd', 'pe', 'actp', 'kpf', 'lshift', 'incbit',
             'biasbit', 'pack_flag']   # removed in_pe

def MAE(y_pred, y):
    """计算预测值与真实值之间的平均绝对误差（MAE）。

    参数：
        y_pred: 回归预测数组；可带 (N, 1) 这样的多余维度。
        y: 真实值数组；元素总数应与 ``y_pred`` 相同。

    返回：
        float: 两者各自展平后，逐元素绝对差的算术平均值。

    关键步骤：
        1. 两边都调用 ``reshape(-1)``，避免 (N, 1) 与 (N,) 广播成 N×N。
        2. 用 ``np.abs`` 得到非负误差，再用 ``np.average`` 对全部元素求均值。
        3. 该值只用于评估，不参与训练，且对所有指标使用同一量纲无关的误差定义。
    """
    # 两路都展平为一维后再相减，这样标签列即使保留 (N, 1) 形状也不会触发外积广播。
    abs_diff = np.abs(y_pred.reshape(-1) - y.reshape(-1))
    avg_diff = np.average(abs_diff)

    return avg_diff

def get_features(opt_config, exp_latency):
    """把一个 OPT 配置字典转换成按固定字段顺序排列的数值特征。

    参数：
        opt_config: JSON 中 ``Config`` 字典，包含卷积形状、位宽、并行度等配置。
        exp_latency: 该配置对应的目标时钟周期（来自 ``Type.Latency``），转成 float。
    返回：
        list[float]: 已出现属性的数值列表，末尾追加延迟和并行因子混合特征。

    关键步骤：
        1. 按 ``attr_names`` 顺序遍历，仅收录配置字典中确实存在的键。
        2. 追加预期延迟，使模型显式看到目标时钟约束。
        3. 计算 ``w_sep * a_sep * simd * pe * kpf``，再加上 ``actp`` 得到组合特征；
           该组合把乘法型并行规模压缩为一个标量，是否使用仍交给树模型学习。
        4. 所有元素统一 ``float``，避免整数/NumPy 类型影响后续数组拼接。
    """
    features_list = []
    # 按固定字段顺序取值；缺失字段直接跳过，因此不同配置的特征宽度可能不一致，
    # 但同一份 JSON 的字段约定应保持一致，拼接成 ndarray 时才不会报错。
    for attr in attr_names:
        if attr in opt_config.keys():
            features_list.append(opt_config[attr])

    # 把目标时钟约束也作为特征；下游 np.array 会把它与配置属性拼在同一行。
    features_list.append(exp_latency)
    para_factors = opt_config['w_sep'] * opt_config['a_sep'] * opt_config['simd'] * opt_config['pe'] * opt_config['kpf']
    actp = opt_config['actp']
    features_list.append(para_factors + actp)

    # NumPy 整数与普通整数混用时 np.array 可能得到 object dtype；统一转 float 可避免。
    float_features = list(map(float, features_list))

    return float_features


def load_dataset(dataset_path, Packing, LUT, DW, Include_II_violation=False):
    """从 JSON 中加载样本，并抽取特征、四类资源标签与 II 合法标记。

    参数：
        dataset_path: 综合结果 JSON 路径，经 ``os.path.normpath`` 规范化的字符串。
        Packing: 目标打包方式，只保留 ``Type.Packing`` 完全相等的样本（FP 或 KP）。
        LUT: 目标 LUT 开关，按布尔值严格匹配。
        DW: 目标深度可分离卷积开关，按布尔值严格匹配。
        Include_II_violation: True 时保留任意 PipelineII；False 时仅保留 II==1。
    返回：
        tuple: ``(features, R_DSP, R_LUT, R_BRM, T_WNS, II_flag)``，后五项均为
        形如 ``[[value], ...]`` 的列表，便于最后按列拼接成二维数组。

    关键步骤：
        1. 读取整个 JSON；每一项的 ``Syn_Res`` 可能为 None，必须先判空。
        2. 按类型与 II 过滤；特征取自 ``Config`` 并附上 ``Type.Latency``。
        3. 提取资源的 DSP/LUT/BRAM 与时钟周期、II 标记，保持各列表一一对应。
        4. 若某条样本的 II 不为 1 但仍被保留，仅打印历史调试字符 ``eeee``。
    """
    features = []
    R_DSP = []
    R_LUT = []
    R_BRM = []
    T_WNS = []
    II_flag = []

    # 文件以 UTF-8 文本读取；JSON 顶层应是“样本名 -> 样本字典”的映射。
    with open(os.path.normpath(dataset_path), 'r') as file:
        opt_dicts = json.load(file)

    for (opt_name, opt_val) in opt_dicts.items():
        # 三项 Type 标志共同确定算子流水线/打包的类别；不匹配的样本完全不进入数据集。
        if (opt_val['Type']['Packing'] == Packing) and (opt_val['Type']['LUT'] == LUT) and (opt_val['Type']['DW'] == DW):
            # Syn_Res 为空表示综合尚未完成；默认还要求 II==1，避免时序违反样本污染回归目标。
            if (opt_val['Syn_Res'] != None) and (Include_II_violation or int(opt_val['Syn_Res']['timing']['PipelineII']) == 1):
                # 每加入一个特征就同步追加五项标签，保证所有列表下标一致。
                features.append(get_features(opt_val['Config'], float(opt_val['Type']['Latency'])))
                # 资源值保持为单元素列表，后续按列拼接；保留原 JSON 中的数值类型。
                R_DSP.append([opt_val['Syn_Res']['resources']['DSP']])
                R_LUT.append([opt_val['Syn_Res']['resources']['LUT']])
                R_BRM.append([opt_val['Syn_Res']['resources']['BRAM']])
                T_WNS.append([opt_val['Syn_Res']['timing']['AchievedClockPeriod']])
                II_flag.append([int(opt_val['Syn_Res']['timing']['PipelineII']) == 1])
                # Include_II_violation=True 时会走到这里；eeee 是原脚本遗留的调试标记，保留不改。
                if not (int(opt_val['Syn_Res']['timing']['PipelineII']) == 1):
                    print('eeee')
                
                # # debug: check abnormal data   
                # est_dsp = get_features(opt_val['Config'])[-1]
                # act_dsp = int(opt_val['Syn_Res']['resources']['DSP'])    
                # if ((act_dsp / est_dsp) < 0.9) and (est_dsp >= 45):
                #     continue
                #     gb = opt_val['Config']['gb']
                #     kp = opt_val['Config']['kp']
                #     np = opt_val['Config']['np']
                #     cascade = opt_val['Config']['simd'] * opt_val['Config']['kpf']
                #     pe = opt_val['Config']['pe']
                #     flag = (2 ** gb) < min(kp, np)

                #     if True:
                #         ratio = round((act_dsp / est_dsp) * 1000) / 1000.0

                #         abit = opt_val['Config']['abit']
                #         wbit = opt_val['Config']['wbit']
                #         prod_bit = abit + wbit + gb
                #         wp_len = prod_bit * (kp - 1) + wbit + 1
                #         ap_len = prod_bit * (np - 1) + abit
                #         min_plen = min(ap_len, wp_len)

                #         print(f'Opt: {opt_name}, Est DSP: {est_dsp}, DSP: {act_dsp}, flag: {flag}, min Plen: {min_plen}, ratio: {ratio}')
                #         count += 1
            
                # features.append(get_features(opt_val['Config']))
                # R_DSP.append([opt_val['Syn_Res']['resources']['DSP']])
                # R_LUT.append([opt_val['Syn_Res']['resources']['LUT']])
                # R_BRM.append([opt_val['Syn_Res']['resources']['BRAM']])
                # T_WNS.append([opt_val['Syn_Res']['timing']['AchievedClockPeriod']])
                # II_flag.append([int(opt_val['Syn_Res']['timing']['PipelineII']) == 1])

    # 返回顺序固定；调用方 HLS_Dataloader 依赖这六项一一对应。
    return features, R_DSP, R_LUT, R_BRM, T_WNS, II_flag

class HLS_Dataloader:
    """OPT 样本的 NumPy 数据集封装：向量化、拼标签并划分训练/测试集。

    字段：
        samp_num: 通过过滤的样本数。
        X_train/X_test: 特征矩阵；Y_train/Y_test: 五行标签组成的矩阵。
        Y 的列顺序固定为 DSP、LUT、BRAM、AchievedClockPeriod、II_ok。

    该封装不负责标准化或特征选择，仅提供可重复的固定划分结果。
    """
    def __init__(self, dataset_path, test_size, Packing, LUT, DW, Include_II_violation=False):
        """加载数据并构造训练集与测试集。

        参数：
            dataset_path: 综合结果 JSON 路径。
            test_size: 测试集占比，通常为 0.2。
            Packing/LUT/DW: 传给 ``load_dataset`` 的算子类型过滤条件。
            Include_II_violation: 是否保留不满足 PipelineII==1 的样本。

        关键步骤：
            1. 调用 ``load_dataset``，并记录过滤后的样本总数 ``samp_num``。
            2. 将特征与五类单列标签转为 ndarray；用 ``concatenate(axis=1)`` 拼成
               形状 (N, 5) 的 Y，保证列顺序与训练目标一一对应。
            3. 用固定 ``random_state=42`` 随机切分；返回结果保存在实例属性中。
        """
        # import dataset
        # 先完成筛选再统计样本数；后续某次切分失败或出现空数组由调用方负责判断。
        features, R_DSP, R_LUT, R_BRM, T_WNS, II_flag = load_dataset(dataset_path, Packing, LUT, DW, Include_II_violation)
        self.samp_num = len(features)
        
        # 将 Python 列表转成矩阵：X 形状 (N, 特征数)，每个标签列形状 (N, 1)。
        X = np.array(features)
        y_dsp = np.array(R_DSP)
        y_lut = np.array(R_LUT)
        y_brm = np.array(R_BRM)
        y_wns = np.array(T_WNS)
        y_IIf = np.array(II_flag)
        # 沿列方向拼成 (N, 5)：列 0=DSP、1=LUT、2=BRAM、3=时钟周期、4=II 合法标记。
        Y = np.concatenate((y_dsp, y_lut, y_brm, y_wns, y_IIf), axis=1)

        # 固定 random_state=42 使不同目标使用同一组训练/测试样本，便于结果复现与比较。
        self.X_train, self.X_test, self.Y_train, self.Y_test = train_test_split(X, Y, test_size=test_size, random_state=42)


    def get_datasets(self):
        """返回已构造好的四份数据集数组。

        返回：
            tuple: ``(X_train, Y_train, X_test, Y_test)``，顺序与训练脚本解包一致。
        """
        return self.X_train, self.Y_train, self.X_test, self.Y_test
