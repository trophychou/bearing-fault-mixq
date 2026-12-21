# -*- coding: utf-8 -*-
# =============================================================================
# 文件：Dataset/6_OPT_5000/BayesianRidge.py
# 作用：按算子类型筛选 OPT 样本，为 DSP、LUT、BRAM、时钟周期训练回归模型并落盘。
# 流程位置：Dataset/6_OPT_5000 的离线建模阶段；MyDataLoader 提供特征与标签，
#           本脚本产出供设计空间评估使用的 pickle 模型。
# 输入：--data-file 指向的合成结果 JSON；--packing 为 FP/KP；--LUT、--DW 为开关。
# 输出：当前工作目录下 {Packing}_{DW}_{LUT}/BRR_{DSP,LUT,BRAM,WNS}.pkl。
# 依赖：numpy、sklearn、xgboost、pickle；数据集依赖 MyDataLoader。
# 注意：虽沿用 BRR/贝叶斯岭回归命名，当前有效模型是 StandardScaler 与
#       XGBRegressor 的流水线；四个模型都只拟合训练集，并对预测值做非负截断。
#       输出目录和默认数据路径均相对当前工作目录，应从合适目录运行。
# =============================================================================
import argparse
from sklearn.linear_model import BayesianRidge
from sklearn.linear_model import LogisticRegression
from MyDataLoader import HLS_Dataloader, MAE
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
import pickle
import pathlib
from xgboost import XGBRegressor

# 测试集比例固定为 20%；实际随机划分由 MyDataLoader 中的 random_state=42 控制。
test_size = 0.2


if __name__ == '__main__':
	# 命令行只接收数据位置与算子大类开关，不在此处调整模型超参数。
	parser = argparse.ArgumentParser()
	parser.add_argument('-d', '--data-file', help='file name of operator samples')
	parser.add_argument('-p', '--packing', help='Packing methods for the operator', choices=['FP', 'KP'])
	parser.add_argument('--LUT', action='store_true')
	parser.add_argument('--DW', action='store_true')
	opt = parser.parse_args()
	dataset_path = opt.data_file
	Packing = opt.packing
	LUT = opt.LUT
	DW = opt.DW
	
	# HLS_Dataloader 负责过滤无效 II、构造特征并完成固定的训练/测试划分。
	HLS_Data = HLS_Dataloader(dataset_path, test_size, Packing, LUT, DW)
	X_train, Y_train, X_test, Y_test = HLS_Data.get_datasets()

	# 没有通过过滤条件的样本时，后续训练没有意义，因此立即报错而不是静默写模型。
	if HLS_Data.samp_num > 0:
		print(f'Found {HLS_Data.samp_num} samples in total (Packing: {Packing}, LUT: {LUT}, DW: {DW})!')
		# 目录名刻意编码 Packing、是否深度可分离卷积(DW)与是否使用 LUT 三种配置；
		# 该路径相对于进程的当前工作目录，而不是相对于脚本文件或数据文件。
		opt_path = pathlib.Path(f'./{Packing}_{DW}_{LUT}/')
		if not opt_path.is_dir():
			opt_path.mkdir()
	else:
		raise ValueError(f'Error! Found no samples (Packing: {Packing}, LUT: {LUT}, DW: {DW}).')

	# 标签列顺序与 MyDataLoader 的拼接顺序严格一致；这里的 WNS 名下列实际是
	# AchievedClockPeriod（目标时钟周期，越小越好），并不是时序违例差值。
	targets = ['DSP', 'LUT', 'BRAM', 'WNS']


	# 每个硬件指标单独训练一个回归器；idx 同时是 Y 的列下标和目标的语义索引。
	for idx, tar in enumerate(targets):
		# BRR = make_pipeline(StandardScaler(), BayesianRidge())
		# 原 BayesianRidge 方案仍保留在上一行注释中。此处真正拟合的是 XGBRegressor：
		# learning_rate/max_depth/subsample/reg_lambda/n_estimators 都是代码内固定超参数。
		# 管道先用训练特征拟合标准化器，再训练回归树，避免不同量纲特征造成尺度偏差。
		BRR = make_pipeline(StandardScaler(), XGBRegressor(learning_rate=0.1, max_depth=8, subsample=0.8, reg_lambda=8.0, n_estimators=200))
		BRR.fit(X_train, Y_train[:, idx])
	
		# 沿用 BRR_ 文件名是为了兼容下游加载逻辑；文件内容实际是完整 sklearn Pipeline。
		pkl_filename = opt_path / f"BRR_{tar}.pkl"
		with open(pkl_filename, 'wb') as file:
		    # 使用 pickle 序列化整个流水线，包含标准化参数与已训练的树模型。
		    pickle.dump(BRR, file)
	
		# Load from file
		# 立即回读是为了确认序列化文件可用，同时用回读模型执行测试集推理。
		with open(pkl_filename, 'rb') as file:
		    pickle_model = pickle.load(file)
		# y_hat = pickle_model.predict(X_test)
		# 资源数量与时钟周期不可能为负；将小于 0 的回归预测截断为 0.0，
		# 既符合物理边界，也避免 MAE 被极端负值放大。
		y_hat = np.maximum(pickle_model.predict(X_test), 0.0)
	
		# 测试集 MAE 是逐目标的诊断信息，不参与模型选择或额外调参。
		print(f"Test MAE: {MAE(y_hat, Y_test[:, idx])}, targets: {tar}")


	# 以下整段是已停用的 II 违约二分类实验（LogisticRegression），仅作为历史记录保留。
	# # II
	# HLS_Data = HLS_Dataloader(dataset_path, test_size, Packing, LUT, DW, True)
	# X_train, Y_train, X_test, Y_test = HLS_Data.get_datasets()
	# print(f'Found {HLS_Data.samp_num} samples in total (Packing: {Packing}, LUT: {LUT}, DW: {DW})!')

	# BRR = make_pipeline(StandardScaler(), LogisticRegression())
	# BRR.fit(X_train, Y_train[:, 4])
	
	# pkl_filename = opt_path / f"BRR_II.pkl"
	# with open(pkl_filename, 'wb') as file:
	#     pickle.dump(BRR, file)
	
	# # Load from file
	# with open(pkl_filename, 'rb') as file:
	#     pickle_model = pickle.load(file)
	
	# print(f"Test Acc: {pickle_model.score(X_test, Y_test[:, 4])}, targets: II")

