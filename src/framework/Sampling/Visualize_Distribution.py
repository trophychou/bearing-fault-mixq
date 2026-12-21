# -*- coding: utf-8 -*-
# ============================================================================
# 文件：Sampling/Visualize_Distribution.py
# 作用：读取优化算子样本 JSON，将 Packing、DW、LUT、Latency、并行因子乘积
#       （PF）以及用户选定 Config 属性绘制成 2x3 的直方图，以便观察分布。
# 流程位置：Sampling 工具链的最后一步/离线分析；依赖同目录 Sampling.py 的
#       attr_names 作为 -a 可选属性，不影响生成、综合或验证流程。
# 主要输入：命令行 -f/--file_name 指定样本 JSON；-a/--attr 指定 Config 属性；
#       -n/--num 指定最多读取的样本数（默认 -1 表示全部）。
# 主要输出：仅调用 plt.show() 显示图，不保存 PNG/CSV 或修改输入文件；同时打印
#       “Collect {len(attr_stat)} samples!”。
# 主要依赖：numpy、pandas（原始导入但未直接使用）、matplotlib.pyplot、seaborn、
#       Sampling.attr_names；字体固定指向 Windows 的 simhei.ttf。
# 注意事项：
#   1. 原实现使用旧版 seaborn.distplot（新版 seaborn 可能已移除，会 AttributeError）；
#      若复现环境需固定旧版或做兼容处理，但本次注释不更改调用。
#   2. -a 若不在 Config 中就跳过对应值，attr_stat 可能少于总样本数；部分分布图
#      使用其它长度更长的列表，标题样本数与横轴样本集合不一定一致。
#   3. seaborn.set 会改变全局样式；plt.rcParams 等也是全局状态。绘图依赖 GUI/
#      后端和 Windows 中文字体路径，在无显示环境或缺少 simhei.ttf 时可能失败。
#   4. -n 负值表示不限；超过样本总数时自然遍历完，不报错/不补齐。
#   5. 本文件顶层脚本使用 Tab 缩进风格，注释前缀保留原 Tab，仅添加注释与字符串。
# ============================================================================
# 导入绘图/数值依赖；choice、sample、pathlib、math、Opt_Sampling 等在当前脚本中
# 未使用，保留以兼容原环境。seaborn.distplot 是旧版 API，见文件头注意事项。
from random import choice, sample
import json
import pathlib
import math
import numpy as np
import argparse
from Sampling import attr_names, Opt_Sampling

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 顶层入口：解析参数、加载样本、收集统计列表，再绘制 2x3 面板；原文件全程 Tab 缩进。
if __name__ == '__main__':
	# -f 样本 JSON 路径；-a 目标属性必须属于 Sampling.attr_names；-n 先作为字符串接收，
	# 后面 int(opt.num) 转换，默认 '-1' 表示全部样本。
	parser = argparse.ArgumentParser()
	parser.add_argument('-f', '--file_name', help='file name of operator samples')
	parser.add_argument('-a', '--attr', help='attributes', choices=attr_names)
	parser.add_argument('-n', '--num', help='number of samples', default=-1)
	opt = parser.parse_args()

	# 属性名转成字符串作为 Config 键；若未提供 -a 则得到 'None'，通常无匹配值。
	attr_key = str(opt.attr)

	# 读取样本 JSON（未显式指定 encoding）；字典项顺序就是遍历/截取的顺序。
	with open(opt.file_name, 'r') as fdict:
	    opt_dicts = json.load(fdict)
	    # 大 JSON 整体载入内存；此处不关闭文件句柄问题由 with 保证。

	# num 转整数：>=0 时最多读取前 num 个；<0 时不限制，完整遍历所有样本。
	num = int(opt.num)
	
	# 每个列表分别收集六个子图的数据：Packing 是否 FP、DW/LUT 标志、延迟（ns）、
	# 并行因子乘积和选定属性值；任何样本缺 Type/Config 键都会在此抛异常。
	Packing_stat = []
	DW_stat = []
	LUT_stat = []
	lat_stat = []
	attr_stat = []
	para_factor = []
	for idx, (k, opt) in enumerate(opt_dicts.items()):
		# 达到 num 上限即停止遍历；num 大于实际样本数时自然结束，不报错。
		if num >= 0 and idx >= num:
			break
		# Packing=='FP' 被转换为 bool，直方图统计 True/False 两类频数；原文件未把其它
		# Packing 值（如 KP）单独展开，只区分是否 FP。DW/LUT 按原值（bool）加入。
		packing_bool = opt['Type']['Packing'] == 'FP'
		Packing_stat.append(packing_bool)
		DW_stat.append(opt['Type']['DW'])
		LUT_stat.append(opt['Type']['LUT'])
		lat_stat.append(opt['Type']['Latency'])
		# 并行因子乘积 PF = w_sep * a_sep * simd * pe * kpf（各维并行度相乘）；
		# 只读取这些 Config 键，若样本缺少键会 KeyError；数值越大代表并行规模越高。
		para_factor.append(opt['Config']['w_sep'] * opt['Config']['a_sep'] * opt['Config']['simd'] * opt['Config']['pe'] * opt['Config']['kpf'])
		# Python 字典键匹配：attr_key 为 str，Config 的原始键通常也是 str；仅当样本拥有
		# 所选属性时才追加，因此 attr_stat 长度可能小于样本总数。
		if attr_key in opt['Config'].keys():
			attr_stat.append(opt['Config'][attr_key])

	# 打印实际收集到的选定属性值数量；该数量可能只反映有该属性的样本数，而不是总样本。
	print(f'Collect {len(attr_stat)} samples!')

	# 切换到 seaborn 默认主题；使用 SimHei 字体以便中文显示并修正负号字形。
	sns.set()                                   #设置seaborn默认格式
	from matplotlib.font_manager import FontProperties   #显示中文，并指定字体
	myfont=FontProperties(fname=r'C:/Windows/Fonts/simhei.ttf',size=14)
	sns.set(font=myfont.get_name())
	plt.rcParams['axes.unicode_minus']=False      #显示负号
	
	# 统一画布 16x12 英寸，分成 2 行 3 列六个子图；按从左到右、从上到下顺序填充。
	plt.rcParams['figure.figsize'] = (16, 12)    #设定图片大小
	f = plt.figure()                            #确定画布

	# 子图1：Packing 布尔分布；kde=False 只画频数直方图，不画核密度估计曲线。
	f.add_subplot(2,3,1)
	sns.distplot(Packing_stat, kde=False)                 #绘制频数直方图
	plt.ylabel("Number of Samples", fontsize=16)
	plt.xticks(fontsize=16)                    #设置x轴刻度值的字体大小
	plt.yticks(fontsize=16)                   #设置y轴刻度值的字体大小
	plt.title(f'Packing stat, {len(Packing_stat)} samples', fontsize=20)             #设置子图标题

	# 子图2：DW 标志频数；标题样本数取 len(DW_stat)，与相同遍历次数应一致。
	f.add_subplot(2,3,2)
	sns.distplot(DW_stat, kde=False)                 #绘制频数直方图
	plt.ylabel("Number of Samples", fontsize=16)
	plt.xticks(fontsize=16)                    #设置x轴刻度值的字体大小
	plt.yticks(fontsize=16)                   #设置y轴刻度值的字体大小
	plt.title(f'DW stat, {len(DW_stat)} samples', fontsize=20)             #设置子图标题

	# 子图3：LUT 标志频数；同样使用布尔两类计数。
	f.add_subplot(2,3,3)
	sns.distplot(LUT_stat, kde=False)                 #绘制频数直方图
	plt.ylabel("Number of Samples", fontsize=16)
	plt.xticks(fontsize=16)                    #设置x轴刻度值的字体大小
	plt.yticks(fontsize=16)                   #设置y轴刻度值的字体大小
	plt.title(f'LUT stat, {len(LUT_stat)} samples', fontsize=20)             #设置子图标题

	# 子图4：延迟 latency（单位按样本 Type['Latency'] 保留，通常为 ns）的频数分布。
	f.add_subplot(2,3,4)
	sns.distplot(lat_stat, kde=False)                 #绘制频数直方图
	plt.ylabel("Number of Samples", fontsize=16)
	plt.xticks(fontsize=16)                    #设置x轴刻度值的字体大小
	plt.yticks(fontsize=16)                   #设置y轴刻度值的字体大小
	plt.title(f'Latency stat, {len(lat_stat)} samples', fontsize=20)             #设置子图标题

	# 子图5：并行因子乘积 PF 的频数；数值范围较大，分箱由 seaborn 自动决定。
	f.add_subplot(2,3,5)
	sns.distplot(para_factor, kde=False)                 #绘制频数直方图
	plt.ylabel("para_factor", fontsize=16)
	plt.xticks(fontsize=16)                    #设置x轴刻度值的字体大小
	plt.yticks(fontsize=16)                   #设置y轴刻度值的字体大小
	plt.title(f'PF stat, {len(para_factor)} samples', fontsize=20)             #设置子图标题

	# 子图6：-a 选定属性的频数；若该属性不存在，attr_stat 为空可能使绘图报错，
	# 标题显示的样本数是 attr_stat 实际长度而非样本总数。
	f.add_subplot(2,3,6)
	sns.distplot(attr_stat, kde=False)                 #绘制频数直方图
	plt.ylabel("Number of Samples", fontsize=16)
	plt.xticks(fontsize=16)                    #设置x轴刻度值的字体大小
	plt.yticks(fontsize=16)                   #设置y轴刻度值的字体大小
	plt.title(f'{attr_key} stat, {len(attr_stat)} samples', fontsize=20)             #设置子图标题

	# 交互式显示全部子图；原脚本不调用 savefig，因此没有图片文件输出。
	plt.show()
