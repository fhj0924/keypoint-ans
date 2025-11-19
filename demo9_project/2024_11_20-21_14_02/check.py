import h5py
from collections import Counter
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
# 打开 HDF5 文件
with h5py.File(r'D:\data\keypoint-moseq\demo1_project\2025_01_16-20_38_23\results.h5', 'r') as file:

    # 查看文件结构
    print("文件结构：")


    def print_structure(name, obj):
        """递归打印 HDF5 文件的结构"""
        print(f"{name}: {obj}")


    file.visititems(print_structure)

    # 获取 'recording_name1' 记录中的 'syllable' 数据
    recording_name = 'freedom60.csv'  # 假设是该记录
    syllable_data = file[f'{recording_name}/syllable']


    print("syllable 数据的形状:", syllable_data.shape)
    print("\nsyllable 数据:")
    print(syllable_data[:])  # 打印所有 syllable 标签

    latent_state = file[f'{recording_name}/latent_state']
    print("latent_state 数据的形状:", latent_state.shape)
    print("\nlatent_state 数据:")
    print(latent_state[:])  # 打印所有 syllable 标签



#     # 统计 syllable 数据中每个标签的出现次数
    syllable_counts = Counter(syllable_data)
    print(f"原始 syllable 标签统计: {syllable_counts}")
    # 获取前 15 个最常见的元素及其计数
    top_15 = syllable_counts.most_common(15)
    # keys = list(syllable_counts.keys())
    # values = list(syllable_counts.values())
    # # 绘制直方图
    # plt.bar(keys, values)
    #
    # # 添加标题和标签
    # plt.title("数据分布直方图")
    # plt.xlabel("类别")
    # plt.ylabel("频数")

    # # 显示图表
    # plt.show()

    # 打印前 15 个数据标签及其计数
    print(top_15)

    # 筛选出出现次数大于等于 10 的标签
    valid_syllable_labels = {label for label, count in syllable_counts.items() if count >= 0
                             }
    print(f"有效 syllable 标签: {valid_syllable_labels}")
    n_cluster = len(valid_syllable_labels)
    print(n_cluster)
    # 过滤 syllable_data 和 latent_state，保留有效标签对应的样本
    filtered_indices = np.isin(syllable_data, list(valid_syllable_labels))  # 找到有效标签的索引
    filtered_syllable_data = syllable_data[filtered_indices]  # 筛选出有效的 syllable 数据
    filtered_latent_state = latent_state[filtered_indices]  # 筛选出对应的 latent_state 数据

#
    # 检查筛选后的数据
    print(f"筛选后的 syllable 数据形状: {filtered_syllable_data.shape}")

    print(f"筛选后的 latent_state 数据形状: {filtered_latent_state.shape}")
#
#     # 打印 syllable 数据内容
#
#     # with open('syllable_data.txt', 'w') as f:
#     #     # 每次处理 10 个数据
#     #     for i in range(0, len(syllable_data), 10):
#     #         # 提取当前的 10 个数据
#     #         line_data = syllable_data[i:i+10]
#     #         # 将当前 10 个数据写入一行（用空格或逗号分隔）
#     #         f.write(' '.join(map(str, line_data)) + '\n')  # 用空格分隔
#     #
#     # print("数据已成功写入 'syllable_data.txt' 文件，每行 10 个数据。")
#
#     # 可视化筛选后的 syllable 标签分布


