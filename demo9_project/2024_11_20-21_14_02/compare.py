import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from collections import Counter
import umap
from matplotlib.colors import BoundaryNorm
import matplotlib.colors as mcolors

# 打开 HDF5 文件并读取 syllable_data 和 latent_state
with h5py.File(r'D:\data\keypoint-moseq\demo1_project\2024_12_03-13_33_19\results.h5', 'r') as file:
    recording_name = 'freedom60.csv'  # 假设是该记录
    syllable_data = file[f'{recording_name}/syllable'][:]
    latent_state = file[f'{recording_name}/latent_state'][:]

    # 筛选出出现次数大于等于 50 的标签
    syllable_counts = Counter(syllable_data)

    valid_syllable_labels = {label for label, count in syllable_counts.items() if count >= 140}

    # 过滤 syllable_data 和 latent_state，保留有效标签对应的样本
    filtered_indices = np.isin(syllable_data, list(valid_syllable_labels))  # 找到有效标签的索引
    syllable_data = syllable_data[filtered_indices]  # 筛选出有效的 syllable 数据
    latent_state = latent_state[filtered_indices]  # 筛选出对应的 latent_state 数据

# 使用 UMAP 将 latent_state 数据降到二维
# umap_model = umap.UMAP(n_components=2, n_neighbors=50, min_dist=0.2, metric='euclidean', random_state=42)
# latent_state_2d_umap = umap_model.fit_transform(latent_state)  # 降维到二维

# 使用 DBSCAN 进行聚类
dbscan = DBSCAN(eps=0.5, min_samples=5)  # 可以调整 eps 和 min_samples 参数
dbscan_labels = dbscan.fit_predict(latent_state_2d_umap)

# 可视化 DBSCAN 聚类后的结果
plt.figure(figsize=(20, 12))
colors = [
    "#1f77b4", "#ff7f0e", "#FFFF00", "#d62728", "#FF1493", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#9b59b6", "#98c9e2",
    "#ff6f61", "#f39c12", "#8fcb85", "#f8d3e1", "#5b8f5d", "#f7be00",
    "#e2b9f7", "#00FFFF"
]
cmap = mcolors.ListedColormap(colors)

# 在 scatter 中使用 dbscan_labels 来着色，-1 表示噪声点
scatter = plt.scatter(latent_state_2d_umap[:, 0], latent_state_2d_umap[:, 1], c=dbscan_labels, cmap=cmap, alpha=1, s=2)

# 设置颜色条的范围
vmin, vmax = np.min(dbscan_labels), np.max(dbscan_labels)

# 使用 BoundaryNorm 自动调整颜色条的分布
boundaries = np.linspace(vmin, vmax, len(np.unique(dbscan_labels)) + 1)  # 生成聚类数目的区间
norm = BoundaryNorm(boundaries, len(np.unique(dbscan_labels)))

# 创建 colorbar，并设置其范围和刻度
cbar = plt.colorbar(scatter, boundaries=boundaries, cmap="tab20", norm=norm)

# 设置 colorbar 刻度位置
cbar.set_ticks(np.linspace(vmin, vmax, len(np.unique(dbscan_labels))))  # 设置刻度位置
tick_labels = [f'Cluster {i}' if i != -1 else 'Noise' for i in np.unique(dbscan_labels)]
cbar.set_ticklabels(tick_labels)  # 设置刻度线的标签

plt.title('2D UMAP of Latent State with DBSCAN Clusters', fontsize=16)
plt.xlabel('UMAP Dimension 1')
plt.ylabel('UMAP Dimension 2')

plt.show()
