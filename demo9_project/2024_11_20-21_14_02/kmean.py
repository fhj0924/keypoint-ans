import h5py
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import DBSCAN
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from collections import Counter
import umap
from matplotlib.ticker import MaxNLocator
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import BoundaryNorm
import matplotlib.colors as mcolors
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler




# 打开 HDF5 文件并读取 syllable_data
with h5py.File(r'D:\data\keypoint-moseq\demo1_project\2025_01_16-20_38_23\results.h5', 'r') as file:

    recording_name = 'freedom60.csv'  # 假设是该记录
    syllable_data = file[f'{recording_name}/syllable'][:]
    latent_state = file[f'{recording_name}/latent_state'][:]

    # 筛选出出现次数大于等于 50 的标签
    syllable_counts = Counter(syllable_data)

    valid_syllable_labels = {label for label, count in syllable_counts.items() if count >= 0}
    # print(f"有效 syllable 标签: {valid_syllable_labels}")

    # 过滤 syllable_data 和 latent_state，保留有效标签对应的样本
    filtered_indices = np.isin(syllable_data, list(valid_syllable_labels))  # 找到有效标签的索引
    syllable_data = syllable_data[filtered_indices]  # 筛选出有效的 syllable 数据
    latent_state = latent_state[filtered_indices]  # 筛选出对应的 latent_state 数据


    n_cluster = len(valid_syllable_labels)
    n_cluster1 = 20


# 使用 UMAP 将 latent_state 数据降到二维
umap_model = umap.UMAP(n_components=2, n_neighbors=20, min_dist=0.1, metric='euclidean', random_state=42)
latent_state_2d_umap = umap_model.fit_transform(latent_state)  # 降维到二维



# # 数据标准化
# scaler = StandardScaler()
# latent_state_scaled = scaler.fit_transform(latent_state)

# # 然后再进行 t-SNE
# tsne = TSNE(n_components=2, perplexity=3, learning_rate=5, random_state=42)
# latent_state_2d_umap = tsne.fit_transform(latent_state)

# 可视化 UMAP 降维后的数据
plt.figure(figsize=(10, 6))
colors = [
    "#1f77b4", "#ff7f0e", "#FFFF00", "#d62728", "#FF1493", "#8c564b",
    "#e377c2", "#7f7f7f", "#bcbd22", "#17becf", "#9b59b6", "#98c9e2",
    "#ff6f61", "#00FFFF", "#8fcb85", "#f8d3e1", "#5b8f5d", "#f7be00",
    "#e2b9f7", "#f39c12"
]
cmap = mcolors.ListedColormap(colors)
scatter = plt.scatter(latent_state_2d_umap[:, 0], latent_state_2d_umap[:, 1], c=syllable_data, cmap='tab20', alpha=1, s=2)

# 设置颜色条的范围
vmin, vmax = np.min(syllable_data), np.max(syllable_data)

# 使用 BoundaryNorm 自动调整颜色条的分布
# 这里设定了颜色条的“区间”，比如将数据分为 n_cluster 个区间
boundaries = np.linspace(vmin, vmax, n_cluster1+1)  # 生成 n_cluster 个区间
norm = BoundaryNorm(boundaries, n_cluster1)

# 创建 colorbar，并设置其范围和刻度
cbar = plt.colorbar(scatter, boundaries=boundaries, cmap="tab20", norm=norm)

# 设置 colorbar 刻度位置（可以通过 MaxNLocator 控制刻度的分布）
cbar.set_ticks(np.linspace(vmin, vmax, n_cluster1))  # 设置刻度位置
tick_labels = [str(i) if i < n_cluster else "" for i in range(n_cluster1)]
cbar.set_ticklabels([f'Label {i}' for i in tick_labels])  # 设置刻度线的标签
# # 设置颜色条的标签为相应的类标签
# valid_syllable_labels = [f"Label {i}" for i in range(n_cluster)]
# cbar.set_ticklabels(valid_syllable_labels)

plt.title('2D UMAP of Latent State with Syllable Labels', fontsize=16)
plt.xlabel('UMAP Dimension 1')
plt.ylabel('UMAP Dimension 2')

# plt.gca().set_aspect("equal", "datalim")
# plt.colorbar(scatter)  # 显示颜色条
# plt.colorbar(boundaries=np.arange(n_cluster + 1) - 0.5).set_ticks(np.arange(n_cluster))
# cbar = plt.colorbar(scatter)
# # cbar.set_ticks(np.arange(len(valid_syllable_labels)))  # 设置刻度为有效音节标签的长度
# # 设置 colorbar 刻度
# tick_step = 4.5  # 调整为你希望的刻度间隔
# cbar.set_ticks(np.arange(0, n_cluster*tick_step, tick_step))  # 设置刻度位置，间隔为 tick_step
# cbar.set_ticklabels([f'Label {i}' for i in valid_syllable_labels])  # 将标签替换为 valid_syllable_labels 数组中的标签

plt.show()


