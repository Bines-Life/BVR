"""匿名说话人聚类用到的配置常量喵。"""

# 上层对外暴露的说话人数判定模式；`threshold` 走阈值策略，`adaptive` 走自适应。
SPEAKER_COUNT_MODES = ("adaptive", "threshold")
# 聚类内部的人数选择模式：`silhouette` 用轮廓系数，`spectral` 看拉普拉斯特征间隙。
CLUSTERING_COUNT_MODES = ("silhouette", "spectral")
# 样本数不超过这个值才走带约束的凝聚层次聚类，否则退回带约束的 k-means 近似喵。
CONSTRAINED_AGGLOMERATIVE_MAX_SAMPLES = 300
# 样本太少时均值方向不稳定，去公共均值反而会扭曲几何关系，达到这个数量才启用喵。
MIN_CENTERING_SAMPLES = 8
# 平均向量的模长超过各向同性随机向量期望的这么多倍，才认为存在值得去除的公共方向喵。
MIN_CENTERING_COMMON_RATIO = 2.5
# 中心化重划必须在中心化空间里带来足够的轮廓分提升才替换原划分，避免把内容变化误判成新说话人喵。
MIN_CENTERING_SILHOUETTE_GAIN = 0.03
# 谱模式下，较少人数若想翻盘，silhouette 必须比当前最优高出这个余量。
SPECTRAL_LOWER_COUNT_OVERRIDE_MARGIN = 0.12
