# 04_cluster_umap_kmeans.py  —— 终极无敌版（已修复 import）
import pandas as pd
import numpy as np
import umap.umap_ as umap          # ← 正确写法！
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

# 读取潜空间
latent_df = pd.read_pickle(r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\latent_space.pkl')
latent = np.stack(latent_df['latent'].values)

print(f"潜空间维度: {latent.shape}")

# UMAP
reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, n_components=2, random_state=42)
embedding = reducer.fit_transform(latent)

# 自动选最佳 k
scores = []
k_range = range(3, 10)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(embedding)
    score = silhouette_score(embedding, labels)
    scores.append(score)
    print(f"k={k}, 轮廓系数 = {score:.4f}")

best_k = k_range[np.argmax(scores)]
print(f"\n最佳聚类数: {best_k} (轮廓系数 = {max(scores):.4f})")

# 最终聚类
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(embedding)

latent_df['cluster'] = clusters
latent_df['umap1'] = embedding[:,0]
latent_df['umap2'] = embedding[:,1]

# 出图
plt.figure(figsize=(12, 9))
sns.scatterplot(data=latent_df, x='umap1', y='umap2', hue='cluster', 
                palette='deep', s=50, alpha=0.8, legend='full')
plt.title(f'UMAP Visualization of VAE Latent Space (KMeans k={best_k})', fontsize=18)
plt.legend(title='Cluster', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig(r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\Figure_2_UMAP.pdf', 
            dpi=600, bbox_inches='tight')
plt.show()

# 保存
latent_df.to_csv(r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\clustered_cohort.csv', index=False)
print(f"UMAP + KMeans 完成！共 {best_k} 个亚型")
print("Figure_2_UMAP.pdf 已保存！")