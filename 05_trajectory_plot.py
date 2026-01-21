# 05_trajectory_plot_clinical_simple_legend.py —— 临床版 Figure 3（移除图外阈值线图例）
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import sem

# 读取您导出的SOFA每小时数据（路径已更新为您的实际文件）
sofa_path = r'C:\Users\Edward\Desktop\mod_trajectories\data\sofa_hourly_72h.csv'
sofa_hourly = pd.read_csv(sofa_path)

# 读取聚类结果
cluster_path = r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\clustered_cohort.csv'
cluster = pd.read_csv(cluster_path)

# 合并
df = sofa_hourly.merge(cluster[['stay_id', 'cluster']], on='stay_id', how='inner')

print(f"合并后唯一stay数: {df['stay_id'].nunique()} (应为30950)")
print(f"总行数: {len(df)} (应为2259350)")

# 6个标准SOFA组分
sofa_features = ['respiration', 'coagulation', 'liver', 'cardiovascular', 'cns', 'renal']
feature_labels = ['Respiratory', 'Coagulation', 'Hepatic', 'Cardiovascular', 'CNS', 'Renal']

plt.figure(figsize=(15, 10))
for i, feat in enumerate(sofa_features, 1):
    ax = plt.subplot(2, 3, i)
    
    max_val = 0
    for c in sorted(df['cluster'].unique()):
        sub = df[df['cluster'] == c]
        mean = sub.groupby('hours_in_icu')[feat].mean()
        count = sub.groupby('hours_in_icu')[feat].count()
        ci = 1.96 * sub.groupby('hours_in_icu')[feat].std() / np.sqrt(count)
        n_patients = sub['stay_id'].nunique()
        ax.plot(mean.index, mean, label=f'Cluster {int(c)} (n={n_patients})', linewidth=2.5)
        ax.fill_between(mean.index, mean - ci, mean + ci, alpha=0.2)
        
        current_max = mean.max() + ci.max() + 0.5
        if current_max > max_val:
            max_val = current_max
    
    # 动态Y轴 + 上限固定3（突出低值区）
    upper_limit = min(3.0, max_val + 0.2)  # +0.2 留一点缓冲
    ax.set_ylim(0, upper_limit)
    
    ax.set_title(feature_labels[i-1], fontsize=14, fontweight='bold')
    ax.set_xlabel('Hours from ICU admission')
    ax.set_ylabel('SOFA component score (0–4)')
    
    # 阈值线 + 条件图例：只在阈值在图内时显示label
    if upper_limit >= 2:
        ax.axhline(y=2, color='red', linestyle='--', linewidth=1.5, label='Organ failure threshold (≥2)')
    else:
        ax.axhline(y=2, color='red', linestyle='--', linewidth=1.5)  # 画线但不加图例
    
    if upper_limit >= 3:
        ax.axhline(y=3, color='darkred', linestyle='--', linewidth=1.5, label='Severe failure threshold (≥3)')
    else:
        ax.axhline(y=3, color='darkred', linestyle='--', linewidth=1.5)  # 画线但不加图例
    
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

plt.suptitle('Mean organ dysfunction trajectories (first 72 hours) for the three VAE-derived subphenotypes.\nShaded areas represent 95% confidence intervals.', 
             fontsize=16, y=0.98, fontweight='bold')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])

output = r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\Figure_3_SOFA_trajectories_clinical_simple.pdf'
plt.savefig(output, dpi=600, bbox_inches='tight')
plt.show()
print(f"临床版 Figure 3（简单图例方案）已生成！保存路径：{output}")