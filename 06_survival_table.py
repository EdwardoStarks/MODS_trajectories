# ============================================================
# Figure 4: Kaplan–Meier survival with correct median 95% CI
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter


# ============================================================
# Utility: Brookmeyer–Crowley CI for median survival time
# ============================================================
def median_ci_from_kmf(kmf):
    """
    Brookmeyer–Crowley method for median survival time CI
    Returns ordered (lower, upper) in days
    """
    ci = kmf.confidence_interval_

    if ci is None or ci.empty:
        return np.nan, np.nan

    try:
        t1 = ci.iloc[:, 1][ci.iloc[:, 1] <= 0.5].index.min()
    except Exception:
        t1 = np.nan

    try:
        t2 = ci.iloc[:, 0][ci.iloc[:, 0] <= 0.5].index.min()
    except Exception:
        t2 = np.nan

    # 强制顺序：CI_lower <= CI_upper
    if np.isfinite(t1) and np.isfinite(t2):
        lower, upper = sorted([t1, t2])
    else:
        lower, upper = t1, t2

    return lower, upper


# ============================================================
# 1. Load and prepare data
# ============================================================
cluster = pd.read_csv(
    r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\clustered_cohort.csv'
)[['stay_id', 'cluster']]

base = pd.read_csv(
    r'C:\Users\Edward\Desktop\mod_trajectories\data\patients_baseline_extended.csv'
)

df = cluster.merge(
    base[['stay_id', 'hospital_los_days', 'hospital_expire_flag']],
    on='stay_id',
    how='inner'
)

df['duration'] = df['hospital_los_days']
df['event'] = df['hospital_expire_flag']


# ============================================================
# 2. Plot settings
# ============================================================
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
cluster_labels = ['Cluster 0', 'Cluster 1', 'Cluster 2']

plt.figure(figsize=(10, 8.5))
ax = plt.subplot(111)

kmf_list = []
medians = []
ci_low = []
ci_high = []


# ============================================================
# 3. Kaplan–Meier fitting + correct median CI
# ============================================================
for i, c in enumerate(sorted(df['cluster'].unique())):
    sub = df[df['cluster'] == c]
    n_patients = len(sub)

    kmf = KaplanMeierFitter()
    kmf.fit(
        durations=sub['duration'],
        event_observed=sub['event'],
        label=f'{cluster_labels[c]} (n={n_patients})'
    )

    kmf.plot_survival_function(
        ax=ax,
        color=colors[i],
        linewidth=2.5
    )

    kmf_list.append(kmf)

    # Median survival time
    median = kmf.median_survival_time_
    medians.append(median if np.isfinite(median) else 'NR')

    # 95% CI for median survival time (days)
    if np.isfinite(median):
        low, high = median_ci_from_kmf(kmf)
        ci_low.append(low)
        ci_high.append(high)
    else:
        ci_low.append(np.nan)
        ci_high.append(np.nan)


# ============================================================
# 4. Risk table
# ============================================================
times = np.arange(0, 29, 7)
risk_table = pd.DataFrame(index=times, columns=cluster_labels)

for i, kmf in enumerate(kmf_list):
    event_table = kmf.event_table
    for t in times:
        closest_idx = np.argmin(np.abs(event_table.index - t))
        closest_time = event_table.index[closest_idx]
        risk_table.at[t, cluster_labels[i]] = event_table.loc[
            closest_time, 'at_risk'
        ]

ax2 = ax.inset_axes([0, -0.32, 1, 0.14])
ax2.axis('off')

table = ax2.table(
    cellText=risk_table.round(0).astype(int).values,
    colLabels=risk_table.columns,
    rowLabels=[f'{t:d}' for t in times],
    loc='center',
    cellLoc='center',
    colWidths=[0.2] * 3
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.3)


# ============================================================
# 5. Median survival annotation
# ============================================================
y_positions = [0.92, 0.85, 0.78]

for i, median in enumerate(medians):
    x_pos = 28.1
    y_pos = y_positions[i]

    if median != 'NR' and np.isfinite(median):
        text = (
            f'{median:.1f} '
            f'(95% CI: {ci_low[i]:.2f}–{ci_high[i]:.2f})'
        )
    else:
        text = 'NR'

    ax.text(
        x_pos,
        y_pos,
        text,
        color=colors[i],
        fontsize=9,
        ha='left',
        va='center',
        fontweight='bold'
    )


# ============================================================
# 6. Figure formatting
# ============================================================
ax.set_title(
    '28-day Hospital Survival by Subphenotype',
    fontsize=16,
    fontweight='bold'
)
ax.set_xlabel('Days from ICU admission')
ax.set_ylabel('Survival probability')

ax.set_xlim(0, 28)
ax.set_ylim(0, 1.05)
ax.grid(alpha=0.3)

plt.subplots_adjust(
    bottom=0.38,
    top=0.92,
    left=0.12,
    right=0.88
)


# ============================================================
# 7. Save figure
# ============================================================
output = (
    r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final'
    r'\Figure_4_survival_clinical_FINAL.pdf'
)

plt.savefig(output, dpi=600, bbox_inches='tight')
plt.show()

print(f'✅ Figure 4 generated successfully: {output}')


# ============================================================
# 8. Export median survival table
# ============================================================
median_df = pd.DataFrame({
    'Cluster': cluster_labels,
    'Median Survival (days)': medians,
    '95% CI Lower (days)': ci_low,
    '95% CI Upper (days)': ci_high
})

median_df.to_csv(
    r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\median_survival.csv',
    index=False
)

print('📄 Median survival times with 95% CI saved.')
