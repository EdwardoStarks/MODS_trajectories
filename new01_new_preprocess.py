# ---------- 从文件读取（保持你原来的路径） ----------
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os

os.makedirs(r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final', exist_ok=True)

print("正在读取核心轨迹表...")
traj = pd.read_csv(r'C:\Users\Edward\Desktop\mod_trajectories\data\mod_trajectories.csv')
print("正在读取基线表...")
base = pd.read_csv(r'C:\Users\Edward\Desktop\mod_trajectories\data\patients_baseline.csv')

# ---------- 预处理：时间与小时计算 ----------
# 解析时间（容错）
traj['hour_time'] = pd.to_datetime(traj['hour_time'], errors='coerce')
if traj['hour_time'].isna().any():
    print("警告：部分 hour_time 解析为 NaT，请检查原始时间格式。")

# 按 stay 计算入ICU起始时间并得到相对小时（四舍五入/向下取整都可，这里用向下取整）
traj['icu_start'] = traj.groupby('stay_id')['hour_time'].transform('min')
traj['hours_in_icu'] = ((traj['hour_time'] - traj['icu_start']).dt.total_seconds() / 3600.0)
# 将可能的浮点数化为整数小时（向下取整），并处理缺失
traj['hours_in_icu'] = traj['hours_in_icu'].fillna(-1).astype(int)
# ---------- 支持多个时间窗口（48h, 72h, 96h） ----------
time_windows = [48, 72, 96]  # 需要生成的窗口小时数

for max_hours in time_windows:
    print(f"\n=== 开始处理 {max_hours} 小时时间窗口 ===")
    
    # 筛选当前窗口的数据
    traj_window = traj[(traj['hours_in_icu'] >= 0) & (traj['hours_in_icu'] <= max_hours)].copy()
    
    # 宽表化（pivot）
    pivot = traj_window.pivot_table(
        index=['stay_id', 'hours_in_icu'],
        columns='organ_system',
        values='avg_value',
        aggfunc='mean'
    ).reset_index()
    
    # 容错处理 stay_id 列名
    if 'stay_id' not in pivot.columns:
        pivot = pivot.reset_index()
    
    pivot['hours_in_icu'] = pivot['hours_in_icu'].astype(int)
    
    # 构建完整网格：每个 stay 有 0 到 max_hours 的所有小时（时间点数 = max_hours + 1）
    stays = pivot['stay_id'].unique()
    full_index = pd.MultiIndex.from_product([stays, range(max_hours + 1)], names=['stay_id', 'hours_in_icu'])
    wide_full = pd.DataFrame(index=full_index).reset_index()
    
    # 合并已有数据
    wide = wide_full.merge(pivot, on=['stay_id', 'hours_in_icu'], how='left')
    
    # 确定器官特征列
    candidate_features = ['respiratory', 'cardiovascular', 'cns', 'renal', 'liver', 'coagulation', 'other']
    features = [c for c in candidate_features if c in wide.columns]
    print(f"{max_hours}h 窗口使用的器官列：", features)
    
    # 按 stay 进行 forward-fill + backward-fill + 填0
    wide = wide.sort_values(['stay_id', 'hours_in_icu'])
    wide[features] = wide.groupby('stay_id')[features].ffill().bfill().fillna(0)
    
    # 生成三维张量 X (N × (max_hours+1) × 7)
    X_list = []
    stay_ids_list = []
    for sid, grp in wide.groupby('stay_id'):
        mat = grp.set_index('hours_in_icu').loc[range(max_hours + 1), features].values
        X_list.append(mat.astype(np.float32))
        stay_ids_list.append(sid)
    
    X = np.array(X_list, dtype=np.float32)
    print(f"{max_hours}h 窗口 X shape:", X.shape)  # 应为 (30950, max_hours+1, 7)
    
    # 标准化（每个窗口独立标准化）
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
    
    # 保存文件（文件名带窗口标识）
    np.save(f'C:\\Users\\Edward\\Desktop\\mod_trajectories\\MODS_Final\\X_scaled_{max_hours}h.npy', X_scaled)
    np.save(f'C:\\Users\\Edward\\Desktop\\mod_trajectories\\MODS_Final\\stay_ids_{max_hours}h.npy', np.array(stay_ids_list))
    joblib.dump(scaler, f'C:\\Users\\Edward\\Desktop\\mod_trajectories\\MODS_Final\\scaler_{max_hours}h.pkl')
    
    print(f"{max_hours} 小时窗口处理完成并保存！\n")