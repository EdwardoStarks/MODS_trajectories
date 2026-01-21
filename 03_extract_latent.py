# 03_extract_latent.py
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset

class ICUDataset(Dataset):
    def __init__(self, data):
        self.data = torch.FloatTensor(data)
    def __len__(self): return len(self.data)
    def __getitem__(self, idx): return self.data[idx]

# 加载数据
X = np.load(r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\X_scaled.npy')  # 如果没有就重新跑01
stay_ids = np.load(r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\stay_ids.npy', allow_pickle=True)

# 加载模型
from train_vae import LSTMVAE
model = LSTMVAE()
model.load_state_dict(torch.load(r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\vae_model.pth'))
model.eval()

dataset = ICUDataset(X)
loader = DataLoader(dataset, batch_size=64)

latent = []
with torch.no_grad():
    for batch in loader:
        _, mu, _ = model(batch)
        latent.append(mu.cpu().numpy())
latent = np.concatenate(latent)

pd.DataFrame({
    'stay_id': stay_ids,
    'latent': list(latent)
}).to_pickle(r'C:\Users\Edward\Desktop\mod_trajectories\MODS_Final\latent_space.pkl')
print("潜空间提取完成！")