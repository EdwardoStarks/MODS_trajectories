import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import joblib
import os

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"正在使用: {device}")

# ---------- 新增：支持多个窗口 ----------
# 您可以在这里指定要训练的窗口（48, 72, 96）
time_windows = [48, 72, 96]  # 修改这里控制训练哪些窗口

for window_hours in time_windows:
    print(f"\n=== 开始训练 {window_hours} 小时窗口的 VAE 模型 ===")
    
    # 读取对应窗口的预处理数据
    X_scaled_path = f'C:\\Users\\Edward\\Desktop\\mod_trajectories\\MODS_Final\\X_scaled_{window_hours}h.npy'
    stay_ids_path = f'C:\\Users\\Edward\\Desktop\\mod_trajectories\\MODS_Final\\stay_ids_{window_hours}h.npy'
    scaler_path = f'C:\\Users\\Edward\\Desktop\\mod_trajectories\\MODS_Final\\scaler_{window_hours}h.pkl'
    
    if not os.path.exists(X_scaled_path):
        print(f"错误：未找到 {X_scaled_path}，请先跑预处理脚本生成该窗口数据！")
        continue
    
    X_scaled = np.load(X_scaled_path)
    stay_ids = np.load(stay_ids_path, allow_pickle=True)
    
    print(f"加载数据成功：X shape = {X_scaled.shape} (N_stays, time_steps={window_hours+1}, features=7)")
    
    # Dataset
    class ICUDataset(Dataset):
        def __init__(self, data):
            self.data = torch.FloatTensor(data)
        def __len__(self): return len(self.data)
        def __getitem__(self, idx): return self.data[idx]
    
    dataset = ICUDataset(X_scaled)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # LSTM-VAE（保持原架构）
    class LSTMVAE(nn.Module):
        def __init__(self, input_dim=7, hidden_dim=128, latent_dim=16):
            super().__init__()
            self.encoder = nn.LSTM(input_dim, hidden_dim, batch_first=True)
            self.fc_mu = nn.Linear(hidden_dim, latent_dim)
            self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
            self.decoder = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
            self.output = nn.Linear(hidden_dim, input_dim)
    
        def forward(self, x):
            _, (h, _) = self.encoder(x)
            mu = self.fc_mu(h.squeeze(0))
            logvar = self.fc_logvar(h.squeeze(0))
            z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
            z_exp = z.unsqueeze(1).repeat(1, x.size(1), 1)
            out, _ = self.decoder(z_exp)
            recon = self.output(out)
            return recon, mu, logvar
    
    model = LSTMVAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    
    model.train()
    for epoch in range(50):
        total_loss = 0
        for batch in loader:
            batch = batch.to(device)
            recon, mu, logvar = model(batch)
            recon_loss = nn.MSELoss()(recon, batch)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + 0.01 * kl_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/50 - Loss: {total_loss/len(loader):.4f}")
    
    # 保存模型和潜空间（每个窗口单独保存）
    model_save_path = f'C:\\Users\\Edward\\Desktop\\mod_trajectories\\MODS_Final\\vae_model_{window_hours}h.pth'
    latent_save_path = f'C:\\Users\\Edward\\Desktop\\mod_trajectories\\MODS_Final\\latent_space_{window_hours}h.pkl'
    
    torch.save(model.state_dict(), model_save_path)
    
    # 提取潜空间 mean (mu)
    model.eval()
    latent_list = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            _, mu, _ = model(batch)
            latent_list.append(mu.cpu().numpy())
    latent_all = np.concatenate(latent_list)
    
    latent_df = pd.DataFrame({
        'stay_id': stay_ids,
        'latent': list(latent_all)
    })
    latent_df.to_pickle(latent_save_path)
    
    print(f"{window_hours} 小时窗口 VAE 训练完成！模型和潜空间已保存。")
    print(f"   模型: {model_save_path}")
    print(f"   潜空间: {latent_save_path}")