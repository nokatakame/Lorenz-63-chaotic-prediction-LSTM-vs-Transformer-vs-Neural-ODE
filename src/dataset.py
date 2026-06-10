import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

def normalize(data):
    min_vals = data.min(axis=0)
    max_vals = data.max(axis=0)
    return 2 * (data - min_vals) / (max_vals - min_vals) - 1, min_vals, max_vals

def norm_with_stats(data, min_vals, max_vals):
    return 2 * (data - min_vals) / (max_vals - min_vals) - 1

class LorenzDataset(Dataset):
    def __init__(self, data, L=50, K=1):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.L = L
        self.K = K

    def __len__(self):
        return len(self.data) - self.L - self.K + 1

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.L]
        y = self.data[idx + self.L : idx + self.L + self.K]
        return x, y

def get_dataloaders(L=50, K=1, batch_size=256):
    trajectory = np.load("data/lorenz_trajectory.npy")

    n         = len(trajectory)
    train_end = int(0.8 * n)
    val_end   = int(0.9 * n)

    train_raw = trajectory[:train_end]
    val_raw   = trajectory[train_end:val_end]
    test_raw  = trajectory[val_end:]

    train_norm, min_vals, max_vals = normalize(train_raw)
    val_norm  = norm_with_stats(val_raw,  min_vals, max_vals)
    test_norm = norm_with_stats(test_raw, min_vals, max_vals)

    np.save("data/norm_stats.npy", np.stack([min_vals, max_vals]))

    train_ds = LorenzDataset(train_norm, L=L, K=K)
    val_ds   = LorenzDataset(val_norm,   L=L, K=K)
    test_ds  = LorenzDataset(test_norm,  L=L, K=K)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)

    print(f"Train: {len(train_ds)}  Val: {len(val_ds)}  Test: {len(test_ds)}")
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    get_dataloaders()