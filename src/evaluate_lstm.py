import torch 
import numpy as np
import matplotlib.pyplot as plt
import os 
import sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.lstm import lorenzLSTM
from src.dataset import norm_with_stats

def load_test_data(n_trajectories=20,L=50,rollout_steps=500):
    trajectory=np.load("data/lorenz_trajectory.npy")
    norm_stats=np.load("data/norm_stats.npy")
    min_vals,max_vals=norm_stats[0],norm_stats[1]
    n = len(trajectory)
    test_raw=trajectory[int(0.9*n):]
    test_norm = norm_with_stats(test_raw,min_vals,max_vals)

    starts=np.linspace(0,len(test_norm)-L-rollout_steps-1,n_trajectories,dtype=int)
    seeds=[]
    truths=[]
    for s in starts:
        seeds.append(test_norm[s:s+L])
        truths.append(test_norm[s+L:s+L+rollout_steps])

    seeds=torch.tensor(np.array(seeds),dtype=torch.float32)
    truths=torch.tensor(np.array(truths),dtype=torch.float32)
    return seeds,truths

def compute_mse_per_step(preds,truths):
    mse=((preds-truths)**2).mean(dim=(0,2))

    return mse.numpy()

def plot_mse_horizon(mse_steps, dt=0.01, label="LSTM", color="purple",
                     save_path="figures/lstm_mse_horizon.png"):
    steps     = len(mse_steps)
    time_axis = np.arange(steps) * dt
    lyapunov  = 1.1   # 1/λ ≈ 1.1 time units

    plt.figure(figsize=(10, 5))
    plt.plot(time_axis, mse_steps, color=color, linewidth=1.5, label=label)
    plt.axvline(x=lyapunov, color="red", linestyle="--",
                linewidth=1.2, label=f"Lyapunov horizon (~{lyapunov})")
    plt.xlabel("Prediction horizon (time units)", fontsize=12)
    plt.ylabel("MSE", fontsize=12)
    plt.title(f"{label} — MSE vs Prediction Horizon", fontsize=14)
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved to {save_path}")

def plot_attractor_reconstruction(preds_long, save_path="figures/lstm_attractor.png"):
    """
    preds_long: (steps, 3) — one very long rollout
    """
    fig = plt.figure(figsize=(12, 5))

    # True attractor
    trajectory = np.load("data/lorenz_trajectory.npy")
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(trajectory[::5, 0], trajectory[::5, 1], trajectory[::5, 2],
                c=np.linspace(0, 1, len(trajectory[::5])),
                cmap='viridis', s=0.2, alpha=0.5)
    ax1.set_title("True Lorenz Attractor")

    # LSTM reconstruction
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(preds_long[::5, 0], preds_long[::5, 1], preds_long[::5, 2],
                c=np.linspace(0, 1, len(preds_long[::5])),
                cmap='plasma', s=0.2, alpha=0.5)
    ax2.set_title("LSTM Attractor Reconstruction")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved to {save_path}")

def evaluate():
    device=torch.device("cuda" if torch.cuda.is_available()else "cpu")
    model=lorenzLSTM()
    model.load_state_dict(torch.load("checkpoints/lstm_best.pt",map_location=device))
    model.to(device)
    model.eval()
    print("loaded lstm_best.pt")

    seeds,truths=load_test_data(n_trajectories=20,L=50,rollout_steps=500)
    seeds=seeds.to(device)
    preds=model.rollout(seeds,steps=500)

    mse_steps=compute_mse_per_step(preds.cpu(),truths)
    plot_mse_horizon(mse_steps)

    long_seed=seeds[:1]
    long_preds=model.rollout(long_seed,steps=10000)
    plot_attractor_reconstruction(long_preds[0].cpu().numpy())

    print("\nDone. Check figures/folder.")

if __name__=="__main__":
    evaluate()




