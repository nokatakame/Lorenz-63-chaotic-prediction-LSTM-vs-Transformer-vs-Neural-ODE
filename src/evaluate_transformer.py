import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.transformer import CausalTransformer
from src.lstm        import lorenzLSTM
from src.dataset     import norm_with_stats

# ── shared helper (copy from evaluate_lstm.py) ──────────────────────────────

def load_test_seeds(n_trajectories=20, L=50, rollout_steps=500):
    trajectory = np.load("data/lorenz_trajectory.npy")
    norm_stats = np.load("data/norm_stats.npy")
    min_vals, max_vals = norm_stats[0], norm_stats[1]

    n         = len(trajectory)
    test_raw  = trajectory[int(0.9 * n):]
    test_norm = norm_with_stats(test_raw, min_vals, max_vals)

    starts = np.linspace(0, len(test_norm) - L - rollout_steps - 1,
                         n_trajectories, dtype=int)
    seeds, truths = [], []
    for s in starts:
        seeds.append(test_norm[s : s + L])
        truths.append(test_norm[s + L : s + L + rollout_steps])

    seeds  = torch.tensor(np.array(seeds),  dtype=torch.float32)
    truths = torch.tensor(np.array(truths), dtype=torch.float32)
    return seeds, truths

def compute_mse_per_step(preds, truths):
    return ((preds - truths) ** 2).mean(dim=(0, 2)).numpy()

# ── 1. MSE-vs-horizon: Transformer vs LSTM on same plot ─────────────────────

def plot_comparison_horizon(mse_lstm, mse_transformer, dt=0.01,
                             save_path="figures/lstm_vs_transformer_horizon.png"):
    steps     = len(mse_lstm)
    time_axis = np.arange(steps) * dt
    lyapunov  = 1.1

    plt.figure(figsize=(10, 5))
    plt.plot(time_axis, mse_lstm,        color="purple", linewidth=1.5,
             label="LSTM")
    plt.plot(time_axis, mse_transformer, color="steelblue", linewidth=1.5,
             label="Transformer")
    plt.axvline(x=lyapunov, color="red", linestyle="--",
                linewidth=1.2, label=f"Lyapunov horizon (~{lyapunov})")
    plt.xlabel("Prediction horizon (time units)", fontsize=12)
    plt.ylabel("MSE", fontsize=12)
    plt.title("LSTM vs Transformer — MSE vs Prediction Horizon", fontsize=14)
    plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved to {save_path}")

# ── 2. Attention heatmap ─────────────────────────────────────────────────────

def plot_attention_heatmap(model, seeds, device,
                            save_path="figures/attention_heatmap.png"):
    """
    Extract and plot attention weights from the first transformer layer.
    Shows what timesteps the model attends to when making predictions.
    """
    model.eval()
    seed = seeds[:1].to(device)   # single trajectory, shape (1, 50, 3)

    with torch.no_grad():
        attn_weights = model.get_attention_weights(seed)  # (1, nhead, L, L)

    attn = attn_weights[0].cpu().numpy()   # (nhead, L, L)
    nhead = attn.shape[0]

    fig, axes = plt.subplots(1, nhead, figsize=(4 * nhead, 4))
    if nhead == 1:
        axes = [axes]

    for h, ax in enumerate(axes):
        im = ax.imshow(attn[h], cmap='Blues', aspect='auto', origin='upper')
        ax.set_title(f"Head {h+1}", fontsize=11)
        ax.set_xlabel("Key timestep (attended to)")
        ax.set_ylabel("Query timestep (attending from)")
        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle("Transformer Attention Weights — Layer 1\n"
                 "(upper triangle is masked out by causal mask)",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved to {save_path}")
    print("\nWhat to look for:")
    print("  - Diagonal attention = attending to recent steps (LSTM-like)")
    print("  - Spread attention   = using long-range context")
    print("  - Lorenz has recurrence ~t=0.6, watch for that pattern")

# ── 3. Attractor reconstruction from Transformer ────────────────────────────

def plot_attractor_reconstruction(model, seeds, device,
                                   save_path="figures/transformer_attractor.png"):
    model.eval()

    # use ALL 20 seeds for short rollout — shows partial attractor coverage
    # honestly represents what the model can do within its reliable horizon
    seed = seeds.to(device)

    with torch.no_grad():
        # 500 steps × 20 seeds = 10,000 points — enough to sketch the attractor
        long_preds = model.rollout(seed, steps=500)[0].cpu().numpy()

    norm_stats         = np.load("data/norm_stats.npy")
    min_vals, max_vals = norm_stats[0], norm_stats[1]
    long_preds_raw     = (long_preds + 1) / 2 * (max_vals - min_vals) + min_vals
    long_preds_raw     = np.clip(long_preds_raw, -50, 50)

    trajectory = np.load("data/lorenz_trajectory.npy")

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(trajectory[::5, 0], trajectory[::5, 1], trajectory[::5, 2],
                c=np.linspace(0, 1, len(trajectory[::5])),
                cmap='viridis', s=0.2, alpha=0.5)
    ax1.set_title("True Lorenz Attractor")

    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(long_preds_raw[::2, 0], long_preds_raw[::2, 1], long_preds_raw[::2, 2],
                c=np.linspace(0, 1, len(long_preds_raw[::2])),
                cmap='coolwarm', s=0.8, alpha=0.7)
    ax2.set_title("Transformer Short-Horizon Rollout\n(500 steps, within Lyapunov horizon)")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()# ── main ─────────────────────────────────────────────────────────────────────

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load seeds (same 20 initial conditions used for LSTM)
    seeds, truths = load_test_seeds(n_trajectories=20, L=50, rollout_steps=500)

    # --- Transformer rollout ---
    transformer = CausalTransformer()
    transformer.load_state_dict(
        torch.load("checkpoints/transformer_best.pt", map_location=device)
    )
    transformer.to(device).eval()
    print("Loaded transformer_best.pt")

    t_preds   = transformer.rollout(seeds.to(device), steps=500)
    mse_trans = compute_mse_per_step(t_preds.cpu(), truths)

    # --- LSTM rollout (reload for comparison) ---
    lstm = lorenzLSTM()
    lstm.load_state_dict(
        torch.load("checkpoints/lstm_best.pt", map_location=device)
    )
    lstm.to(device).eval()
    print("Loaded lstm_best.pt")

    l_preds   = lstm.rollout(seeds.to(device), steps=500)
    mse_lstm  = compute_mse_per_step(l_preds.cpu(), truths)

    # --- Plots ---
    plot_comparison_horizon(mse_lstm, mse_trans)
    plot_attention_heatmap(transformer, seeds, device)
    plot_attractor_reconstruction(transformer, seeds, device)

    print("\nDone. Check figures/ folder.")

if __name__ == "__main__":
    evaluate()