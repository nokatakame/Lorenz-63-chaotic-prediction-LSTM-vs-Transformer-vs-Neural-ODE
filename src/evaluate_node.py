import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.neural_ode  import NeuralODE
from src.lstm        import lorenzLSTM
from src.transformer import CausalTransformer
from src.dataset     import norm_with_stats


# ── shared helper ────────────────────────────────────────────────────────────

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


# ── 1. All-three-model MSE-vs-horizon plot ───────────────────────────────────

def plot_all_models_horizon(mse_dict, dt=0.01,
                             save_path="figures/all_models_mse_horizon.png"):
    """
    mse_dict: {"LSTM": array, "Transformer": array, "Neural ODE": array}
    """
    colors = {
        "LSTM"        : "purple",
        "Transformer" : "steelblue",
        "Neural ODE"  : "#D4537E"
    }
    steps     = len(list(mse_dict.values())[0])
    time_axis = np.arange(steps) * dt
    lyapunov  = 1.1

    plt.figure(figsize=(11, 5))
    for name, mse in mse_dict.items():
        plt.plot(time_axis, mse, color=colors[name], linewidth=1.8, label=name)

    plt.axvline(x=lyapunov, color="red", linestyle="--",
                linewidth=1.3, label=f"Lyapunov horizon (~{lyapunov})")
    plt.xlabel("Prediction horizon (time units)", fontsize=12)
    plt.ylabel("MSE", fontsize=12)
    plt.title("All Models — MSE vs Prediction Horizon", fontsize=14)
    plt.yscale("log")
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved to {save_path}")


# ── 2. Irregular timestep prediction — Neural ODE's unique superpower ────────

def plot_irregular_timesteps(model, seeds, truths, device, dt=0.01,
                              save_path="figures/node_irregular_timesteps.png"):
    """
    Evaluates NODE at arbitrary future time points.
    LSTM and Transformer are fixed to dt=0.01 steps — they cannot do this.
    """
    model.eval()
    seed  = seeds[:1].to(device)          # single test trajectory

    # irregular time points to evaluate at
    t_points = [0.05, 0.1, 0.5, 1.0, 2.0, 5.0]

    with torch.no_grad():
        irr_preds = model.predict_irregular(seed, t_points)

    # ground truth at each time (convert time → step index)
    norm_stats       = np.load("data/norm_stats.npy")
    min_vals, max_vals = norm_stats[0], norm_stats[1]
    trajectory       = np.load("data/lorenz_trajectory.npy")
    n                = len(trajectory)
    test_raw         = trajectory[int(0.9 * n):]
    test_norm        = norm_with_stats(test_raw, min_vals, max_vals)

    # seed starts at index 0 of test_norm
    seed_end = 50
    results  = {}
    for t in t_points:
        step_idx = seed_end + int(round(t / dt))
        if step_idx < len(test_norm):
            true_val = torch.tensor(test_norm[step_idx], dtype=torch.float32)
            pred_val = irr_preds[t][0].cpu()
            mse      = ((pred_val - true_val) ** 2).mean().item()
            results[t] = {"pred": pred_val.numpy(),
                          "true": true_val.numpy(),
                          "mse" : mse}

    # plot MSE at each irregular time point
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    coord_names = ['X', 'Y', 'Z']

    for c, ax in enumerate(axes):
        t_vals   = [t for t in t_points if t in results]
        pred_c   = [results[t]["pred"][c] for t in t_vals]
        true_c   = [results[t]["true"][c] for t in t_vals]

        ax.plot(t_vals, true_c, 'o-', color='teal',    linewidth=2,
                label='True', markersize=6)
        ax.plot(t_vals, pred_c, 's--', color='#D4537E', linewidth=2,
                label='Neural ODE', markersize=6)
        ax.axvline(x=1.1, color='red', linestyle=':', linewidth=1,
                   label='Lyapunov horizon')
        ax.set_xlabel("Time ahead", fontsize=11)
        ax.set_ylabel(coord_names[c], fontsize=11)
        ax.set_title(f"Coordinate {coord_names[c]}", fontsize=11)
        ax.legend(fontsize=9)

    plt.suptitle("Neural ODE — Irregular Timestep Prediction\n"
                 "(LSTM and Transformer cannot evaluate at arbitrary time points)",
                 fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved to {save_path}")

    print("\nMSE at each irregular time point:")
    for t, r in results.items():
        print(f"  t={t:.2f} → MSE={r['mse']:.6f}")


# ── 3. Attractor reconstruction from Neural ODE ──────────────────────────────

def plot_attractor_reconstruction(model, seeds, device,
                                   save_path="figures/node_attractor.png"):
    model.eval()
    seed = seeds[:1].to(device)

    with torch.no_grad():
        long_preds = model.rollout(seed, steps=10000)[0].cpu().numpy()

    trajectory = np.load("data/lorenz_trajectory.npy")

    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(trajectory[::5, 0], trajectory[::5, 1], trajectory[::5, 2],
                c=np.linspace(0, 1, len(trajectory[::5])),
                cmap='viridis', s=0.2, alpha=0.5)
    ax1.set_title("True Lorenz Attractor")

    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(long_preds[::5, 0], long_preds[::5, 1], long_preds[::5, 2],
                c=np.linspace(0, 1, len(long_preds[::5])),
                cmap='RdPu', s=0.2, alpha=0.5)
    ax2.set_title("Neural ODE Attractor Reconstruction")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved to {save_path}")


# ── main ─────────────────────────────────────────────────────────────────────

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds, truths = load_test_seeds(n_trajectories=20, L=50, rollout_steps=500)

    # --- Load Neural ODE ---
    node = NeuralODE()
    node.load_state_dict(
        torch.load("checkpoints/node_best.pt", map_location=device)
    )
    node.to(device).eval()
    print("Loaded node_best.pt")

    # --- Load LSTM ---
    lstm = lorenzLSTM()
    lstm.load_state_dict(
        torch.load("checkpoints/lstm_best.pt", map_location=device)
    )
    lstm.to(device).eval()

    # --- Load Transformer ---
    transformer = CausalTransformer()
    transformer.load_state_dict(
        torch.load("checkpoints/transformer_best.pt", map_location=device)
    )
    transformer.to(device).eval()
    print("Loaded all checkpoints")

    # --- MSE per step for all three models ---
    with torch.no_grad():
        node_preds  = node.rollout(seeds.to(device), steps=500)
        lstm_preds  = lstm.rollout(seeds.to(device), steps=500)
        trans_preds = transformer.rollout(seeds.to(device), steps=500)

    mse_dict = {
        "LSTM"        : compute_mse_per_step(lstm_preds.cpu(),  truths),
        "Transformer" : compute_mse_per_step(trans_preds.cpu(), truths),
        "Neural ODE"  : compute_mse_per_step(node_preds.cpu(),  truths),
    }

    plot_all_models_horizon(mse_dict)
    plot_irregular_timesteps(node, seeds, truths, device)
    plot_attractor_reconstruction(node, seeds, device)

    print("\nDone. Check figures/ folder.")


if __name__ == "__main__":
    evaluate()