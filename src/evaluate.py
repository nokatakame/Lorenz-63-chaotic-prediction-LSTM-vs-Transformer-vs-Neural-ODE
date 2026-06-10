import torch
import numpy as np
import matplotlib.pyplot as plt
import time
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.lstm        import lorenzLSTM
from src.transformer import CausalTransformer
from src.neural_ode  import NeuralODE
from src.dataset     import norm_with_stats
from src.baselines   import persistence_baseline, ar_baseline


# ── helpers ──────────────────────────────────────────────────────────────────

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

    return (torch.tensor(np.array(seeds),  dtype=torch.float32),
            torch.tensor(np.array(truths), dtype=torch.float32))

def mse_per_step(preds, truths):
    # preds, truths: (n_traj, steps, 3)
    # returns mean and std across trajectories at each horizon step
    per_traj = ((preds - truths) ** 2).mean(dim=2)   # (n_traj, steps)
    return per_traj.mean(dim=0).numpy(), per_traj.std(dim=0).numpy()

def denorm(x, min_vals, max_vals):
    return (x + 1) / 2 * (max_vals - min_vals) + min_vals

def load_all_models(device):
    lstm = lorenzLSTM()
    lstm.load_state_dict(torch.load("checkpoints/lstm_best.pt", map_location=device))
    lstm.to(device).eval()

    transformer = CausalTransformer()
    transformer.load_state_dict(torch.load("checkpoints/transformer_best.pt", map_location=device))
    transformer.to(device).eval()

    node = NeuralODE()
    node.load_state_dict(torch.load("checkpoints/node_best.pt", map_location=device))
    node.to(device).eval()

    return lstm, transformer, node


# ── 1. Unified MSE vs Horizon with mean ± std bands ──────────────────────────

def plot_unified_horizon(models_preds, truths, dt=0.01,
                          save_path="figures/unified_mse_horizon.png"):
    """
    models_preds: dict of {"name": preds_tensor (n_traj, steps, 3)}
    """
    COLORS = {
        "LSTM"        : "purple",
        "Transformer" : "steelblue",
        "Neural ODE"  : "#D4537E",
        "Persistence" : "gray",
        "AR(10)"      : "darkorange",
    }
    lyapunov  = 1.1
    steps     = list(models_preds.values())[0].shape[1]
    time_axis = np.arange(steps) * dt

    plt.figure(figsize=(12, 6))

    for name, preds in models_preds.items():
        mean, std = mse_per_step(preds, truths)
        color     = COLORS.get(name, "black")
        plt.plot(time_axis, mean, color=color, linewidth=2, label=name)
        plt.fill_between(time_axis,
                         np.clip(mean - std, 1e-7, None),
                         mean + std,
                         color=color, alpha=0.15)

    plt.axvline(x=lyapunov, color="red", linestyle="--",
                linewidth=1.5, label=f"Lyapunov horizon (~{lyapunov})")
    plt.xlabel("Prediction horizon (time units)", fontsize=13)
    plt.ylabel("MSE", fontsize=13)
    plt.title("All Models — MSE vs Prediction Horizon (mean ± std, 20 trajectories)",
              fontsize=13)
    plt.yscale("log")
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved to {save_path}")


# ── 2. Attractor reconstruction + fractal dimension ──────────────────────────

def box_counting_dimension(points, min_box=0.5, max_box=10, n_sizes=10):
    """
    Simple 3D box-counting fractal dimension estimate.
    points: (N, 3) numpy array
    """
    sizes  = np.logspace(np.log10(min_box), np.log10(max_box), n_sizes)
    counts = []

    for size in sizes:
        # shift to positive
        shifted = points - points.min(axis=0)
        boxes   = set()
        for p in shifted:
            box = tuple((p / size).astype(int))
            boxes.add(box)
        counts.append(len(boxes))

    counts = np.array(counts, dtype=float)
    # fit log(count) vs log(1/size) → slope is fractal dim
    log_sizes  = np.log(1.0 / sizes)
    log_counts = np.log(counts + 1e-8)
    coeffs     = np.polyfit(log_sizes, log_counts, 1)
    return coeffs[0]

def plot_attractor_grid(models_dict, norm_stats,
                         save_path="figures/attractor_reconstruction_grid.png"):
    """
    4-panel: True | LSTM | Transformer | Neural ODE
    models_dict: {"LSTM": preds_np, ...} — already denormalized, shape (steps, 3)
    """
    min_vals, max_vals = norm_stats[0], norm_stats[1]
    trajectory         = np.load("data/lorenz_trajectory.npy")
    true_dim           = box_counting_dimension(trajectory[::5])

    CMAPS = {
        "True"        : "viridis",
        "LSTM"        : "Purples",
        "Transformer" : "Blues",
        "Neural ODE"  : "RdPu",
    }

    fig = plt.figure(figsize=(20, 5))
    panels = {"True": trajectory[::5]} | models_dict

    for i, (name, data) in enumerate(panels.items()):
        ax  = fig.add_subplot(1, 4, i+1, projection='3d')
        dim = box_counting_dimension(data)
        ax.scatter(data[::2, 0], data[::2, 1], data[::2, 2],
                   c=np.linspace(0, 1, len(data[::2])),
                   cmap=CMAPS[name], s=0.3, alpha=0.6)
        ax.set_title(f"{name}\nFractal dim: {dim:.2f}", fontsize=10)
        ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')

    plt.suptitle(f"Attractor Reconstruction — True fractal dim: {true_dim:.2f}",
                 fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"Saved to {save_path}")
    print(f"\nFractal dimensions (true Lorenz ≈ 2.05):")
    print(f"  True: {true_dim:.3f}")
    for name, data in models_dict.items():
        print(f"  {name}: {box_counting_dimension(data):.3f}")


# ── 3. Butterfly effect — sensitivity to initial conditions ───────────────────

def plot_butterfly_divergence(models, device, L=50, steps=500, eps=1e-4, dt=0.01,
                               save_path="figures/butterfly_divergence.png"):
    """
    Take one test seed and a perturbed version (eps apart).
    Run all models on both and plot trajectory divergence over time.
    """
    trajectory = np.load("data/lorenz_trajectory.npy")
    norm_stats = np.load("data/norm_stats.npy")
    min_vals, max_vals = norm_stats[0], norm_stats[1]

    n         = len(trajectory)
    test_raw  = trajectory[int(0.9 * n):]
    test_norm = norm_with_stats(test_raw, min_vals, max_vals)

    seed1 = torch.tensor(test_norm[:L], dtype=torch.float32).unsqueeze(0)
    # perturb first coordinate slightly
    seed2       = seed1.clone()
    seed2[0, 0, 0] += eps

    time_axis = np.arange(steps) * dt
    lyapunov  = 1.1
    COLORS    = {"LSTM": "purple", "Transformer": "steelblue", "Neural ODE": "#D4537E"}

    plt.figure(figsize=(11, 5))

    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            p1 = model.rollout(seed1.to(device), steps=steps)[0].cpu().numpy()
            p2 = model.rollout(seed2.to(device), steps=steps)[0].cpu().numpy()

        divergence = np.linalg.norm(p1 - p2, axis=1)   # (steps,)
        plt.plot(time_axis, divergence, color=COLORS[name],
                 linewidth=1.8, label=name)

    # true Lorenz divergence via simulator
    from src.simulator import lorenz
    from scipy.integrate import solve_ivp

    ic1     = list(test_raw[L - 1])
    ic2     = ic1.copy(); ic2[0] += eps
    T       = steps * dt
    t_eval  = np.arange(0, T, dt)

    sol1 = solve_ivp(lorenz, (0, T), ic1, method='RK45', t_eval=t_eval,
                     rtol=1e-9, atol=1e-9)
    sol2 = solve_ivp(lorenz, (0, T), ic2, method='RK45', t_eval=t_eval,
                     rtol=1e-9, atol=1e-9)

    true_div = np.linalg.norm(sol1.y.T - sol2.y.T, axis=1)
    plt.plot(time_axis[:len(true_div)], true_div,
             color='teal', linewidth=2, linestyle='--', label='True Lorenz')

    plt.axvline(x=lyapunov, color='red', linestyle=':',
                linewidth=1.5, label=f'Lyapunov horizon (~{lyapunov})')
    plt.xlabel("Time (Lorenz units)", fontsize=12)
    plt.ylabel("Trajectory divergence ||Δx||", fontsize=12)
    plt.title(f"Butterfly Effect — Sensitivity to IC (ε={eps})", fontsize=13)
    plt.yscale("log")
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Saved to {save_path}")


# ── 4. Parameter count vs performance table ───────────────────────────────────

def compute_valid_horizon(mse_mean, dt=0.01, threshold=0.1):
    """Time until MSE exceeds threshold — the 'valid prediction horizon'."""
    for i, m in enumerate(mse_mean):
        if m > threshold:
            return i * dt
    return len(mse_mean) * dt

def print_comparison_table(models, seeds, truths, device, dt=0.01):
    print("\n" + "="*75)
    print(f"{'Model':<15} {'Params':>10} {'1-step MSE':>12} {'Valid Horizon':>15} {'Fractal Dim':>12}")
    print("="*75)

    norm_stats         = np.load("data/norm_stats.npy")
    min_vals, max_vals = norm_stats[0], norm_stats[1]
    trajectory         = np.load("data/lorenz_trajectory.npy")
    true_dim           = box_counting_dimension(trajectory[::5])

    results = {}

    for name, model in models.items():
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        model.eval()
        with torch.no_grad():
            preds = model.rollout(seeds.to(device), steps=500)

        mean, _ = mse_per_step(preds.cpu(), truths)
        one_step_mse  = mean[0]
        valid_horizon = compute_valid_horizon(mean, dt=dt)

        # fractal dim from long rollout of first seed
        with torch.no_grad():
            long_pred = model.rollout(seeds[:1].to(device), steps=5000)[0].cpu().numpy()
        long_raw  = denorm(long_pred, min_vals, max_vals)
        long_raw  = np.clip(long_raw, -100, 100)
        frac_dim  = box_counting_dimension(long_raw)

        results[name] = {"mean": mean, "preds": preds}

        print(f"{name:<15} {params:>10,} {one_step_mse:>12.6f} "
              f"{valid_horizon:>14.2f}s {frac_dim:>12.3f}")

    print("-"*75)
    print(f"{'True Lorenz':<15} {'—':>10} {'—':>12} {'—':>15} {true_dim:>12.3f}")
    print("="*75)

    return results


# ── main ─────────────────────────────────────────────────────────────────────

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seeds, truths = load_test_seeds(n_trajectories=20, L=50, rollout_steps=500)
    lstm, transformer, node = load_all_models(device)

    models = {
        "LSTM"        : lstm,
        "Transformer" : transformer,
        "Neural ODE"  : node,
    }

    # --- build baseline predictions as tensors for unified plot ---
    # persistence: predict xₜ = xₜ₋₁ (last step of seed window repeated)
    persist_preds = seeds[:, -1:, :].expand(-1, 500, -1)   # (20, 500, 3)

    print("\n--- Running rollouts ---")
    all_preds = {}
    with torch.no_grad():
        for name, model in models.items():
            print(f"  {name}...")
            all_preds[name] = model.rollout(seeds.to(device), steps=500).cpu()

    all_preds["Persistence"] = persist_preds

    # --- 1. Unified MSE horizon plot ---
    plot_unified_horizon(all_preds, truths)

    # --- 2. Attractor reconstruction grid ---
    norm_stats         = np.load("data/norm_stats.npy")
    min_vals, max_vals = norm_stats[0], norm_stats[1]

    attractor_data = {}
    with torch.no_grad():
        for name, model in models.items():
            long = model.rollout(seeds[:1].to(device), steps=5000)[0].cpu().numpy()
            attractor_data[name] = np.clip(
                denorm(long, min_vals, max_vals), -100, 100
            )

    plot_attractor_grid(attractor_data, norm_stats)

    # --- 3. Butterfly divergence ---
    plot_butterfly_divergence(models, device)

    # --- 4. Comparison table ---
    print_comparison_table(models, seeds, truths, device)

    print("\nDay 5 complete. Check figures/ folder.")


if __name__ == "__main__":
    evaluate()