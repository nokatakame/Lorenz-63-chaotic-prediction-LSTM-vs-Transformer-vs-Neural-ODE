# Lorenz-63 Chaotic System Prediction

Comparing LSTM, Causal Transformer, and Neural ODE on multi-step prediction
of the Lorenz-63 attractor. Built as Week 2 of a structured ML portfolio.

## Problem

Chaotic systems have a hard theoretical limit on predictability — the Lyapunov
horizon (~1.1 time units for Lorenz-63). Beyond it, any model's errors grow
exponentially regardless of architecture. The question is: how close can each
model get to that limit, does each architecture preserve attractor geometry
under long rollout, and which inductive bias suits chaotic dynamics best?

## Results

![MSE vs Horizon](figures/unified_mse_horizon.png)

| Model       | Params  | 1-step MSE | Valid Horizon | Fractal Dim |
| ----------- | ------- | ---------- | ------------- | ----------- |
| LSTM        | 200,579 | 0.000004   | 2.44s         | 1.529       |
| Transformer | 200,515 | 0.000002   | 1.51s         | 1.528       |
| Neural ODE  | 61,475  | <0.000001  | 4.07s         | 1.567       |
| True Lorenz | —       | —          | —             | 1.725       |

Valid horizon = time until MSE > 0.1. Evaluated over 20 test trajectories.

## Key Findings

**Neural ODE wins overall** — 4.07s valid horizon vs 2.44s (LSTM) and 1.51s
(Transformer), with 3× fewer parameters than either. Its continuous latent
dynamics are more robust to autoregressive error compounding than discrete-step
architectures. It also stays 2–3 orders of magnitude below LSTM and Transformer
on MSE well past the Lyapunov limit.

**LSTM outperforms Transformer at long-horizon rollout** despite Transformer
achieving lower one-step val loss (0.000002 vs 0.000004). LSTM's hidden state
compresses sequential history smoothly — rollout errors compound more slowly.
The Transformer recomputes attention from raw window values at every step, so
once those values drift the next prediction drifts further.

**Transformer attention collapses to the first token** — all 4 heads concentrate
on timestep 0 rather than integrating recent dynamics. This is an architectural
finding that directly explains its faster rollout degradation.

**Neural ODE has high variance across trajectories** — the mean MSE is best in
class but the std band is wide, meaning it predicts some test trajectories
brilliantly and others poorly. LSTM is more consistent.

**All models underestimate attractor fractal dimension** — true Lorenz is 1.73
(literature: 2.05, box-counting underestimates due to finite sampling). Models
recover 1.53–1.57, roughly 85–90% of the true complexity.

## Figures

### Attractor Reconstruction

![Attractor Grid](figures/attractor_reconstruction_grid.png)

All three models reconstruct the butterfly shape with both lobes visible and
correct spatial extent. Neural ODE achieves the closest fractal dimension to
ground truth (1.567 vs true 1.725).

### Butterfly Effect — Sensitivity to Initial Conditions

![Butterfly Divergence](figures/butterfly_divergence.png)

Two initial conditions ε=1e-4 apart. True Lorenz (teal) diverges exponentially
as expected. Models diverge 2–3 orders of magnitude more slowly — they are
smoother approximations that don't fully capture Lorenz sensitivity. LSTM and
Neural ODE track each other closely at long range; Transformer diverges slightly
more, consistent with its shorter valid horizon.

### Transformer Attention Weights

![Attention Heatmap](figures/attention_heatmap.png)

All 4 heads concentrate on timestep 0 (start of window) with near-zero attention
on recent steps. A healthy temporal model would show diagonal or spread attention.
This degenerate pattern explains why LSTM — which naturally emphasizes recency via
its hidden state — beats the Transformer at long-horizon rollout.

### Neural ODE Irregular Timestep Prediction

![Irregular Timesteps](figures/node_irregular_timesteps.png)

Neural ODE evaluates at arbitrary time points (t=0.05, 0.1, 0.5, 1.0, 2.0, 5.0)
without retraining. LSTM and Transformer are fixed to dt=0.01 steps and
fundamentally cannot do this. Predictions are accurate within the Lyapunov
horizon and diverge predictably beyond it.

## Architecture Comparison

|                      | LSTM                | Transformer                | Neural ODE                      |
| -------------------- | ------------------- | -------------------------- | ------------------------------- |
| How it handles time  | Hidden state (h, c) | Self-attention over window | ODE integration in latent space |
| Rollout stability    | Good                | Degrades fastest           | Best mean, high variance        |
| Arbitrary timesteps  | No                  | No                         | Yes                             |
| Parameter efficiency | Middle              | Worst                      | Best                            |
| Valid horizon        | 2.44s               | 1.51s                      | 4.07s                           |

## Setup

```bash
git clone <repo>
cd week2_lorenz
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# generate data
python src/simulator.py

# train all models
python src/train_lstm.py
python src/train_transformer.py
python src/train_node.py

# evaluate
python src/evaluate.py

# reproduce all figures
jupyter notebook notebooks/02_results.ipynb
```

## W&B Report

[View full training curves and eval charts →](https://wandb.ai/goyalpalak153-iit-mandi/week2-lorenz/reports/Lorenz-63-Chaotic-Prediction-LSTM-vs-Transformer-vs-Neural-ODE--VmlldzoxNzE4NzgyMA)

## Project Structure

```
week2_lorenz/
├── src/
│   ├── simulator.py              # Lorenz ODE + RK45 integration
│   ├── dataset.py                # sliding window dataset + normalization
│   ├── baselines.py              # persistence, AR(10), Lyapunov exponent
│   ├── lstm.py                   # LSTM model + autoregressive rollout
│   ├── train_lstm.py             # LSTM training loop + W&B logging
│   ├── evaluate_lstm.py          # LSTM rollout eval + attractor plot
│   ├── transformer.py            # Causal Transformer + attention extraction
│   ├── train_transformer.py      # Transformer training loop + W&B logging
│   ├── evaluate_transformer.py   # Transformer eval + attention heatmap
│   ├── neural_ode.py             # Encoder + ODEFunc + Decoder + irregular eval
│   ├── train_node.py             # Neural ODE training loop + W&B logging
│   ├── evaluate_node.py          # NODE eval + irregular timestep plot
│   └── evaluate.py               # all models + butterfly
├── notebooks/
│   ├── 01_data_exploration.ipynb # attractor viz, Lyapunov, per-model rollouts
│   └── 02_results.ipynb          # results notebook, all final figures
├── checkpoints/
│   ├── lstm_best.pt
│   ├── transformer_best.pt
│   └── node_best.pt
├── figures/
│   ├── lorenz_attractor.png
│   ├── lstm_mse_horizon.png
│   ├── lstm_attractor.png
│   ├── lstm_vs_true.png
│   ├── lstm_vs_transformer_horizon.png
│   ├── attention_heatmap.png
│   ├── transformer_attractor.png
│   ├── attractor_comparison_day3.png
│   ├── all_models_mse_horizon.png
│   ├── node_irregular_timesteps.png
│   ├── node_attractor.png
│   ├── attractor_4panel.png
│   ├── unified_mse_horizon.png
│   ├── attractor_reconstruction_grid.png
│   ├── butterfly_divergence.png
│   ├── fig1_mse_horizon.png
│   ├── fig2_attractor_grid.png
│   ├── fig3_butterfly.png
│   └── fig4_attention.png
├── data/
│   ├── lorenz_trajectory.npy     # 100k-step RK45 integrated trajectory
│   └── norm_stats.npy            # [min_vals, max_vals] for denormalization
├── logs/                         # nohup training logs (if used)
├── wandb/                        # auto-generated by W&B, not committed
├── venv/                         # virtual environment, not committed
├── requirements.txt
└── README.md
```
