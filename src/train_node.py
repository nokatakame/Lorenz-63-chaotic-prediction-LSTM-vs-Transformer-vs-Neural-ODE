import torch
import torch.nn as nn
import numpy as np
import wandb
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset    import get_dataloaders
from src.neural_ode import NeuralODE


def train():
    config = {
        "hidden_dim" : 64,
        "latent_dim" : 32,
        "lr"         : 1e-3,
        "epochs"     : 50,
        "batch_size" : 256,
        "L"          : 50,
        "K"          : 1,
        "dt"         : 0.01,
        "rtol"       : 1e-3,
        "atol"       : 1e-4,
    }

    wandb.init(project="week2-lorenz", name="neural-ode", config=config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, _ = get_dataloaders(
        L=config["L"], K=config["K"], batch_size=config["batch_size"]
    )

    model = NeuralODE(
        hidden_dim=config["hidden_dim"],
        latent_dim=config["latent_dim"],
        rtol=config["rtol"],
        atol=config["atol"]
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )
    criterion = nn.MSELoss()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Neural ODE parameters: {total_params:,}")
    wandb.config.update({"total_params": total_params})

    best_val_loss = float("inf")

    for epoch in range(1, config["epochs"] + 1):
        # ── train ────────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.squeeze(1).to(device)
            optimizer.zero_grad()
            try:
                pred = model.predict_one_step(x_batch, dt=config["dt"])
                loss = criterion(pred, y_batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()
            except Exception as e:
                print(f"  Skipped batch (ODE error): {e}")
                continue

        train_loss /= max(len(train_loader), 1)

        # ── validate ─────────────────────────────────────────────────────────
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.squeeze(1).to(device)
                try:
                    pred      = model.predict_one_step(x_batch, dt=config["dt"])
                    val_loss += criterion(pred, y_batch).item()
                except Exception:
                    continue

        # ── these three lines MUST be outside the val loop ───────────────────
        val_loss /= max(len(val_loader), 1)
        scheduler.step(val_loss)
        wandb.log({"train_loss": train_loss, "val_loss": val_loss, "epoch": epoch})

        print(f"Epoch {epoch:02d}/{config['epochs']} | "
              f"Train: {train_loss:.6f} | Val: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "checkpoints/node_best.pt")
            print(f"  ✓ Saved best model (val_loss={val_loss:.6f})")

    wandb.finish()
    print("Training complete.")


if __name__ == "__main__":
    train()