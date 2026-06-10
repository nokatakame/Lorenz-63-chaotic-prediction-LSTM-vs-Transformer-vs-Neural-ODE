import torch 
import torch.nn as nn
import numpy as np
import wandb
import os
import sys
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.dataset import get_dataloaders
from src.lstm import lorenzLSTM

def train():
    config={"hidden_dim":128,"num_layers":2,"lr":1e-3,"epochs":50,"batch_size":256,"L":50,"K":1}
    wandb.init(project="week2-lorenz", name="lstm-baseline", config=config)
    device=torch.device("cuda"if torch.cuda.is_available() else "cpu")
    print(f"Using device:{device}")

    train_loader,val_loader,_=get_dataloaders(
        L=config["L"], K=config["K"], batch_size=config["batch_size"]
    )

    model=lorenzLSTM(hidden_dim=config["hidden_dim"],num_layers=config["num_layers"]).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=config["lr"])
    criterion=nn.MSELoss()

    best_val_loss=float("inf")

    for epoch in range(1,config["epochs"]+1):
        model.train()
        train_loss=0.0

        for x_batch,y_batch in train_loader:
            x_batch=x_batch.to(device)
            y_batch=y_batch.squeeze(1).to(device)

            optimizer.zero_grad()
            pred=model(x_batch)
            loss=criterion(pred,y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
            optimizer.step()
            train_loss+=loss.item()

        train_loss/=len(train_loader)

        model.eval()
        val_loss=0.0
        with torch.no_grad():
            for x_batch,y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch =y_batch.squeeze(1).to(device)
                pred=model(x_batch)
                val_loss+=criterion(pred,y_batch).item()
        val_loss/=len(val_loader)

        wandb.log({"train_loss":train_loss,"val_loss":val_loss,"epoch":epoch})
        print(f"Epoch {epoch:02d}/{config['epochs']} |" f"Train Loss:{train_loss:.6f} | Val Loss:{val_loss:.6f}")

        if val_loss<best_val_loss:
            best_val_loss=val_loss
            torch.save(model.state_dict(),"checkpoints/lstm_best.pt")
            print(f"saved best model (val_loss={val_loss:.6f})")

    wandb.finish()
    print("Training complete.")

if __name__ == "__main__":
    train()


