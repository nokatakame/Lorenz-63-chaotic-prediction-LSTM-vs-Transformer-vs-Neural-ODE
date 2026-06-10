import torch
import torch.nn as nn
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe       = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))   # (1, max_len, d_model)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class CausalTransformer(nn.Module):
    def __init__(self, input_dim=3, d_model=64, nhead=4,
                 num_layers=4, ffn_dim=256, dropout=0.1):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_enc    = PositionalEncoding(d_model)

        # store layers in a plain ModuleList — avoids nn.TransformerEncoder
        # internal conflicts with newer PyTorch versions
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=ffn_dim,
                dropout=dropout,
                batch_first=True,
                norm_first=True          # Pre-LN — more stable training
            )
            for _ in range(num_layers)
        ])

        self.norm        = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, input_dim)

    def make_causal_mask(self, seq_len, device):
        # True = ignore, False = attend
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device), diagonal=1
        ).bool()

    def forward(self, x):
        # x: (batch, L, 3)
        seq_len = x.size(1)
        mask    = self.make_causal_mask(seq_len, x.device)

        out = self.input_proj(x)      # (batch, L, d_model)
        out = self.pos_enc(out)

        # manually call each layer — no nn.TransformerEncoder wrapper
        for layer in self.layers:
            out = layer(out, src_mask=mask)

        out = self.norm(out)
        out = self.output_proj(out)   # (batch, L, 3)
        return out[:, -1, :]          # (batch, 3) — last timestep only

    def rollout(self, x, steps, noise_std=0.0):
        preds  = []
        window = x.clone()

        self.eval()
        with torch.no_grad():
            for _ in range(steps):
                pred = self.forward(window)   # (batch, 3)

                # inject tiny noise to prevent collapse
                if noise_std > 0:
                    pred = pred + torch.randn_like(pred) * noise_std

                preds.append(pred.unsqueeze(1))
                window = torch.cat([window[:, 1:, :], pred.unsqueeze(1)], dim=1)

        return torch.cat(preds, dim=1)

    def get_attention_weights(self, x):
        """
        Extract attention weights from the first layer for heatmap.
        x: (batch, L, 3)
        Returns (batch, nhead, L, L)
        """
        seq_len = x.size(1)
        mask    = self.make_causal_mask(seq_len, x.device)

        out = self.input_proj(x)
        out = self.pos_enc(out)

        first_layer = self.layers[0]
        _, attn_weights = first_layer.self_attn(
            out, out, out,
            attn_mask=mask,
            need_weights=True,
            average_attn_weights=False   # per-head weights
        )
        return attn_weights   # (batch, nhead, L, L)


if __name__ == "__main__":
    model = CausalTransformer()
    dummy = torch.randn(32, 50, 3)

    out = model(dummy)
    print("One-step output shape:", out.shape)       # (32, 3)

    rolled = model.rollout(dummy, steps=500)
    print("Rollout output shape:", rolled.shape)     # (32, 500, 3)

    attn = model.get_attention_weights(dummy)
    print("Attention weights shape:", attn.shape)    # (32, 4, 50, 50)

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total:,}")            # should be ~100k+