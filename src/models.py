#Deep learning models for character-level hostname classification

import torch
from torch import nn

class CharMLP(nn.Module):
     """Dense model: char embeddings -> pooling -> fully connected layers -> 1 logit.

    pooling="mean": average of embeddings (order-free, like CBOW in the course).
    pooling="flatten": concatenation of all positions (position-specific).
    """
     def __init__(self, vocab_size, max_len, emb_dim=32, hidden=128, dropout=0.3, pooling="mean"):
        super().__init__()
        self.pooling = pooling
        self.emb=nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        in_dim = emb_dim if pooling =="mean" else emb_dim*max_len
        self.mlp = nn.Sequential(
               nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
               nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, 1)
        )

     def forward(self, x):
        e = self.emb(x)
        if self.pooling=="mean":
               mask = (x!=0).unsqueeze(-1).float()
               h = (e*mask).sum(1) / mask.sum(1).clamp(min=1)
        else:
                h = e.flatten(1)
        return self.mlp(h).squeeze(-1)

