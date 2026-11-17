"""Deep learning models for character-level hostname classification."""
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
        # padding_idx=0: the PAD vector stays at zero and is never updated
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        in_dim = emb_dim if pooling == "mean" else emb_dim * max_len
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):                      # x: (batch, max_len) int64 ids
        e = self.emb(x)                        # (batch, max_len, emb_dim)
        if self.pooling == "mean":
            mask = (x != 0).unsqueeze(-1).float()               # 1 for real chars, 0 for PAD
            h = (e * mask).sum(1) / mask.sum(1).clamp(min=1)    # mean over real chars only
        else:
            h = e.flatten(1)                   # (batch, max_len * emb_dim)
        return self.mlp(h).squeeze(-1)         # (batch,) raw logits, no sigmoid here


class CharCNN(nn.Module):
    """1D CNN (Kim, 2014 style): parallel convolutions of several widths act as learned
    character n-gram detectors, followed by global pooling over positions.

    pool="max": strongest response of each detector anywhere in the host.
    pool="mean": average response over the windows that lie inside the host (padding masked).
    """

    def __init__(self, vocab_size, emb_dim=32, n_filters=128, kernel_sizes=(2, 3, 4, 5),
                 dropout=0.3, pool="max"):
        super().__init__()
        self.pool = pool
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb_dim, n_filters, k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(kernel_sizes), 1)

    def forward(self, x):                              # x: (batch, max_len)
        e = self.emb(x).transpose(1, 2)                # (batch, emb_dim, max_len): channels first
        lengths = (x != 0).sum(dim=1)                  # number of real characters per host
        pooled = []
        for conv in self.convs:
            f = torch.relu(conv(e))                    # (batch, n_filters, n_windows)
            if self.pool == "max":
                pooled.append(f.amax(dim=2))
            else:
                # Windows fully inside the host: positions 0 .. length - k
                k = conv.kernel_size[0]
                n_valid = (lengths - k + 1).clamp(min=1)
                pos = torch.arange(f.size(2), device=x.device)
                mask = (pos[None, :] < n_valid[:, None]).unsqueeze(1).float()   # (batch, 1, n_windows)
                pooled.append((f * mask).sum(dim=2) / n_valid[:, None].float())
        h = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(h).squeeze(-1)                  # raw logits


class CharRNN(nn.Module):
    """Recurrent model: reads the host character by character and classifies
    from the final hidden state (return_sequences=False in Keras terms)."""

    def __init__(self, vocab_size, emb_dim=32, hidden=128, cell="lstm",
                 bidirectional=False, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(emb_dim, hidden, batch_first=True, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * (2 if bidirectional else 1), 1)

    def forward(self, x):                                   # x: (batch, max_len)
        lengths = (x != 0).sum(dim=1).clamp(min=1).cpu()     # real length of each host (must be on CPU)
        # Packing: the RNN stops at each host's last real character instead of reading the padding
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        if isinstance(h, tuple):                            # LSTM returns (h_n, c_n), GRU only h_n
            h = h[0]
        # h: (num_directions, batch, hidden) -> concatenate forward (and backward) final states
        h = torch.cat([h[i] for i in range(h.size(0))], dim=1)
        return self.fc(self.dropout(h)).squeeze(-1)