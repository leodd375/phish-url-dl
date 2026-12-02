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




class CharRNNAttention(nn.Module):
    """LSTM/GRU + additive (Bahdanau) attention over ALL hidden states, instead of the last state only.
    The attention weights show which characters the model relies on."""

    def __init__(self, vocab_size, emb_dim=32, hidden=128, cell="lstm",
                 bidirectional=False, attn_dim=64, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(emb_dim, hidden, batch_first=True, bidirectional=bidirectional)
        out_dim = hidden * (2 if bidirectional else 1)
        # Score of each position: s_t = v^T tanh(W h_t + b)
        self.att_W = nn.Linear(out_dim, attn_dim)
        self.att_v = nn.Linear(attn_dim, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(out_dim, 1)

    def forward(self, x, return_weights=False):         # x: (batch, max_len)
        lengths = (x != 0).sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        # Back to a padded tensor of ALL hidden states: (batch, max_len, out_dim)
        H, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        scores = self.att_v(torch.tanh(self.att_W(H))).squeeze(-1)   # (batch, max_len)
        scores = scores.masked_fill(x == 0, float("-inf"))           # padding -> weight 0 after softmax
        alpha = torch.softmax(scores, dim=1)                          # weights sum to 1 per host
        r = (alpha.unsqueeze(-1) * H).sum(dim=1)                      # weighted sum of the states
        logit = self.fc(self.dropout(r)).squeeze(-1)
        return (logit, alpha) if return_weights else logit




class EncoderBlock(nn.Module):
    """Pre-LN Transformer encoder block: h + MHA(LN(h)), then h + FFN(LN(h))."""

    def __init__(self, d, heads, ff, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, pad_mask):
        a = self.ln1(h)
        # Self-attention: queries, keys and values all come from the same sequence;
        # key_padding_mask stops every position from attending to PAD characters
        a, w = self.attn(a, a, a, key_padding_mask=pad_mask, need_weights=True)
        h = h + self.drop(a)                       # residual connection
        h = h + self.drop(self.ff(self.ln2(h)))    # position-wise feed-forward + residual
        return h, w                                # w: (batch, len, len), averaged over heads


class CharTransformer(nn.Module):
    """Small Transformer encoder over characters, masked mean pooling, one logit.
    use_pos=False removes the positional embedding; pos_from_end=True counts positions
    from the last character (the TLD always gets the same positions)."""

    def __init__(self, vocab_size, max_len=64, d=64, heads=4, ff=128, layers=2,
                 dropout=0.1, use_pos=True, pos_from_end=False):
        super().__init__()
        self.pos_from_end = pos_from_end
        self.emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d) if use_pos else None
        self.blocks = nn.ModuleList([EncoderBlock(d, heads, ff, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 1)

    def encode(self, x):
        """Contextual representation of every position: (batch, max_len, d), padding mask, attention weights."""
        pad = x == 0
        h = self.emb(x)
        if self.pos is not None:
            t = torch.arange(x.size(1), device=x.device)[None]
            if self.pos_from_end:
                lengths = (~pad).sum(dim=1, keepdim=True)
                t = (lengths - 1 - t).clamp(min=0)                 # 0 = last real character
            h = h + self.pos(t)
        weights = []
        for block in self.blocks:
            h, w = block(h, pad)
            weights.append(w)
        return self.ln(h), pad, weights

    def forward(self, x, return_weights=False):
        h, pad, weights = self.encode(x)
        m = (~pad).unsqueeze(-1).float()
        r = (h * m).sum(1) / m.sum(1).clamp(min=1)                # mean over real characters
        logit = self.fc(r).squeeze(-1)
        return (logit, weights) if return_weights else logit


class CharMLM(nn.Module):
    """Masked character model: the Transformer encoder + a linear head that predicts
    the character at every position (used for self-supervised pre-training)."""

    def __init__(self, encoder, vocab_size):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(encoder.fc.in_features, vocab_size)

    def forward(self, x):
        h, _, _ = self.encoder.encode(x)
        return self.head(h)                                        # (batch, max_len, vocab_size)