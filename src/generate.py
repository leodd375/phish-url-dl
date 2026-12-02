"""Autoregressive character-level generators of hostnames (LSTM and causal Transformer)."""
import copy
import math
import re
import time

import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset

from src.data import PAD, UNK

# Syntactically valid hostname: labels of letters/digits/hyphens (no hyphen at the edges),
# at least one dot, alphabetic TLD of 2+ letters
HOST_RE = re.compile(r"^(?=.{4,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$")


class LMDataset(Dataset):
    """Next-character pairs: input = [BOS] + host, target = host + [EOS].
    Padding targets are -100, which the loss ignores."""

    def __init__(self, hosts, vocab, bos, eos, max_len=63):
        hosts = [h for h in hosts if len(h) <= max_len - 1]
        self.inp = torch.full((len(hosts), max_len), PAD, dtype=torch.long)
        self.tgt = torch.full((len(hosts), max_len), -100, dtype=torch.long)
        for i, h in enumerate(hosts):
            ids = [vocab.get(c, UNK) for c in h]
            self.inp[i, :len(ids) + 1] = torch.tensor([bos] + ids)
            self.tgt[i, :len(ids) + 1] = torch.tensor(ids + [eos])

    def __len__(self):
        return len(self.inp)

    def __getitem__(self, i):
        return self.inp[i], self.tgt[i]


class CharLSTMLM(nn.Module):
    """LSTM language model: the state at position t has only seen characters 0..t."""

    def __init__(self, n_tokens, emb_dim=64, hidden=256, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(n_tokens, emb_dim, padding_idx=PAD)
        self.rnn = nn.LSTM(emb_dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_tokens)

    def forward(self, x):                              # (batch, len) -> (batch, len, n_tokens)
        out, _ = self.rnn(self.emb(x))
        return self.head(self.drop(out))


class CharGPT(nn.Module):
    """Decoder-only Transformer: self-attention with a causal mask (no position sees the future)."""

    def __init__(self, n_tokens, max_len=63, d=128, heads=4, ff=256, layers=2, dropout=0.1):
        super().__init__()
        self.emb = nn.Embedding(n_tokens, d, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True)
            for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_tokens)

    def forward(self, x):
        L = x.size(1)
        # True above the diagonal = forbidden: position t may only attend to positions <= t
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), diagonal=1)
        h = self.emb(x) + self.pos(torch.arange(L, device=x.device))[None]
        for layer in self.layers:
            h = layer(h, src_mask=causal)
        return self.head(self.ln(h))


@torch.no_grad()
def lm_eval(model, loader, device):
    """Mean cross-entropy per predicted character (nats); exp() of it is the perplexity."""
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
    total, n = 0.0, 0
    for x, y in loader:
        logits = model(x.to(device))
        total += loss_fn(logits.reshape(-1, logits.size(-1)), y.to(device).reshape(-1)).item()
        n += (y != -100).sum().item()
    return total / n


def train_lm(model, train_dl, val_dl, device, epochs=40, lr=1e-3, patience=3):
    """Train with Adam; early stopping on validation loss (= likelihood); best weights restored."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    best, best_state, bad, history = float("inf"), None, 0, []
    for epoch in range(1, epochs + 1):
        t0, total, nb = time.time(), 0.0, 0
        model.train()
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # avoids exploding gradients
            optimizer.step()
            total, nb = total + loss.item(), nb + 1
        val = lm_eval(model, val_dl, device)
        history.append({"epoch": epoch, "train_loss": total / nb, "val_loss": val, "val_ppl": math.exp(val)})
        print(f"ep {epoch:2d} | train {total / nb:.4f} | val {val:.4f} | "
              f"val perplexity {math.exp(val):.2f} | {time.time() - t0:.1f}s")
        if val < best:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                print(f"Early stopping, best epoch = {epoch - patience}")
                break
    model.load_state_dict(best_state)
    return pd.DataFrame(history)


@torch.no_grad()
def sample(model, n, bos, eos, device, temperature=1.0, max_len=63):
    """Generate n sequences, one character at a time, until EOS or max_len."""
    model.eval()
    seq = torch.full((n, 1), bos, dtype=torch.long, device=device)
    done = torch.zeros(n, dtype=torch.bool, device=device)
    for _ in range(max_len - 1):
        logits = model(seq)[:, -1] / temperature           # next-character scores
        logits[:, [PAD, UNK, bos]] = float("-inf")         # never generate these
        probs = torch.softmax(logits, dim=-1).cpu()
        nxt = torch.multinomial(probs, 1).squeeze(1).to(device)
        nxt = torch.where(done, torch.full_like(nxt, eos), nxt)   # finished rows keep emitting EOS
        seq = torch.cat([seq, nxt[:, None]], dim=1)
        done |= nxt == eos
        if done.all():
            break
    return seq[:, 1:].cpu()


def decode(ids, inv, eos):
    """Turn generated ids into strings; returns (hosts, finished flags)."""
    hosts, finished = [], []
    for row in ids.tolist():
        chars, ended = [], False
        for i in row:
            if i == eos:
                ended = True
                break
            chars.append(inv.get(i, "?"))
        hosts.append("".join(chars))
        finished.append(ended)
    return hosts, finished


def defang(host):
    """Non-clickable display of a hostname."""
    return host.replace(".", "[.]")