"""Self-supervised pre-training: masked character modelling (BERT-style) on hostnames."""
import time

import pandas as pd
import torch
from torch import nn

from src.data import PAD, UNK

FIRST_CHAR_ID = 2        # ids 0 and 1 are PAD and UNK; real characters start at 2


def mask_chars(x, vocab_size, p=0.15, mask_id=UNK):
    """BERT-style corruption of a CPU batch of ids.
    Selects p of the real characters; of those, 80% -> mask token, 10% -> random character,
    10% unchanged. Returns (corrupted input, targets), targets = -100 where nothing is predicted."""
    real = x != PAD
    select = (torch.rand(x.shape) < p) & real
    targets = torch.where(select, x, torch.full_like(x, -100))
    x_in = x.clone()
    r = torch.rand(x.shape)
    x_in[select & (r < 0.8)] = mask_id
    rand_pos = select & (r >= 0.8) & (r < 0.9)
    x_in[rand_pos] = torch.randint(FIRST_CHAR_ID, vocab_size, (int(rand_pos.sum()),))
    return x_in, targets


@torch.no_grad()
def mlm_eval(model, loader, device, vocab_size):
    """Masked-character loss and accuracy on a loader; the same masks at every call."""
    model.eval()
    state = torch.get_rng_state()
    torch.manual_seed(0)                                   # fixed masks -> comparable epochs
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")
    total, correct, n = 0.0, 0, 0
    for xb, _ in loader:                                   # labels ignored
        x_in, tgt = mask_chars(xb, vocab_size)
        logits = model(x_in.to(device)).cpu()
        sel = tgt != -100
        total += loss_fn(logits.reshape(-1, vocab_size), tgt.reshape(-1)).item()
        correct += (logits.argmax(-1)[sel] == tgt[sel]).sum().item()
        n += sel.sum().item()
    torch.set_rng_state(state)
    return total / n, correct / n


def pretrain_mlm(model, train_dl, val_dl, device, vocab_size, epochs=10, lr=1e-3):
    """Train a CharMLM for a fixed number of epochs; labels of the loaders are never used."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)      # only masked positions count
    history = []
    for epoch in range(1, epochs + 1):
        t0, total, n_batches = time.time(), 0.0, 0
        model.train()
        for xb, _ in train_dl:
            x_in, tgt = mask_chars(xb, vocab_size)        # masking on CPU, then move
            x_in, tgt = x_in.to(device), tgt.to(device)
            optimizer.zero_grad()
            logits = model(x_in)
            loss = loss_fn(logits.reshape(-1, vocab_size), tgt.reshape(-1))
            loss.backward()
            optimizer.step()
            total, n_batches = total + loss.item(), n_batches + 1
        val_loss, val_acc = mlm_eval(model, val_dl, device, vocab_size)
        history.append({"epoch": epoch, "train_loss": total / n_batches,
                        "val_loss": val_loss, "val_masked_acc": val_acc})
        print(f"ep {epoch:2d} | train {total / n_batches:.4f} | val {val_loss:.4f} | "
              f"masked acc {val_acc:.3f} | {time.time() - t0:.1f}s")
    return pd.DataFrame(history)