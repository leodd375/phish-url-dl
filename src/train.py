"""Generic training loop with early stopping on validation PR-AUC."""
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss,
                             f1_score, precision_score, recall_score)


@torch.no_grad()                      # no gradient tracking at evaluation: faster, less memory
def predict(model, loader, device):
    """Return (probabilities, labels) as numpy arrays."""
    model.eval()                      # disables dropout
    scores, labels = [], []
    for xb, yb in loader:
        scores.append(torch.sigmoid(model(xb.to(device))).cpu())
        labels.append(yb)
    return torch.cat(scores).numpy(), torch.cat(labels).numpy()


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()                     # enables dropout
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()         # gradients accumulate by default: reset them
        loss = loss_fn(model(xb), yb)
        loss.backward()               # backpropagation
        optimizer.step()              # weight update
        total += loss.item() * len(yb)
    return total / len(loader.dataset)


def fit(model, train_dl, val_dl, device, epochs=30, lr=1e-3, patience=3):
    """Train with Adam; stop when val PR-AUC has not improved for `patience` epochs.
    The weights of the best epoch are restored at the end."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + binary cross-entropy, numerically stable
    history, best_ap, best_state, bad_epochs = [], -1.0, None, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_dl, optimizer, loss_fn, device)
        s, y = predict(model, val_dl, device)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": log_loss(y, s),
               "val_pr_auc": average_precision_score(y, s), "val_roc_auc": roc_auc_score(y, s)}
        history.append(row)
        print(f"ep {epoch:2d} | train {train_loss:.4f} | val {row['val_loss']:.4f} | "
              f"PR-AUC {row['val_pr_auc']:.4f} | ROC-AUC {row['val_roc_auc']:.4f} | {time.time() - t0:.1f}s")

        if row["val_pr_auc"] > best_ap:
            best_ap, best_state, bad_epochs = row["val_pr_auc"], copy.deepcopy(model.state_dict()), 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping, best epoch = {epoch - patience}")
                break

    model.load_state_dict(best_state)
    return pd.DataFrame(history)


def run_experiment(name, model, loaders, device, results_path, weights_path,
                   epochs=100, patience=5, lr=1e-3):
    """Train, evaluate on test once, save weights and test scores, append one row to the
    shared results table. Call torch.manual_seed(...) BEFORE building the model."""
    train_dl, val_dl, test_dl = loaders
    n_params = sum(p.numel() for p in model.parameters())
    history = fit(model, train_dl, val_dl, device, epochs=epochs, lr=lr, patience=patience)

    s, y = predict(model, test_dl, device)
    pred = s >= 0.5
    row = {"model": name, "params": n_params,
           "best_epoch": int(history.loc[history["val_pr_auc"].idxmax(), "epoch"]),
           "test_ROC_AUC": roc_auc_score(y, s), "test_PR_AUC": average_precision_score(y, s),
           "test_F1": f1_score(y, pred), "test_precision": precision_score(y, pred),
           "test_recall": recall_score(y, pred)}

    torch.save(model.state_dict(), weights_path)
    # Keep test probabilities for the final bootstrap comparison between models
    np.save(Path(weights_path).with_suffix(".test_scores.npy"), s)
    results_path = Path(results_path)
    pd.DataFrame([row]).to_csv(results_path, mode="a", header=not results_path.exists(), index=False)
    return row, history