#Generic training loop with early stopping on validation PR-AUC
import copy
import time
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

@torch.no_grad()
def predict(model, loader, device):
    #return 'probabilities, labels)
    model.eval()
    scores, labels = [], []
    for xb, yb in loader:
        scores.append(torch.sigmoid(model(xb.to(device))).cpu())
        labels.append(yb)
    return torch.cat(scores).numpy(), torch.cat(labels).numpy()

def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(yb)
    return total / len(loader.dataset)

def fit(model, train_dl, val_dl, device, epochs=30, lr=1e-3, patience=3):
    #Train with Adam, stop when val PR-AUC has not improved for 'patience' epochs, the weights of the best epoch are restored at the end
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    history, best_ap, best_state, bad_epochs = [], -1.0, None, 0

    for epoch in range (1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_dl, optimizer, loss_fn, device)
        s, y = predict(model, val_dl, device)
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": log_loss(y,s),
               "val_pr_auc": average_precision_score(y,s), "val_roc_auc": roc_auc_score(y,s)}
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
