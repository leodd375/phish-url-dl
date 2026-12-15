"""Build the extra figures used in the DL reports.

Usage (from the repository root):
    python reports/make_report_figures.py .

Reads data/processed/*.parquet, reports/results.csv and the training log printed in
notebooks/06_rnn.ipynb, and writes PDF figures to reports/figures/.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

LEGIT, PHISH = "#257de0", "#f47230"     # validated categorical pair (blue / orange)
TEXT2 = "#666666"
plt.rcParams.update({
    "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
})

hosts = pd.read_parquet(ROOT / "data/processed/hosts_split.parquet")
urls = pd.read_parquet(ROOT / "data/processed/urls_split.parquet")

# ---------------------------------------------------------------- 1. URL shortcut
u = urls.copy()
low = u["URL"].str.lower()
u["Starts with https://www."] = low.str.startswith("https://www.")
path = u["URL"].str.replace(r"^[a-zA-Z][a-zA-Z0-9+.-]*://[^/?#]*", "", regex=True)
u["Has a path or query"] = ~path.isin(["", "/"])
shares = u.groupby("is_phishing")[["Starts with https://www.", "Has a path or query"]].mean()
print("URL-level shares (cleaned set):\n", shares.round(3))

fig, ax = plt.subplots(figsize=(5.2, 2.4))
feats = list(shares.columns)
y = range(len(feats))
h = 0.36
for i, (lab, col, name) in enumerate([(0, LEGIT, "Legitimate"), (1, PHISH, "Phishing")]):
    vals = shares.loc[lab].values * 100
    pos = [k + (i - 0.5) * (h + 0.04) for k in y]
    ax.barh(pos, vals, height=h, color=col, label=name)
    for p, v in zip(pos, vals):
        ax.text(v + 1.5, p, f"{v:.1f}%", va="center", fontsize=8, color="#191919")
ax.set_yticks(list(y), feats)
ax.invert_yaxis()
ax.set_xlim(0, 112)
ax.set_xlabel("Share of URLs in the class (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "eda_url_shortcut.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 2. Hostname properties
hosts["host_len"] = hosts["host"].str.len()
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
bins = range(0, 66, 2)
for lab, col, name in [(0, LEGIT, "Legitimate"), (1, PHISH, "Phishing")]:
    s = hosts.loc[hosts["is_phishing"] == lab, "host_len"].clip(upper=64)
    ax.hist(s, bins=bins, density=True, histtype="step", linewidth=2, color=col, label=name)
ax.set_xlabel("Hostname length (characters, clipped at 64)")
ax.set_ylabel("Density")
ax.legend(fontsize=8)
ax.set_title("Hostname length", fontsize=9, loc="left")

ax = axes[1]
top = (hosts.groupby("is_phishing")["TLD"].value_counts(normalize=True)
       .rename("share").reset_index())
order = (top.groupby("TLD")["share"].max().sort_values(ascending=False).head(10).index)
tab = top.pivot(index="TLD", columns="is_phishing", values="share").reindex(order).fillna(0) * 100
yy = range(len(tab))
for i, (lab, col, name) in enumerate([(0, LEGIT, "Legitimate"), (1, PHISH, "Phishing")]):
    pos = [k + (i - 0.5) * 0.4 for k in yy]
    ax.barh(pos, tab[lab].values, height=0.36, color=col, label=name)
ax.set_yticks(list(yy), ["." + t for t in tab.index])
ax.invert_yaxis()
ax.set_xlabel("Share of hostnames in the class (%)")
ax.grid(axis="y", visible=False)
ax.set_title("Most frequent TLDs", fontsize=9, loc="left")
fig.tight_layout()
fig.savefig(OUT / "eda_hostnames.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 3. Results overview
res = pd.read_csv(ROOT / "reports/results.csv")
cnn = res[res["model"].isin(["CNN (k=2-5)", "CNN (k=2-5) seed 1", "CNN (k=2-5) seed 2"])]
R = res.drop_duplicates("model", keep="last").set_index("model")["test_ROC_AUC"]
rows = [
    ("Baseline: char n-gram TF-IDF + LR", "main", 0.9167, None),
    ("MLP, mean pooling", "main", R["MLP (mean)"], None),
    ("MLP, flatten", "main", R["MLP (flatten)"], None),
    ("CNN k=2-5, max pool (3 seeds)", "main", cnn["test_ROC_AUC"].mean(),
     (cnn["test_ROC_AUC"].min(), cnn["test_ROC_AUC"].max())),
    ("LSTM", "main", R["LSTM"], None),
    ("GRU", "main", R["GRU"], None),
    ("Bidirectional LSTM", "main", R["BiLSTM"], None),
    ("LSTM + additive attention", "main", R["LSTM+Attention"], None),
    ("Transformer, positions from end", "main", R["Transformer (positions from end)"], None),
    ("Ablation: Transformer, positions from start", "abl", R["Transformer"], None),
    ("Ablation: Transformer, no positions", "abl", R["Transformer (no positions)"], None),
    ("Ablation: CNN k=3 only", "abl", R["CNN (k=3 only)"], None),
    ("Ablation: CNN mean pooling", "abl", R["CNN (k=2-5, mean pool)"], None),
    ("Ablation: baseline, TLD only", "abl", 0.7720, None),
    ("Ablation: baseline, random split", "abl", 0.9206, None),
    ("Ablation: baseline, raw URL", "abl", 0.9992, None),
]
fig, ax = plt.subplots(figsize=(6.6, 4.6))
for k, (name, kind, v, rng) in enumerate(rows):
    col, mk = (LEGIT, "o") if kind == "main" else (TEXT2, "D")
    if rng:
        ax.plot(rng, [k, k], color=col, linewidth=2)
    ax.plot(v, k, marker=mk, markersize=7, color=col, markeredgecolor="white", markeredgewidth=1.2,
            linestyle="none")
ax.axvline(0.9167, color=TEXT2, linestyle="--", linewidth=1)
ax.set_yticks(range(len(rows)), [f"{r[0]}  ({r[2]:.3f})" for r in rows])
ax.invert_yaxis()
ax.set_xlim(0.75, 1.03)
ax.set_xlabel("Test ROC-AUC (domain-disjoint split unless stated)")
ax.grid(axis="y", visible=False)
ax.plot([], [], "o", color=LEGIT, label="Model (hostname input)")
ax.plot([], [], "D", color=TEXT2, label="Ablation")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "results_overview.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 4. LSTM curves (from the notebook log)
nb = json.load(open(ROOT / "notebooks/06_rnn.ipynb"))
log = "".join("".join(o.get("text", "")) for c in nb["cells"] for o in c.get("outputs", []))
pat = re.compile(r"ep\s+(\d+) \| train ([\d.]+) \| val ([\d.]+) \| PR-AUC ([\d.]+) \| ROC-AUC ([\d.]+)")
h = pd.DataFrame([tuple(map(float, m)) for m in pat.findall(log)],
                 columns=["epoch", "train_loss", "val_loss", "val_pr_auc", "val_roc_auc"])
print("LSTM epochs parsed:", len(h))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
axes[0].plot(h["epoch"], h["train_loss"], color=LEGIT, linewidth=2, label="train")
axes[0].plot(h["epoch"], h["val_loss"], color=PHISH, linewidth=2, linestyle="--", label="val")
axes[0].axvline(11, color=TEXT2, linewidth=1, linestyle=":")
axes[0].set(xlabel="epoch", ylabel="BCE loss", title="LSTM loss")
axes[0].legend(fontsize=8)
axes[1].plot(h["epoch"], h["val_roc_auc"], color=LEGIT, linewidth=2, label="val ROC-AUC")
axes[1].plot(h["epoch"], h["val_pr_auc"], color=PHISH, linewidth=2, label="val PR-AUC")
axes[1].axvline(11, color=TEXT2, linewidth=1, linestyle=":")
axes[1].set(xlabel="epoch", title="LSTM validation metrics")
axes[1].legend(fontsize=8)
for a in axes:
    a.title.set_fontsize(9)
fig.tight_layout()
fig.savefig(OUT / "curves_lstm.pdf", bbox_inches="tight")
plt.close(fig)
print("Figures written to", OUT)
