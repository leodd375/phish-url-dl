# Detecting Phishing from the Hostname with Character-Level Deep Learning

Course project for **PRDL / MLLB** (Universidad Politécnica de Madrid, 2026), by Léo Dupuy-Dauby.

The task is to classify a link as **phishing or legitimate from its hostname only**
(`login.example.com`), without the page content, using small character-level neural networks
trained on a laptop. The project covers the three areas required for the Deep Learning report:

1. **Core architectures:** MLP, 1D CNN, LSTM, GRU, bidirectional LSTM, LSTM with additive attention,
   Transformer encoder.
2. **Learning strategies:** masked-character self-supervised pre-training, linear probe vs fine-tuning
   vs training from scratch, fine-tuning of a public pre-trained model (DistilBERT), zero-shot
   classification.
3. **Generative AI:** character-level autoregressive generators (LSTM and causal Transformer), used to
   test the robustness of the classifier.

The full analysis is in the two reports in `reports/` (PRDL: theory and analysis; MLLB: implementation).

## Main results

Test set split by registered domain (no domain shared between training and test).
95% intervals from a cluster bootstrap over registered domains (notebook 10).

| Model | Parameters | Test ROC-AUC | Difference vs CNN [95% CI] |
|---|---:|---:|---|
| Baseline: char 2-5-gram TF-IDF + logistic regression | - | 0.917 | -0.001 [-0.004, +0.002] |
| MLP, mean of embeddings / flattened | 22k / 280k | 0.844 / 0.882 | - |
| **1D CNN, kernels 2-5, max pooling** (3 seeds) | 60k | **0.918 ± 0.001** | reference |
| LSTM / GRU / bidirectional LSTM | 84k / 64k / 167k | 0.916 | -0.002 |
| LSTM + additive attention | 93k | 0.914 | -0.004 [-0.006, -0.002] |
| Transformer encoder, positions counted from the end | 74k | 0.904 | -0.014 [-0.017, -0.011] |
| Same, after masked-character pre-training | 74k | 0.910 | -0.008 [-0.011, -0.005] |
| **DistilBERT fine-tuned** (Google Colab) | 67M | **0.930** | **+0.012 [+0.009, +0.014]** |
| Zero-shot NLI / instruction LLM (2,000 test hosts) | - | 0.780 / 0.618 | - |

Key findings:

- **The raw URL contains a shortcut:** every legitimate URL of the dataset is an `https://www.` homepage.
  The same baseline reaches 0.999 on raw URLs and 0.917 on hostnames, which is why all models use the
  hostname only.
- The CNN is statistically tied with the n-gram baseline: a CNN with max pooling behaves like a learned,
  soft n-gram model. Recurrent models and attention reach the same plateau; Transformers trained from
  scratch stay below it.
- Only a model pre-trained on a large English corpus (DistilBERT) moves the plateau.
- At a 1% false-positive rate chosen on validation, the CNN has precision 0.98 and recall 0.68 on test;
  if only 1% of hosts were phishing (illustrative value), precision would fall to about 0.42.

## Repository layout

```
notebooks/
  01_eda.ipynb                      # data download, shortcut analysis, hostname normalisation
  02_split.ipynb                    # grouped split by registered domain (SHA-256 bucket, 70/15/15)
  03_baseline.ipynb                 # TF-IDF char n-grams + logistic regression, ablations
  04_mlp.ipynb                      # MLP (mean pooling vs flatten)
  05_cnn.ipynb                      # 1D CNN, 3 seeds, ablations
  06_rnn.ipynb                      # LSTM, GRU, bidirectional LSTM, LSTM + attention
  07_transformer.ipynb              # Transformer encoder, positional-encoding ablation, attention maps
  08_learning_strategies.ipynb      # masked-character pre-training, transfer with 1/10/100% of labels
  08b_foundation_models_colab.ipynb # DistilBERT fine-tuning and zero-shot (runs on Google Colab)
  09_generative.ipynb               # autoregressive generators, temperature, robustness test
  10_final_evaluation.ipynb         # cluster bootstrap, decision thresholds, base rate
src/
  data.py       # vocabulary, encoding, Dataset, DataLoaders
  models.py     # CharMLP, CharCNN, CharRNN, CharRNNAttention, CharTransformer, CharMLM
  train.py      # training loop, early stopping on validation PR-AUC, run_experiment
  pretrain.py   # BERT-style masking and masked-character pre-training
  generate.py   # language-model dataset, LSTM and causal Transformer generators, sampling
reports/
  results.csv                       # one line per experiment (written by run_experiment)
  final_bootstrap.csv, final_thresholds.csv   # notebook 10
  figures/                          # all figures used in the reports
  make_report_figures.py            # extra figures of the reports
  PRDL_DL_report_final.pdf, MLLB_DL_report_final.pdf          # final reports
  *_DL_report_final_overleaf.zip    # LaTeX sources (Overleaf)
requirements-lock.txt               # exact package versions of the environment
```

`data/` and `models/` are not versioned (see `.gitignore`): they are recreated by running the notebooks.

## Setup

Tested on a MacBook Air M2 (8 GB) with Python 3.12 and PyTorch 2.15.0 on Apple's Metal backend (`mps`).

```zsh
conda create -n phish python=3.12
conda activate phish
pip install -r requirements-lock.txt
python -m ipykernel install --user --name phish    # makes the environment visible in VS Code / Jupyter
```

## Reproducing the results

Run the notebooks in order, with the `phish` kernel:

1. `01_eda` downloads the dataset from the UCI repository the first time (`ucimlrepo`, id 967) and caches
   it in `data/raw/phiusiil.parquet`; `02_split` writes the split files to `data/processed/`.
2. `03` to `09` train the models. Each experiment saves its weights and test scores to `models/` and
   appends a line to `reports/results.csv`.
3. `08b` runs on Google Colab (GPU). It expects a Google Drive folder `MyDrive/phishing-url-dl` containing
   `hosts_split.parquet` and the CNN test scores, and writes `results_colab.csv` and the DistilBERT test
   scores back to it. Copy these files into `reports/` and `models/`, and append `results_colab.csv` to
   `results.csv` once.
4. `10_final_evaluation` reads only the saved score files and computes the confidence intervals and the
   decision thresholds.

Seeds are fixed, and the split is deterministic (SHA-256 of the registered domain), so the same split is
obtained on every machine. Small differences can remain between runs on MPS.

## Data

PhiUSIIL Phishing URL Dataset (A. Prasad, S. Chandra), UCI Machine Learning Repository, id 967,
licence CC BY 4.0: https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

The dataset labels legitimate URLs as 1 and phishing as 0; the notebooks invert this convention so that
phishing is the positive class (`is_phishing = 1 - label`), and check the class counts with an `assert`.

## Safety

This is a defensive project. Real and generated phishing hostnames are only displayed in defanged form
(`example[.]com`), are never visited, and generated hostnames are never registered or resolved.

## Use of AI assistance

The project was developed with an AI assistant (Claude). How it was used, what was delegated, how its
outputs were checked, and the errors it made are documented in the "Use of AI" sections of both reports
and in `ai_log.md`.
