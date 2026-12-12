# ECE 579 Term Project — Claim Severity Prediction

Predicts insurance claim severity (dollar cost) on the Allstate Claims Severity dataset (Kaggle), comparing a Ridge regression baseline and a single Decision Tree against a tuned XGBoost gradient-boosting model.

## Setup

1. Create and activate a virtual environment:

```
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```
pip install -r requirements.txt
```

3. Download `train.csv` from the [Allstate Claims Severity Kaggle competition](https://www.kaggle.com/competitions/allstate-claims-severity/data) and place it at `data/train.csv`. (Not included in this repo per Kaggle's competition rules — see the data provenance note in the project report.)

## Running the pipeline

`src/pipeline_v2.py` is the canonical script — all numbers in the final report and presentation come from it. (`src/pipeline.py` is an earlier version kept for reference; its numbers are not what's reported.)

```
python src/pipeline_v2.py
```

By default this runs in a safety-gated mode that does **not** touch the held-out test set. To also run the one-time final test-set evaluation (only after all tuning decisions are locked in):

```
FINAL=1 python src/pipeline_v2.py          # bash/macOS/Linux
$env:FINAL=1; python src/pipeline_v2.py    # PowerShell
```

There's also a `QUICK=1` smoke-test mode (small data sample, 2 XGBoost configs, a few minutes) for checking the script runs end-to-end before committing to the full run:

```
QUICK=1 python src/pipeline_v2.py          # bash/macOS/Linux
$env:QUICK=1; python src/pipeline_v2.py    # PowerShell
```

**Expected runtime (full run, `FINAL=1`):** ~52 minutes total on a normal laptop CPU, no GPU. The XGBoost randomized search is the slowest step (~25 min), followed by the Decision Tree grid (~6 min) and the Ridge grid (~4 min); the remainder is 5-fold re-scoring of tuned/untuned models, the per-segment out-of-fold predictions, and the final test-set evaluation.

## What it does

1. Loads and splits the data (70% train / 15% validation / 15% test, fixed seed = 42).
2. One-hot encodes the 116 categorical features via a `ColumnTransformer` (fit on training data only, re-fit inside every CV fold).
3. Evaluates four models — mean predictor, Ridge, Decision Tree, XGBoost — with 5-fold cross-validation (mean ± std).
4. Tunes Ridge's `alpha` via grid search (9 values), the Decision Tree's `max_depth`/`min_samples_leaf` via grid search (16 combinations), and XGBoost's 6 hyperparameters via randomized search (30 of 1,296 sampled configurations, 3-fold CV during the search to stay within the compute budget, confirmed on the full 5-fold CV afterward).
5. Reports a claim-size segment breakdown (bottom 50% / 50–90% / top 10% of claim severity) and an error analysis on the worst-predicted claims, including signed error (prediction − actual) to surface systematic bias.
6. With `FINAL=1`, also fits the finalized models on the full training split and scores them once on the held-out test set.

See `pipeline_progress.md` for a running log of results and findings at each stage (internal working log, not required for submission).

## Reproducing the headline results table

Running `FINAL=1 python src/pipeline_v2.py` top to bottom reproduces every number in the project report's Results table (Section 7.1) and per-segment table (Section 7.2), printed to the console in order.