"""
ECE579 Term Project - Claim Severity Prediction (Allstate)

Run:          python pipeline_v2.py
Quick check:  QUICK=1 python pipeline_v2.py   (15k training rows, 2 XGBoost configs; for testing only)
Final run:    FINAL=1 python pipeline_v2.py   (adds the ONE-TIME test-set evaluation; run once, at the end)

Protocol:
  - 70/15/15 train/validation/test split of Kaggle's labeled train.csv (seed 42).
    Kaggle's test.csv is unlabeled and is not used.
  - All model selection uses 5-fold CV on the TRAINING split only.
  - The test split is used only when FINAL=1, after every choice is frozen.
  - Signed error = prediction - actual everywhere (negative = model under-predicts).
Outputs (CSV): results_cv.csv, search_*.csv, results_tuned.csv, results_segments.csv,
               results_worst20.csv, results_test.csv (FINAL=1 only)
"""
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import (GridSearchCV, KFold, RandomizedSearchCV,
                                     cross_val_predict, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

RANDOM_SEED = 42
QUICK = os.environ.get("QUICK") == "1"
FINAL = os.environ.get("FINAL") == "1"
OUT = "quick_" if QUICK else ""  # quick runs never overwrite real results
script_start = time.time()

# Step 1: Load data, split inputs/target
df = pd.read_csv("data/train.csv")
X = df.drop(columns=["id", "loss"])
y = df["loss"]
print(X.shape, y.shape)

# Step 2: Fixed 70/15/15 split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=RANDOM_SEED)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=RANDOM_SEED)
print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

if QUICK:  # smoke test only: never report these numbers
    X_train, y_train = X_train.iloc[:15000], y_train.iloc[:15000]
    print("QUICK mode: using 15,000 training rows")

# Step 3: One-hot encode categoricals, pass continuous columns through.
# Lives inside every Pipeline, so it is fit on training folds only (no leakage).
cat_cols = [c for c in X.columns if c.startswith("cat")]
preprocessor = ColumnTransformer(
    transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
    remainder="passthrough",
)
print("Encoded shape:", clone(preprocessor).fit_transform(X_train).shape)


def make_pipe(model):
    return Pipeline([("prep", clone(preprocessor)), ("model", model)])


# Step 4: 5-fold CV harness (same folds for every model)
def mean_signed_error(y_true, y_pred):
    return np.mean(y_pred - y_true)  # negative = model under-predicts


scoring = {
    "rmse": "neg_root_mean_squared_error",
    "mae": "neg_mean_absolute_error",
    "mse": make_scorer(mean_signed_error),
}
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)


def evaluate_cv(name, model):
    r = cross_validate(make_pipe(model), X_train, y_train, cv=cv, scoring=scoring)
    rmse, mae, mse = -r["test_rmse"], -r["test_mae"], r["test_mse"]
    print(f"{name:15s} RMSE {rmse.mean():8.1f} ± {rmse.std():5.1f} | "
          f"MAE {mae.mean():8.1f} ± {mae.std():5.1f} | signed err {mse.mean():7.1f}")
    return {"model": name, "rmse_folds": rmse, "mae_folds": mae,
            "rmse": rmse.mean(), "rmse_std": rmse.std(),
            "mae": mae.mean(), "mae_std": mae.std(), "signed_err": mse.mean()}


def paired_gap(res, a="Ridge", b="XGBoost"):
    diff = res[a]["rmse_folds"] - res[b]["rmse_folds"]
    print(f"\n{a} - {b} RMSE per fold:", np.round(diff, 1))
    print(f"Mean gap: {diff.mean():.1f} ± {diff.std():.1f}  "
          f"({b} better on {(diff > 0).sum()}/{len(diff)} folds)")


def save_results(res, path):
    pd.DataFrame([{k: v for k, v in r.items() if not k.endswith("_folds")}
                  for r in res.values()]).to_csv(OUT + path, index=False)
    print(f"Saved {OUT}{path}")


# Step 5: Untuned models (library defaults / starting values)
print("\n=== Untuned models, 5-fold CV ===")
untuned = {
    "Mean predictor": DummyRegressor(strategy="mean"),
    "Ridge": Ridge(alpha=1.0),
    "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=RANDOM_SEED),
    "XGBoost": xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5,
                                random_state=RANDOM_SEED, n_jobs=-1),
}
res = {name: evaluate_cv(name, m) for name, m in untuned.items()}
paired_gap(res)
save_results(res, "results_cv.csv")


# Step 6: Hyperparameter tuning, selected by mean CV RMSE on the TRAINING split only
def check_edges(name, search, grid):
    """Warn if a selected value sits at the edge of its range (range may be too narrow)."""
    for key, values in grid.items():
        best = search.best_params_[key]
        numeric = sorted(v for v in values if isinstance(v, (int, float)))
        if len(numeric) > 2 and best in (numeric[0], numeric[-1]):
            print(f"  WARNING [{name}] {key}={best} is at the edge of {numeric}")


def run_search(name, search, grid):
    start = time.time()
    search.fit(X_train, y_train)
    minutes = (time.time() - start) / 60
    print(f"Best {name}: {search.best_params_}  CV RMSE {-search.best_score_:.1f}  "
          f"({minutes:.1f} min)")
    check_edges(name, search, grid)
    pd.DataFrame(search.cv_results_).to_csv(f"{OUT}search_{name.lower()}.csv", index=False)
    return search


print("\n=== Hyperparameter search ===")
# 6a. Ridge: full grid, 5 folds (fast)
ridge_grid = {"model__alpha": [0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 500]}
ridge_search = run_search("Ridge", GridSearchCV(
    make_pipe(Ridge()), ridge_grid,
    cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1), ridge_grid)

# 6b. Decision tree: full grid, 5 folds
tree_grid = {"model__max_depth": [10, 15, 20, 30],
             "model__min_samples_leaf": [50, 100, 200, 400]}
tree_search = run_search("Tree", GridSearchCV(
    make_pipe(DecisionTreeRegressor(random_state=RANDOM_SEED)), tree_grid,
    cv=cv, scoring="neg_root_mean_squared_error", n_jobs=-1), tree_grid)

# 6c. XGBoost: random search, 3 folds (the slow one).
# Outer n_jobs=1 on purpose: XGBoost already uses every core; running fits in
# parallel on top of that oversubscribes the CPU and copies the data per worker.
xgb_grid = {
    "model__n_estimators": [600, 1000, 1500, 2000],
    "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
    "model__max_depth": [4, 6, 8],
    "model__subsample": [0.5, 0.7, 0.9],
    "model__colsample_bytree": [0.3, 0.5, 0.7],
    "model__min_child_weight": [1, 5, 10],
}
xgb_search = run_search("XGB", RandomizedSearchCV(
    make_pipe(xgb.XGBRegressor(tree_method="hist", random_state=RANDOM_SEED, n_jobs=-1)),
    xgb_grid, n_iter=2 if QUICK else 30,
    cv=KFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED),
    scoring="neg_root_mean_squared_error",
    random_state=RANDOM_SEED, n_jobs=1, verbose=1), xgb_grid)

# The tuned models: used for EVERYTHING below (no hardcoded hyperparameters)
best_ridge = ridge_search.best_estimator_.named_steps["model"]
best_tree = tree_search.best_estimator_.named_steps["model"]
best_xgb = xgb_search.best_estimator_.named_steps["model"]

# Step 7: Re-score the tuned models with the same 5-fold protocol
print("\n=== Tuned models, 5-fold CV ===")
tuned = {
    "Mean predictor": DummyRegressor(strategy="mean"),
    "Ridge": best_ridge,
    "Decision Tree": best_tree,
    "XGBoost": best_xgb,
}
res_t = {name: evaluate_cv(name, m) for name, m in tuned.items()}
paired_gap(res_t)
save_results(res_t, "results_tuned.csv")


# Step 8: Per-segment results by claim size, using out-of-fold predictions on the
# training split (each prediction comes from a model that never saw that row).
# Sign convention everywhere: signed error = prediction - actual (negative = under-predicts).
# Bucket edges come from the TRAINING split and are reused unchanged for the test split.
Q50, Q90 = y_train.quantile([0.50, 0.90])
BUCKET_LABELS = ["bottom 50%", "50-90%", "top 10%"]


def bucket_of(y_true):
    return pd.cut(y_true, [-np.inf, Q50, Q90, np.inf], labels=BUCKET_LABELS)


def error_table(name, y_true, preds):
    """Overall + per-bucket RMSE, MAE and signed error for one model."""
    yt_all, buckets = np.asarray(y_true), bucket_of(y_true).to_numpy()
    rows = []
    for b in ["all"] + BUCKET_LABELS:
        m = np.ones(len(yt_all), bool) if b == "all" else (buckets == b)
        yt, yp = yt_all[m], preds[m]
        rows.append({"model": name, "bucket": b, "n": int(m.sum()),
                     "loss_range": f"{yt.min():.0f}-{yt.max():.0f}",
                     "rmse": np.sqrt(np.mean((yp - yt) ** 2)),
                     "mae": np.mean(np.abs(yp - yt)),
                     "signed_err": np.mean(yp - yt)})
    return pd.DataFrame(rows)


print("\n=== Per-segment results (out-of-fold, training split) ===")
oof_preds = {n: cross_val_predict(make_pipe(tuned[n]), X_train, y_train, cv=cv, n_jobs=1)
             for n in ["Ridge", "Decision Tree", "XGBoost"]}
seg = pd.concat([error_table(n, y_train, p) for n, p in oof_preds.items()], ignore_index=True)
seg = seg[seg["bucket"] != "all"]  # overall numbers are already in results_tuned.csv
print(seg.round(1).to_string(index=False))
seg.to_csv(OUT + "results_segments.csv", index=False)
print(f"Saved {OUT}results_segments.csv")

# Step 9: Error analysis on actual examples - the 20 worst-predicted claims (tuned XGBoost).
# Reuses the out-of-fold predictions above, so nothing is retrained.
print("\n=== 20 worst-predicted claims (tuned XGBoost, out-of-fold) ===")
errors = pd.DataFrame({
    "id": df.loc[y_train.index, "id"].to_numpy(),
    "actual": y_train.to_numpy(),
    "predicted": oof_preds["XGBoost"],
    "bucket": bucket_of(y_train).to_numpy(),
})
errors["signed_err"] = errors["predicted"] - errors["actual"]
errors["abs_err"] = errors["signed_err"].abs()
worst = errors.nlargest(20, "abs_err")
print(worst.round(0).to_string(index=False))
n_under = int((worst["signed_err"] < 0).sum())
print(f"\n{n_under}/20 worst claims are under-predictions; "
      f"{int((worst['bucket'] == 'top 10%').sum())}/20 are in the top-10% bucket. "
      f"These 20 claims are {worst['abs_err'].sum() / errors['abs_err'].sum():.1%} "
      f"of total absolute error.")
worst.to_csv(OUT + "results_worst20.csv", index=False)
print(f"Saved {OUT}results_worst20.csv")

# Step 10: FINAL test-set evaluation. Runs ONLY with FINAL=1, once every choice above
# is frozen. Models are refit on the training split and scored once on the test split.
if FINAL:
    print("\n=== FINAL TEST-SET EVALUATION (run once, all choices frozen) ===")
    test_rows = []
    for name, model in tuned.items():
        pipe = make_pipe(clone(model)).fit(X_train, y_train)
        test_rows.append(error_table(name, y_test, pipe.predict(X_test)))
    test = pd.concat(test_rows, ignore_index=True)
    print(test.round(1).to_string(index=False))
    test.to_csv(OUT + "results_test.csv", index=False)
    print(f"Saved {OUT}results_test.csv")
else:
    print("\nTest split not used (run with FINAL=1 for the one-time final evaluation).")

print(f"\nTotal runtime: {(time.time() - script_start) / 60:.1f} min")
