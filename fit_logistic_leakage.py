#!/usr/bin/env python3
"""
H6 LEAKAGE EXPERIMENT for logistic regression.

Extends Navya's fit_logistic.py (Model 2a / 2b) with the leakage-prone
variables that grow with pregnancy length:

  Model 2a  pre-pregnancy only                          (clean)
  Model 2b  + prenatal care timing                      (mild leakage)
  Model 2c  2b + total prenatal visits    (PREVIS)
  Model 2d  2b + weight gain              (WTGAIN)
  Model 2e  2b + visits + weight gain                   (the slide's row)

2a and 2b are refit here only as a check: they should reproduce
results/model_performance.csv (2025 AUC 0.649 and 0.660).

Everything else is identical to fit_logistic.py: same design matrix, same
2024-median filling, unpenalized LR, trained on 2024, tested on 2025,
precision/recall/F1 at the top-10% cut-off of predicted risk in 2024.

Run from the repo root:  python fit_logistic_leakage.py
Output: results/logistic_leakage_h6.csv
"""

import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from fit_logistic import (BINARY, CATEGORICAL, CONTINUOUS, OUT, design_matrix,
                          evaluate, load)

LEAKY = ["prenatal_visits", "weight_gain"]

cols2a = [c for c in CATEGORICAL if c != "prenatal_care_start"] + BINARY + CONTINUOUS
cols2b = cols2a + ["prenatal_care_start"]
MODELS = {
    "Model 2a (pre-pregnancy)": cols2a,
    "Model 2b (+ prenatal care)": cols2b,
    "Model 2c (+ prenatal visits)": cols2b + ["prenatal_visits"],
    "Model 2d (+ weight gain)": cols2b + ["weight_gain"],
    "Model 2e (+ visits and weight gain)": cols2b + LEAKY,
}


def main():
    print("loading 2024 (training year) and 2025 (test year)")
    train, test = load(2024), load(2025)
    y_tr = train["preterm"].astype(int).to_numpy()
    y_te = test["preterm"].astype(int).to_numpy()
    medians = {c: pd.to_numeric(train[c], errors="coerce").median()
               for c in BINARY + CONTINUOUS + LEAKY}

    rows = []
    for name, cols in MODELS.items():
        t = time.time()
        X_tr = design_matrix(train, cols)
        model = LogisticRegression(penalty=None, max_iter=3000).fit(X_tr, y_tr)
        p_tr = model.predict_proba(X_tr)[:, 1]
        cut = np.quantile(p_tr, 0.90)            # top 10% risk, as in fit_logistic.py
        r = evaluate(name, p_tr, y_tr, cut)
        r["data"] = "2024 (train)"
        rows.append(r)

        X_te = design_matrix(test, cols, medians).reindex(
            columns=X_tr.columns, fill_value=0.0).astype("float32")
        p_te = model.predict_proba(X_te)[:, 1]
        r = evaluate(name, p_te, y_te, cut)
        r["data"] = "2025 (test)"
        rows.append(r)
        print(f"  {name:<38} 2025 AUC {r['roc_auc']:.4f}  PR-AUC {r['pr_auc']:.4f}"
              f"  ({time.time() - t:.0f}s)", flush=True)

        if "prenatal_visits" in cols or "weight_gain" in cols:
            coefs = pd.Series(model.coef_[0], index=X_tr.columns)
            for v in LEAKY:
                if v in coefs:
                    print(f"      OR per unit of {v}: {np.exp(coefs[v]):.3f}")
        del X_tr, X_te, p_tr, p_te

    perf = pd.DataFrame(rows)[["model", "data", "roc_auc", "pr_auc", "brier",
                               "precision", "recall", "f1", "threshold", "base_rate"]]
    perf.to_csv(OUT / "logistic_leakage_h6.csv", index=False)

    te = perf[perf.data == "2025 (test)"].set_index("model")["roc_auc"]
    base = te["Model 2a (pre-pregnancy)"]
    print("\n" + "=" * 70)
    print("H6: 2025 test ROC-AUC, change vs. the clean model (2a)")
    print("=" * 70)
    for name, auc in te.items():
        print(f"  {name:<38} {auc:.3f}   ({auc - base:+.3f})")
    print(f"\nsaved -> {OUT / 'logistic_leakage_h6.csv'}")


if __name__ == "__main__":
    main()
