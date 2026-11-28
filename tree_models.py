"""
Decision Tree + Random Forest (Model 3) for preterm birth.

Built to line up with the logistic regression (fit_logistic.py):
  - same variables as LR Model 2a (pre-pregnancy) and Model 2b (+ prenatal care)
  - trained on 2024, tested on all of 2025
  - precision / recall / F1 flag the top 10% of predicted risk (as the LR does)
  - same output files and columns (model_performance.csv, roc_curves_2025.csv,
    risk_deciles_2025.csv), so the results can be merged into one table / plot

Questions answered
  H5  With the SAME variables as the logistic regression, does a more complex
      algorithm (tree / forest) predict better, and does it hold up on 2025?
  H6  Does adding total prenatal visits (PREVIS, leakage-prone) inflate
      apparent performance?

Design
  valid : 300,000 random 2024 births, held out
  train : the rest of 2024 (~3.2 million)
          hyper-parameters are tuned on an 800,000 subsample of it, scored on
          `valid`; the final model is then refit on all of `train`
  test  : ALL of 2025, touched once at the end

Run:    python tree_models.py                       (main run, ~1 hour)
        python tree_models.py --quick               (small samples, ~2 min)
        python tree_models.py --features extended   (22-variable model)
Output: results/tree_models/   (extended -> results/tree_models_extended/)
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.tree import DecisionTreeClassifier, plot_tree

SEED = 240
TARGET = "preterm"

# 1.  FEATURES
# Trees get the SAME variables as the logistic regression. Only the encoding
# differs: age and BMI stay continuous (the LR has to bin them because it can
# only fit straight lines; a tree finds the U / J shape by itself), and
# missing values stay NaN (sklearn >= 1.4 trees split on missingness, which
# does the job of the LR's median-fill + missing-indicator columns).

# LR Model 2a: things known before the pregnancy
MODEL_2A = [
    "mother_age",            # LR: age_group
    "bmi",                   # LR: bmi_group
    "education",             # ordered 1-8, so one column is enough for a tree
    "smoked_before", "hypertension_prepreg", "diabetes_prepreg",
    "prior_preterm", "prior_cesarean", "infertility_treatment", "first_baby",
    "height_in", "prior_terminations",
]                            # + race_hispanic, one-hot (see build_X)

# extended set (secondary analysis): 2a plus everything else that is known
# early, plus the engineered cumulative risk count
EXTENDED = MODEL_2A + [
    "married", "smoked_during", "cigs_before", "prior_births", "prior_deaths",
    "months_since_last_birth", "prenatal_first_tri", "no_prenatal_care",
]

RACE_CODES = {1: "nh_white", 2: "nh_black", 3: "nh_aian", 4: "nh_asian",
              5: "nh_nhopi", 6: "nh_multi", 7: "hispanic"}
CARE_LEVELS = ["none", "first", "second", "third", "unknown"]
LEAKY = "prenatal_visits"


def prenatal_care_start(df):
    "Same 5 levels as the LR's prepare(): none / first / second / third / unknown."
    m = pd.to_numeric(df["prenatal_start_month"], errors="coerce")
    care = pd.Series("unknown", index=df.index, dtype="object")
    care[m == 0] = "none"
    care[m.between(1, 3)] = "first"
    care[m.between(4, 6)] = "second"
    care[m.between(7, 10)] = "third"
    return care


def risk_count(df):
    """Engineered feature (proposal: 'cumulative risk indicators'): how many
    of 6 established, pre-pregnancy risk factors the mother has. Built only
    from leakage-free variables; an unknown factor counts as 0."""
    flags = [
        (df["mother_age"] < 20) | (df["mother_age"] >= 35),
        df["bmi"] >= 30,
        df["smoked_before"] == 1,
        df["hypertension_prepreg"] == 1,
        df["diabetes_prepreg"] == 1,
        df["prior_preterm"] == 1,
    ]
    return sum(f.fillna(False).astype("float32") for f in flags)


def build_X(df, variant):
    """variant: '2a', '2b', '2a+PREVIS', 'extended', 'extended+PREVIS'."""
    base = EXTENDED if variant.startswith("extended") else MODEL_2A
    X = df[base].astype("float32")
    for code, name in RACE_CODES.items():
        X[f"race_{name}"] = (df["race_hispanic"] == code).astype("float32")
        X.loc[df["race_hispanic"].isna(), f"race_{name}"] = np.nan
    if variant.startswith("extended"):
        X["risk_count"] = risk_count(df)
    if variant == "2b":
        care = prenatal_care_start(df)
        for level in CARE_LEVELS:
            X[f"prenatal_care_{level}"] = (care == level).astype("float32")
    if variant.endswith("+PREVIS"):
        X[LEAKY] = df[LEAKY].astype("float32")
    return X


VARIANTS = {
    "main": {"2a": "2a (pre-pregnancy)",
             "2b": "2b (+ prenatal care)",
             "2a+PREVIS": "2a + PREVIS (leakage)"},
    "extended": {"extended": "extended (22 variables)",
                 "extended+PREVIS": "extended + PREVIS (leakage)"},
}


def load(args):
    cols = sorted(set(EXTENDED) | {"race_hispanic", "prenatal_start_month",
                                    LEAKY, TARGET})
    d24 = pd.read_parquet("clean/natality_2024.parquet", columns=cols)
    d25 = pd.read_parquet("clean/natality_2025.parquet", columns=cols)
    shuffled = d24.sample(frac=1.0, random_state=SEED)
    if args.quick:
        valid = shuffled.iloc[:30_000]
        train = shuffled.iloc[30_000:90_000]
        test = d25.sample(100_000, random_state=SEED)
    else:
        valid = shuffled.iloc[:300_000]
        train = shuffled.iloc[300_000:]
        test = d25
    print(f"train {len(train):,} (2024)  valid {len(valid):,} (2024)  "
          f"test {len(test):,} (2025)")
    print(f"preterm rate  train {train[TARGET].mean():.2%}  "
          f"valid {valid[TARGET].mean():.2%}  test {test[TARGET].mean():.2%}")
    return train, valid, test


# 2.  METRICS  (same columns as the LR's evaluate())
# Preterm is ~9% of births, so accuracy is useless. ROC-AUC, PR-AUC and Brier
# need no threshold. For precision / recall / F1 we follow the LR: flag the
# 10% of mothers with the highest predicted risk. The cut-off is the 90th
# percentile of predictions on the held-out 2024 valid set (not on training
# rows: a forest's predictions on its own training data are over-confident),
# and that same cut-off is applied to 2025.

def evaluate(name, p, y, threshold):
    pred = (p >= threshold).astype(int)
    return {"model": name,
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "threshold": threshold,
            "base_rate": y.mean()}


# 3.  MODELS + TUNING  (tuned on the 2024 valid set, by ROC-AUC)

def dt(**p):
    return DecisionTreeClassifier(random_state=SEED, **p)


def rf(n_estimators=200, **p):
    return RandomForestClassifier(n_estimators=n_estimators, max_features="sqrt",
                                  max_samples=0.5, n_jobs=-1,
                                  random_state=SEED, **p)


DT_GRID = [{"max_depth": d, "min_samples_leaf": l}
           for d in (4, 6, 8, 10, 14) for l in (100, 500)]
RF_GRID = [{"max_depth": d, "min_samples_leaf": l, "n_estimators": 100}
           for d in (10, 16, None) for l in (50, 200)]


def tune(make, grid, Xtr, ytr, Xva, yva, label):
    best, best_auc, log = None, -1, []
    for params in grid:
        t = time.time()
        m = make(**params).fit(Xtr, ytr)
        auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        log.append({**params, "valid_auc": round(auc, 4)})
        print(f"  {label} {params}  valid AUC {auc:.4f}  ({time.time()-t:.0f}s)",
              flush=True)
        if auc > best_auc:
            best, best_auc = params, auc
    return best, log


# 4.  MAIN

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--features", choices=["main", "extended"], default="main")
    args = ap.parse_args()
    out = Path("results/tree_models" if args.features == "main"
               else "results/tree_models_extended")
    out.mkdir(parents=True, exist_ok=True)

    train, valid, test = load(args)
    ytr, yva, yte = (d[TARGET].to_numpy(int) for d in (train, valid, test))
    n_tune = min(len(train), 60_000 if args.quick else 800_000)
    tune_idx = np.random.default_rng(SEED).choice(len(train), n_tune, replace=False)

    rows, curves, deciles, tuning, models, test_preds = [], [], [], {}, {}, {}
    for variant, label in VARIANTS[args.features].items():
        Xtr, Xva, Xte = (build_X(d, variant) for d in (train, valid, test))
        Xtune, ytune = Xtr.iloc[tune_idx], ytr[tune_idx]

        print(f"\n=== {label}: {Xtr.shape[1]} model inputs ===")
        p_dt, tuning[f"Decision tree {label}"] = tune(dt, DT_GRID, Xtune, ytune,
                                                      Xva, yva, "DT")
        p_rf, tuning[f"Random forest {label}"] = tune(rf, RF_GRID, Xtune, ytune,
                                                      Xva, yva, "RF")
        p_rf = {**p_rf, "n_estimators": 300}     # final forest: more trees

        for algo, make, params in (("Decision tree", dt, p_dt),
                                   ("Random forest", rf, p_rf)):
            name = f"{algo} {label}"
            t = time.time()
            m = make(**params).fit(Xtr, ytr)     # refit on all of train
            pva = m.predict_proba(Xva)[:, 1]
            pte = m.predict_proba(Xte)[:, 1]
            cut = float(np.quantile(pva, 0.90))
            for data, y, p in (("2024 (valid)", yva, pva), ("2025 (test)", yte, pte)):
                rows.append({**evaluate(name, p, y, cut), "data": data})
            print(f"  final {name}: {params}  fit+predict {time.time()-t:.0f}s  "
                  f"AUC 2024-valid {rows[-2]['roc_auc']:.4f}  "
                  f"2025-test {rows[-1]['roc_auc']:.4f}", flush=True)

            fpr, tpr, _ = roc_curve(yte, pte)
            keep = np.linspace(0, len(fpr) - 1, min(1500, len(fpr))).astype(int)
            curves.append(pd.DataFrame({"model": name, "fpr": fpr[keep],
                                        "tpr": tpr[keep]}))
            dec = pd.DataFrame({"p": pte, "y": yte})
            dec["decile"] = pd.qcut(dec["p"].rank(method="first"), 10,
                                    labels=range(1, 11))
            g = dec.groupby("decile", observed=True).agg(
                predicted=("p", "mean"), observed=("y", "mean"),
                n=("y", "size")).reset_index()
            g.insert(0, "model", name)
            deciles.append(g)
            models[name] = (m, variant)
            test_preds[name] = pte

    # ---- tables (same layout as the LR's files)
    perf = pd.DataFrame(rows)[["model", "data", "roc_auc", "pr_auc", "brier",
                               "precision", "recall", "f1", "threshold",
                               "base_rate"]]
    perf.to_csv(out / "model_performance.csv", index=False)
    pd.concat(curves).to_csv(out / "roc_curves_2025.csv", index=False)
    pd.concat(deciles).to_csv(out / "risk_deciles_2025.csv", index=False)
    with open(out / "tuning.json", "w") as f:
        json.dump(tuning, f, indent=2, default=str)
    print("\n" + perf.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---- H6 leakage table
    te = perf[perf.data == "2025 (test)"].set_index("model")
    labels = list(VARIANTS[args.features].values())
    base_label, leak_label = labels[0], labels[-1]     # without / with PREVIS
    leak = pd.DataFrame({
        algo: {"auc_without": te.loc[f"{algo} {base_label}", "roc_auc"],
               "auc_with_PREVIS": te.loc[f"{algo} {leak_label}", "roc_auc"],
               "pr_auc_without": te.loc[f"{algo} {base_label}", "pr_auc"],
               "pr_auc_with_PREVIS": te.loc[f"{algo} {leak_label}", "pr_auc"]}
        for algo in ("Decision tree", "Random forest")}).T
    leak["auc_gain"] = leak.auc_with_PREVIS - leak.auc_without
    leak.round(4).to_csv(out / "leakage_h6.csv")
    print("\nH6 leakage (2025 test)\n", leak.round(4).to_string())

    # ---- figures
    plot_curves(test_preds, yte, out)
    plot_importance(models, test, yte, args, out, base_label)
    plot_small_tree(train, ytr, out, list(VARIANTS[args.features])[0])
    print(f"\nAll outputs in {out.resolve()}")


# 5.  FIGURES

ALGO_COLOR = {"Decision tree": "#f47230", "Random forest": "#257de0"}


def style(name):
    algo = "Random forest" if name.startswith("Random") else "Decision tree"
    ls = "--" if "PREVIS" in name else (":" if "2b" in name else "-")
    return dict(color=ALGO_COLOR[algo], lw=2, ls=ls)


def plot_curves(preds, y, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in preds.items():
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name}  (AUC {roc_auc_score(y, p):.3f})",
                     **style(name))
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec,
                     label=f"{name}  (AP {average_precision_score(y, p):.3f})",
                     **style(name))
    axes[0].plot([0, 1], [0, 1], color="#bbbbbb", lw=1)
    axes[1].axhline(y.mean(), color="#bbbbbb", lw=1)
    axes[0].set(title="ROC curve - 2025 test set", xlabel="False positive rate",
                ylabel="True positive rate")
    axes[1].set(title="Precision-recall curve - 2025 test set", xlabel="Recall",
                ylabel="Precision")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7.5, frameon=False)
    fig.text(0.5, -0.02, "Solid = pre-pregnancy variables   dotted = + prenatal "
             "care timing   dashed = + total prenatal visits (leakage, H6)",
             ha="center", fontsize=9, color="#666666")
    fig.tight_layout()
    fig.savefig(out / "roc_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_importance(models, test, y, args, out, base_label):
    """Permutation importance on the 2025 test set: how much ROC-AUC drops
    when one feature is shuffled. Unlike the built-in impurity importance,
    this is not biased toward continuous features like age / BMI."""
    n = 20_000 if args.quick else 60_000
    idx = np.random.default_rng(SEED).choice(len(test), n, replace=False)
    m, variant = models[f"Random forest {base_label}"]
    X = build_X(test.iloc[idx], variant)
    print("\nPermutation importance (random forest) ...", flush=True)
    r = permutation_importance(m, X, y[idx], scoring="roc_auc", n_repeats=3,
                               random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": X.columns, "auc_drop": r.importances_mean,
                        "std": r.importances_std,
                        "impurity_importance": m.feature_importances_})
    imp = imp.sort_values("auc_drop", ascending=False)
    imp.to_csv(out / "feature_importance_rf.csv", index=False)

    top = imp.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top.feature, top.auc_drop, xerr=top["std"], color="#257de0",
            height=0.6, error_kw={"ecolor": "#666666", "lw": 1})
    ax.set(title=f"Random forest {base_label}: permutation importance (2025)",
           xlabel="Drop in ROC-AUC when the feature is shuffled")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "feature_importance_rf.png", dpi=150)
    plt.close(fig)


def plot_small_tree(train, y, out, variant):
    """A depth-3 tree is too weak to compete, but it is readable: it shows
    which splits the data finds first. Good for the slides."""
    X = build_X(train, variant)
    m = DecisionTreeClassifier(max_depth=3, min_samples_leaf=500,
                               random_state=SEED).fit(X, y)
    fig, ax = plt.subplots(figsize=(18, 7))
    plot_tree(m, feature_names=list(X.columns), class_names=["term", "preterm"],
              filled=True, proportion=True, impurity=False, rounded=True,
              fontsize=9, ax=ax)
    ax.set_title("Depth-3 decision tree (2024 training data) - "
                 "'value' = [share term, share preterm]")
    fig.savefig(out / "decision_tree_depth3.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
