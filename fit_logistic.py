#!/usr/bin/env python3
"""
LOGISTIC REGRESSION: preterm birth  (Navya)
  Model 1a  age only, age entered as a straight line  (the naive baseline)
  Model 1b  age only, age entered as categories       (the fair baseline)
  Model 2   full maternal profile


Trained on 2024, tested on 2025. Nothing is ever fitted on 2025.

Data: the cleaned files in this repo, clean/natality_2024.parquet and
clean/natality_2025.parquet (made by clean_data.py: US residents, singletons,
known gestational age). Run from the repo root:  python fit_logistic.py


Outputs (written to results/):
  odds_ratios_model2.csv    adjusted ORs with 95% CIs
  odds_ratios_model1.csv    unadjusted ORs for age alone
  model_performance.csv     AUC / PR-AUC / Brier etc. for all models
"""


import numpy as np
import pandas as pd
from pathlib import Path


from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)




# The repo's cleaned data, found relative to THIS file, so the script works
# no matter which folder it is launched from.
REPO = Path(__file__).resolve().parent
DATA = REPO / "clean"
OUT = REPO / "results"
OUT.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# features -- pre-pregnancy and early-pregnancy only.
# prenatal_visits / weight_gain / gestational hypertension are deliberately
# EXCLUDED: they accumulate with, or are caused by, how long the pregnancy
# lasted. They belong to the leakage experiment (H6), not here.
# ---------------------------------------------------------------------------
CATEGORICAL = [
    "age_group",          # U-shaped, so categories not a straight line
    "bmi_group",          # J-shaped, same reason
    "race_hispanic",
    "education",
    "prenatal_care_start",   # built in prepare(); one variable, no gaps
]
BINARY = [
    "smoked_before",
    "hypertension_prepreg",
    "diabetes_prepreg",
    "prior_preterm",
    "prior_cesarean",
    "infertility_treatment",
    "first_baby",
]
CONTINUOUS = ["height_in", "prior_terminations"]


# reference groups: the OR for every other level is relative to these
REFERENCE = {
    "age_group": "25-29",          # lowest-risk age band
    "bmi_group": "normal",
    "race_hispanic": 1,            # non-Hispanic White
    "education": 3,                # high school graduate
    "prenatal_care_start": "first",
}


READABLE = {
    "smoked_before": "Smoked before pregnancy",
    "hypertension_prepreg": "Pre-pregnancy hypertension",
    "diabetes_prepreg": "Pre-pregnancy diabetes",
    "prior_preterm": "Previous preterm birth",
    "prior_cesarean": "Previous cesarean",
    "infertility_treatment": "Infertility treatment",
    "first_baby": "First birth",
    "height_in": "Height (per inch)",
    "prior_terminations": "Prior terminations (per one)",
    "mother_age": "Maternal age (per year)",
}




RACE = {1: "non-Hispanic White", 2: "non-Hispanic Black", 3: "non-Hispanic AIAN",
        4: "non-Hispanic Asian", 5: "non-Hispanic NHOPI",
        6: "non-Hispanic multiracial", 7: "Hispanic"}
EDUC = {1: "8th grade or less", 2: "some high school", 3: "high school graduate",
        4: "some college", 5: "associate degree", 6: "bachelor's degree",
        7: "master's degree", 8: "doctorate/professional"}




def label(name):
    if name in READABLE:
        return READABLE[name]
    for prefix, lookup, word in (("race_hispanic_", RACE, "Race"),
                                 ("education_", EDUC, "Education")):
        if name.startswith(prefix) and not name.endswith("missing"):
            try:
                return f"{word}: {lookup[int(float(name[len(prefix):]))]}"
            except (ValueError, KeyError):
                pass
    if name.startswith("prenatal_care_start_"):
        return {"none": "Prenatal care: none at all",
                "second": "Prenatal care: began 2nd trimester",
                "third": "Prenatal care: began 3rd trimester",
                "unknown": "Prenatal care: not recorded"}.get(
                    name[len("prenatal_care_start_"):], name)
    if name.startswith("age_group_"):
        return f"Age {name.split('_')[-1]}"
    if name.startswith("bmi_group_"):
        return f"BMI {name.split('bmi_group_')[-1].replace('_', ' ')}"
    if name.endswith("_missing"):
        return f"[{name[:-8]} missing]"
    return name




def prepare(df):
    """
    Collapse month-care-began into ONE categorical with no missing gap:
        none / first / second / third / unknown
    Previously "no care" and "unknown trimester" overlapped, which split the
    same women across two terms and inflated both.
    """
    m = pd.to_numeric(df["prenatal_start_month"], errors="coerce")
    care = pd.Series("unknown", index=df.index, dtype="object")
    care[m == 0] = "none"
    care[m.between(1, 3)] = "first"
    care[m.between(4, 6)] = "second"
    care[m.between(7, 10)] = "third"
    df = df.copy()
    df["prenatal_care_start"] = care
    return df




def load(year):
    """Read the repo's cleaned parquet file for one year."""
    path = DATA / f"natality_{year}.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"\nCould not find {path}\n"
            f"It is committed in the repo -- run `git pull`, or run "
            f"clean_data.py to rebuild it from the raw CDC files."
        )
    print(f"  reading {path}")
    df = pd.read_parquet(path)
    print(f"  {year}: {len(df):,} rows, preterm {df.preterm.mean():.2%}")
    return prepare(df)




def design_matrix(df, columns, medians=None):
    """Build an explicit, named design matrix so the ORs are readable.

    Missing numbers are filled with the median. Pass `medians` (from the 2024
    training data) when building the 2025 test matrix, so the test year is
    filled with training values, never with its own."""
    parts = []
    for col in columns:
        if col in CATEGORICAL:
            values = df[col].astype("object")
            levels = [v for v in sorted(values.dropna().unique())
                      if v != REFERENCE[col]]
            for lev in levels:
                parts.append(pd.Series((values == lev).astype(float),
                                       name=f"{col}_{lev}"))
            if values.isna().any():
                parts.append(pd.Series(values.isna().astype(float),
                                       name=f"{col}_missing"))
        else:
            s = pd.to_numeric(df[col], errors="coerce").astype(float)
            if s.isna().any():
                parts.append(pd.Series(s.isna().astype(float), name=f"{col}_missing"))
                fill = medians[col] if medians is not None else s.median()
                s = s.fillna(fill)
            parts.append(pd.Series(s.values, name=col))
    X = pd.concat(parts, axis=1).astype("float32")
    X.index = range(len(df))
    return X




def odds_ratio_table(model, X, p_hat, note=""):
    """
    Odds ratios with 95% CIs, straight from the fitted model.


    The standard errors come from the usual logistic information matrix,
    var(beta) = (X' W X)^-1 with W = diag(p(1-p)). We accumulate X'WX in
    chunks, so this needs a 46x46 matrix in memory instead of another full
    copy of 3.5 million rows. Same answer as statsmodels, far less RAM.
    """
    from scipy import stats


    names = ["intercept"] + list(X.columns)
    beta = np.concatenate([model.intercept_, model.coef_[0]])
    k = len(names)


    XtWX = np.zeros((k, k), dtype=np.float64)
    step = 200_000
    for i in range(0, len(X), step):
        block = X.iloc[i:i + step].to_numpy(dtype=np.float64)
        block = np.column_stack([np.ones(len(block)), block])   # intercept
        w = p_hat[i:i + step] * (1.0 - p_hat[i:i + step])
        XtWX += block.T @ (block * w[:, None])


    cov = np.linalg.pinv(XtWX)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    z = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0)
    pval = 2 * stats.norm.sf(np.abs(z))


    out = pd.DataFrame({
        "term": [label(n) for n in names],
        "variable": names,
        "odds_ratio": np.exp(beta),
        "ci_low": np.exp(beta - 1.96 * se),
        "ci_high": np.exp(beta + 1.96 * se),
        "p_value": pval,
    })
    out = out[out.variable != "intercept"].copy()
    out = out.sort_values("odds_ratio", ascending=False).reset_index(drop=True)
    if note:
        out.insert(0, "model", note)
    return out




def evaluate(name, p, y, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "model": name,
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "threshold": threshold,
        "base_rate": y.mean(),
    }




def main():
    print("loading 2024 (training year)")
    train = load(2024)
    y_tr = train["preterm"].astype(int).to_numpy()
    # training-year medians, reused to fill gaps in the 2025 test year
    medians = {c: pd.to_numeric(train[c], errors="coerce").median()
               for c in BINARY + CONTINUOUS + ["mother_age"]}


    # Model 2a: things known BEFORE the pregnancy -- nothing truncated by it
    cols2a = [c for c in CATEGORICAL if c != "prenatal_care_start"] + BINARY + CONTINUOUS
    # Model 2b: adds when prenatal care began. Careful: you cannot begin care
    # in month 8 of a pregnancy that ended at month 7, so this variable is
    # partly cut off by the outcome. Compare 2a and 2b before trusting it.
    cols2b = cols2a + ["prenatal_care_start"]


    X1a_tr = design_matrix(train, ["mother_age"])
    X1b_tr = design_matrix(train, ["age_group"])
    X2a_tr = design_matrix(train, cols2a)
    X2b_tr = design_matrix(train, cols2b)
    del train                      # free ~1 GB before fitting


    fits = {}


    print("\nfitting Model 1a (age as a straight line)")
    m1a = LogisticRegression(penalty=None, max_iter=1000).fit(X1a_tr, y_tr)
    p1a = m1a.predict_proba(X1a_tr)[:, 1]
    or1a = odds_ratio_table(m1a, X1a_tr, p1a, note="Model 1a (age linear)")
    fits["Model 1a (age linear)"] = (m1a, ["mother_age"], p1a)


    print("fitting Model 1b (age as categories)")
    m1b = LogisticRegression(penalty=None, max_iter=1000).fit(X1b_tr, y_tr)
    p1b = m1b.predict_proba(X1b_tr)[:, 1]
    or1b = odds_ratio_table(m1b, X1b_tr, p1b, note="Model 1b (age categorical)")
    fits["Model 1b (age categorical)"] = (m1b, ["age_group"], p1b)


    print(f"fitting Model 2a (pre-pregnancy only, {X2a_tr.shape[1]} terms)")
    m2a = LogisticRegression(penalty=None, max_iter=3000).fit(X2a_tr, y_tr)
    p2a = m2a.predict_proba(X2a_tr)[:, 1]
    print("  computing standard errors")
    or2a = odds_ratio_table(m2a, X2a_tr, p2a, note="Model 2a (pre-pregnancy)")
    fits["Model 2a (pre-pregnancy)"] = (m2a, cols2a, p2a)


    print(f"fitting Model 2b (+ prenatal care, {X2b_tr.shape[1]} terms)")
    m2b = LogisticRegression(penalty=None, max_iter=3000).fit(X2b_tr, y_tr)
    p2b = m2b.predict_proba(X2b_tr)[:, 1]
    print("  computing standard errors")
    or2b = odds_ratio_table(m2b, X2b_tr, p2b, note="Model 2b (+ prenatal care)")
    fits["Model 2b (+ prenatal care)"] = (m2b, cols2b, p2b)


    train_columns = {"Model 1a (age linear)": X1a_tr.columns,
                     "Model 1b (age categorical)": X1b_tr.columns,
                     "Model 2a (pre-pregnancy)": X2a_tr.columns,
                     "Model 2b (+ prenatal care)": X2b_tr.columns}
    cuts = {name: np.quantile(pp, 0.90) for name, (_, _, pp) in fits.items()}


    results, curves, deciles = [], [], []
    for name, (model, cols, pp) in fits.items():
        r = evaluate(name, pp, y_tr, cuts[name])
        r["data"] = "2024 (train)"
        results.append(r)


    del X1a_tr, X1b_tr, X2a_tr, X2b_tr, p1a, p1b, p2a, p2b, y_tr


    # ---- only now load the test year ----
    print("\nloading 2025 (test year, never fitted on)")
    test = load(2025)
    y_te = test["preterm"].astype(int).to_numpy()
    for name, (model, cols, _) in fits.items():
        Xte = design_matrix(test, cols, medians).reindex(
            columns=train_columns[name], fill_value=0.0).astype("float32")
        pte = model.predict_proba(Xte)[:, 1]
        r = evaluate(name, pte, y_te, cuts[name])
        r["data"] = "2025 (test)"
        results.append(r)


        # ROC curve, thinned to ~1500 points so the file stays small
        fpr, tpr, _ = roc_curve(y_te, pte)
        keep = np.linspace(0, len(fpr) - 1, min(1500, len(fpr))).astype(int)
        curves.append(pd.DataFrame({"model": name, "fpr": fpr[keep], "tpr": tpr[keep]}))


        # observed preterm rate within each tenth of predicted risk
        dec = pd.DataFrame({"p": pte, "y": y_te})
        dec["decile"] = pd.qcut(dec["p"].rank(method="first"), 10, labels=range(1, 11))
        g = dec.groupby("decile", observed=True).agg(
            predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
        g.insert(0, "model", name)
        deciles.append(g)
        del Xte, pte
    del test


    perf = pd.DataFrame(results)[
        ["model", "data", "roc_auc", "pr_auc", "brier",
         "precision", "recall", "f1", "threshold", "base_rate"]]
    perf = perf.sort_values(["model", "data"]).reset_index(drop=True)


    pd.concat([or2a, or2b]).to_csv(OUT / "odds_ratios_model2.csv", index=False)
    pd.concat([or1a, or1b]).to_csv(OUT / "odds_ratios_model1.csv", index=False)
    perf.to_csv(OUT / "model_performance.csv", index=False)
    pd.concat(curves).to_csv(OUT / "roc_curves_2025.csv", index=False)
    pd.concat(deciles).to_csv(OUT / "risk_deciles_2025.csv", index=False)


    print("\n" + "=" * 78)
    print("PERFORMANCE")
    print("=" * 78)
    print(perf.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


    te = perf[perf.data == "2025 (test)"].set_index("model")
    g_lin = te.loc["Model 2a (pre-pregnancy)", "roc_auc"] - te.loc["Model 1a (age linear)", "roc_auc"]
    g_cat = te.loc["Model 2a (pre-pregnancy)", "roc_auc"] - te.loc["Model 1b (age categorical)", "roc_auc"]
    g_care = te.loc["Model 2b (+ prenatal care)", "roc_auc"] - te.loc["Model 2a (pre-pregnancy)", "roc_auc"]
    print("\nH5: does the full model beat age-only by 0.05 AUC, on 2025?")
    print(f"   Model 2a vs age linear      : +{g_lin:.4f}")
    print(f"   Model 2a vs age categorical : +{g_cat:.4f}   <- the fair comparison")
    print(f"   pre-registered target       : +0.0500")
    print(f"   verdict: {'MET' if g_cat >= 0.05 else 'NOT MET'}")
    print(f"\n   adding prenatal-care timing : +{g_care:.4f}")
    print("   (treat this gain with suspicion -- see the note below)")


    print("\n" + "=" * 78)
    print("MODEL 1: AGE ALONE (unadjusted)")
    print("=" * 78)
    for _, r in pd.concat([or1a, or1b]).iterrows():
        print(f"  {r['term']:<34} OR {r['odds_ratio']:>5.3f}  "
              f"({r['ci_low']:.3f}-{r['ci_high']:.3f})")


    print("\n" + "=" * 78)
    print("MODEL 2a: ADJUSTED ODDS RATIOS, PRE-PREGNANCY ONLY (2024)")
    print("=" * 78)
    for _, r in or2a.iterrows():
        flag = "" if r["p_value"] < 0.05 else "   (not significant)"
        print(f"  {r['term']:<36} OR {r['odds_ratio']:>5.2f}  "
              f"({r['ci_low']:.2f}-{r['ci_high']:.2f}){flag}")


    print("\n" + "=" * 78)
    print("PRENATAL CARE TIMING (Model 2b) -- READ THE CAVEAT")
    print("=" * 78)
    for _, r in or2b[or2b.variable.str.startswith("prenatal_care_start")].iterrows():
        print(f"  {r['term']:<36} OR {r['odds_ratio']:>5.2f}  "
              f"({r['ci_low']:.2f}-{r['ci_high']:.2f})")
    print("  A woman who delivers at 30 weeks cannot have begun care in month 8,")
    print("  so late initiation looks protective when it is really just a sign")
    print("  the pregnancy lasted. Report Model 2a as your main result.")


    print(f"\nsaved -> {OUT}/")
    print("\nNOTE: with n=3.5 million, nearly everything reaches statistical")
    print("significance. Judge these by the size of the odds ratio, not by p.")
    return 0




if __name__ == "__main__":
    # plain call, not raise SystemExit(...): in Jupyter a SystemExit makes the
    # cell show a red error marker even on a completely successful run
    main()
