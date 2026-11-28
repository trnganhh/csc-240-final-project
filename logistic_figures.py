#!/usr/bin/env python3
"""
Figures for the logistic regression section (Navya).
Reads results/ and writes figures/. Run fit_logistic.py first:
    python fit_logistic.py
    python logistic_figures.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path


# Paths are relative to THIS file (the repo root), so it works from any folder.
REPO = Path(__file__).resolve().parent
RESULTS = REPO / "results"
FIG = REPO / "figures"
FIG.mkdir(exist_ok=True)




def need(name):
    """Locate a results file, or explain what is missing and skip the figure."""
    found = RESULTS / name
    if not found.exists():
        print(f"  skipping: {found} not found")
        print(f"            run fit_logistic.py first -- it writes this file")
        return None
    return found




def n_births(year):
    """Number of births in the repo's cleaned file for a year (no hard-coding,
    so the figure always matches the data the models were fitted on)."""
    path = REPO / "clean" / f"natality_{year}.parquet"
    return len(pd.read_parquet(path, columns=["preterm"]))


BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
SURFACE = "#fcfcfb"
GRID = "#e5e4e0"


plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
})




def headline(ax, title, subtitle):
    """Title and subtitle at fixed point offsets above the axes."""
    ax.annotate(title, xy=(0, 1), xycoords="axes fraction",
                xytext=(0, 40), textcoords="offset points",
                fontsize=12.5, color=INK, va="bottom", ha="left")
    ax.annotate(subtitle, xy=(0, 1), xycoords="axes fraction",
                xytext=(0, 10), textcoords="offset points",
                fontsize=8.5, color=MUTED, va="bottom", ha="left")




# ---------------------------------------------------------------- figure 1
def forest_plot():
    f = need("odds_ratios_model2.csv")
    if f is None:
        return
    df = pd.read_csv(f)
    df = df[df.model == "Model 2a (pre-pregnancy)"]
    # drop the missing-data indicators: they are bookkeeping, not findings
    df = df[~df.variable.str.contains("missing")].copy()
    df = df.sort_values("odds_ratio")


    n = len(df)
    fig, ax = plt.subplots(figsize=(8.4, 0.30 * n + 1.3))
    y = np.arange(n)


    ax.axvline(1.0, color=MUTED, lw=1, zorder=1)
    ax.hlines(y, df.ci_low, df.ci_high, color=BLUE, lw=2,
              alpha=.85, zorder=2)
    ax.scatter(df.odds_ratio, y, s=34, color=BLUE, zorder=3,
               edgecolor=SURFACE, linewidth=1.4)


    ax.set_yticks(y)
    ax.set_yticklabels(df.term, fontsize=9, color=INK)
    ax.set_xscale("log")
    ticks = [0.7, 1, 1.5, 2, 3, 4]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_xlim(0.62, 4.6)
    ax.set_ylim(-0.8, n - 0.2)
    ax.set_xlabel("Adjusted odds ratio (log scale)", color=INK2)
    ax.xaxis.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)


    # value labels, since this is one series and the numbers matter
    for yi, (orv, lo, hi) in enumerate(zip(df.odds_ratio, df.ci_low, df.ci_high)):
        ax.text(4.75, yi, f"{orv:.2f}  ({lo:.2f}–{hi:.2f})",
                va="center", fontsize=8, color=INK2)


    headline(ax, "Adjusted odds of preterm birth, pre-pregnancy factors",
             f"Singleton births to US residents, 2024 (n = {n_births(2024):,}). "
             "Reference groups: age 25–29,\nnormal BMI, non-Hispanic White, "
             "high-school graduate. Bars are 95% CIs.")
    ax.text(1.0, -0.055, "← lower risk    higher risk →", transform=ax.transAxes,
            ha="right", fontsize=8.5, color=MUTED)


    fig.tight_layout()
    fig.savefig(FIG / "fig1_odds_ratios.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("fig1_odds_ratios.png")




# ---------------------------------------------------------------- figure 2
def roc_plot():
    f, g = need("roc_curves_2025.csv"), need("model_performance.csv")
    if f is None or g is None:
        return
    df = pd.read_csv(f)
    perf = pd.read_csv(g)
    perf = perf[perf.data == "2025 (test)"].set_index("model")


    show = [("Model 1b (age categorical)", "Age only", ORANGE),
            ("Model 2a (pre-pregnancy)", "Pre-pregnancy profile", BLUE),
            ("Model 2b (+ prenatal care)", "+ prenatal care timing", AQUA)]


    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(.66, .615, "no better than chance", color=MUTED, fontsize=8,
            rotation=36, rotation_mode="anchor", ha="center", va="top")


    for key, name, colour in show:
        c = df[df.model == key]
        ax.plot(c.fpr, c.tpr, color=colour, lw=2.2, zorder=3,
                solid_capstyle="round")


    # legend in the empty lower-right corner: the two best curves nearly
    # coincide, so labels on the lines themselves would overlap
    for row, (key, name, colour) in enumerate(reversed(show)):
        auc = perf.loc[key, "roc_auc"]
        ybase = 0.185 - row * 0.062
        ax.plot([0.30, 0.375], [ybase, ybase], color=colour, lw=2.6,
                solid_capstyle="round", zorder=5,
                transform=ax.transAxes, clip_on=False)
        ax.text(0.395, ybase, f"{name}", transform=ax.transAxes,
                fontsize=9, color=INK, va="center")
        ax.text(1.0, ybase, f"AUC {auc:.3f}", transform=ax.transAxes,
                fontsize=9, color=INK2, va="center", ha="right")


    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate", color=INK2)
    ax.set_ylabel("True positive rate", color=INK2)
    ax.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")
    headline(ax, "Discrimination on held-out 2025 births",
             f"Models fitted on 2024 only (n = {n_births(2025):,} tested).")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_roc_2025.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("fig2_roc_2025.png")




# ---------------------------------------------------------------- figure 3
def decile_plot():
    f = need("risk_deciles_2025.csv")
    if f is None:
        return
    df = pd.read_csv(f)
    d = df[df.model == "Model 2a (pre-pregnancy)"].copy()
    base = (df[df.model == "Model 2a (pre-pregnancy)"].observed *
            df[df.model == "Model 2a (pre-pregnancy)"].n).sum() / d.n.sum()


    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    x = np.arange(len(d))
    ax.bar(x, d.observed * 100, width=.74, color=BLUE, zorder=3,
           linewidth=1.6, edgecolor=SURFACE)
    ax.axhline(base * 100, color=ORANGE, lw=2, zorder=4)
    ax.text(len(d) - .4, base * 100 + .35, f"overall rate {base*100:.1f}%",
            color=ORANGE, fontsize=9, ha="right", fontweight="bold")


    for xi, v in zip(x, d.observed * 100):
        ax.text(xi, v + .25, f"{v:.1f}", ha="center", fontsize=8.5, color=INK2)


    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}" for i in d.decile])
    ax.set_xlabel("Predicted-risk tenth  (1 = lowest risk, 10 = highest)", color=INK2)
    ax.set_ylabel("Observed preterm births (%)", color=INK2)
    ax.yaxis.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    ax.set_ylim(0, max(d.observed * 100) * 1.18)
    headline(ax, "Does the predicted risk hold up? 2025 births by risk tenth",
             "Pre-pregnancy model. Women it ranks highest are about "
             f"{d.observed.iloc[-1]/d.observed.iloc[0]:.1f}× more likely to deliver preterm than\n"
             "those it ranks lowest — real signal, but far from individual prediction.")
    fig.tight_layout()

    fig.savefig(FIG / "fig3_risk_deciles.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("fig3_risk_deciles.png")




if __name__ == "__main__":
    forest_plot()
    roc_plot()
    decile_plot()
    made = sorted(p.name for p in FIG.glob("*.png"))
    print(f"\nfigures in {FIG.resolve()}:")
    for m in made:
        print(f"   {m}")
    if not made:
        print("   none -- see the skip messages above")
