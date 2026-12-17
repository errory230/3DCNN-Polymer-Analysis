"""Correlation of the predicted transfection score with in-vivo delivery (GFP+ % of splenic cDC1, cDC2 and macrophages).

Input: a tab- or comma-separated table, one row per polymer, with the columns
    cDC1, cDC2, Mac   measured GFP-positive cells (%) in the three cell types
    prediction        ensemble prediction (mean over models and conformer pairs)
    confident         True/False: inter-model range of the prediction <= 0.75 (computed upstream)
    experiment        (optional) experiment/day label; enables the day-adjusted and within-experiment analyses
A header-less 7-column file (cDC1, cDC2, Mac, prediction, high, low, confident) is also accepted.
No chemical structure is needed.

Reported for the pooled data and for the confident subset: Pearson r with two-sided p, Fisher-z 95 % CI,
Holm-adjusted p across the three cell types and, if `experiment` is given, the partial correlation adjusted for the
experiment (residuals after regressing both variables on experiment indicators) and the correlations within each experiment.

Usage:  python invivo_analysis.py invivo.tsv --out invivo_results.csv [--plot invivo.png]
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

CELLS = ["cDC1", "cDC2", "Mac"]


def read(path):
    sep = "\t" if open(path).readline().count("\t") >= 3 else ","
    first = open(path).readline().strip().split(sep)[0]
    try:
        float(first); header = None
    except ValueError:
        header = 0
    df = pd.read_csv(path, sep=sep, header=header)
    if header is None:
        df = df.iloc[:, :7]; df.columns = CELLS + ["prediction", "pred_high", "pred_low", "confident"]
    df["confident"] = df["confident"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
    return df


def corr(x, y, n_adj=0):
    """Pearson r, two-sided p and Fisher-z CI; n_adj = number of covariates partialled out (degrees-of-freedom correction)."""
    n = len(x); r = np.corrcoef(x, y)[0, 1]
    t = r * np.sqrt((n - 2 - n_adj) / (1 - r ** 2)); p = 2 * stats.t.sf(abs(t), n - 2 - n_adj)
    se = 1 / np.sqrt(n - 3 - n_adj); lo, hi = np.tanh(np.arctanh(r) + np.array([-1, 1]) * stats.norm.ppf(0.975) * se)
    return r, p, lo, hi


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1.0, run)
    return adj


def residualize(v, dummies):
    X = np.column_stack([np.ones(len(v)), dummies]); beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    return v - X @ beta


def analyse(df, label):
    rows = []
    for c in CELLS:
        r, p, lo, hi = corr(df[c].values, df["prediction"].values)
        rows.append(dict(subset=label, analysis="correlation", cell=c, n=len(df), r=r, ci_low=lo, ci_high=hi, p=p))
    adj = holm([r["p"] for r in rows])
    for r_, a_ in zip(rows, adj): r_["p_holm"] = a_
    if "experiment" in df and df["experiment"].nunique() > 1:
        exp = df["experiment"].astype(str); D = pd.get_dummies(exp, drop_first=True).values.astype(float)
        part = []
        for c in CELLS:
            rx, ry = residualize(df[c].values.astype(float), D), residualize(df["prediction"].values.astype(float), D)
            r, p, lo, hi = corr(rx, ry, n_adj=D.shape[1])
            part.append(dict(subset=label, analysis="adjusted for experiment", cell=c, n=len(df), r=r, ci_low=lo, ci_high=hi, p=p))
        for r_, a_ in zip(part, holm([r["p"] for r in part])): r_["p_holm"] = a_
        rows += part
        for e, g in df.groupby(exp):
            if len(g) > 4:
                for c in CELLS:
                    r, p, lo, hi = corr(g[c].values, g["prediction"].values)
                    rows.append(dict(subset=label, analysis=f"within experiment {e}", cell=c, n=len(g), r=r, ci_low=lo, ci_high=hi, p=p))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("--out", default="invivo_results.csv"); ap.add_argument("--plot", default=None)
    a = ap.parse_args()
    df = read(a.data)
    print(f"{len(df)} polymers; confident (inter-model range <= 0.75): {int(df.confident.sum())} ({df.confident.mean():.0%})")
    res = pd.DataFrame(analyse(df, "all") + analyse(df[df.confident], "confident"))
    res.to_csv(a.out, index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4g}".format):
        print(res.to_string(index=False))
    if a.plot:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
        for k, c in enumerate(CELLS):
            ax[k].scatter(df[c], df.prediction, s=8, c=np.where(df.confident, "#2a78d6", "#b5b5b5"))
            s = df[df.confident]; m, b = np.polyfit(s[c], s.prediction, 1); xs = np.linspace(s[c].min(), s[c].max(), 20)
            ax[k].plot(xs, m * xs + b, color="#2a78d6", lw=1.2); ax[k].set_xlabel(f"{c} GFP+ (%)")
        ax[0].set_ylabel("prediction"); plt.tight_layout(); plt.savefig(a.plot, dpi=200)


if __name__ == "__main__":
    main()
