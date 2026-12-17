import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats

# ------------------------------------------------------------------ settings
SPLIT, REPS = "random", range(9)         # nine matched repetitions (seeds 0-8)
HIT_MIN = 3                              # a polymer is a "hit" if its measured class is >= 3 (classes 3-4)
FRACS = [0.10, 0.20]                     # top 10 % / 20 % of the test polymers by predicted value
ALGO = "RandomForest"                    # tree-based baseline shown in the figure ("XGBoost" for the supplement)

# ------------------------------------------------------------------ input
# CNN : results/cnn_predictions.csv  (written by the CNN notebook; columns split, rep, ID, y_true, y_pred;
#       y_pred = mean over the 50 conformer-pair predictions of a polymer, y_true = measured class 0-4)
# base: results/predictions_baseline_random.csv  (written by baseline.py --only_splits random;
#       columns split, rep, features, model, ID, y_true, y_pred)
cnn = pd.read_csv("results/cnn_predictions.csv"); cnn["features"], cnn["model"] = "3D voxel", "CNN"
base = pd.read_csv("results/predictions_baseline_random.csv")
cols = ["split", "rep", "features", "model", "ID", "y_true", "y_pred"]
P = pd.concat([cnn[cols], base[cols]], ignore_index=True)
P["ID"] = P.ID.astype(str); P = P[(P.split == SPLIT) & P.rep.isin(REPS)]
for r in REPS:                           # identical test polymers (and labels) for all models
    ref = P[(P.rep == r) & (P.model == "CNN")].set_index("ID").y_true.sort_index()
    for (f, m), g in P[(P.rep == r) & (P.model != "CNN")].groupby(["features", "model"]):
        assert g.set_index("ID").y_true.sort_index().equals(ref), f"test sets differ: rep {r} {f} {m}"

# ------------------------------------------------------------------ metrics
def top_hits(hit, score, k):
    """number of hits among the k highest scores; ties at the cut are resolved by their expected value"""
    s = np.sort(score)[::-1]; thr = s[k - 1]; above = score > thr; tie = score == thr
    return hit[above].sum() + (k - above.sum()) * hit[tie].mean()

def screen(g):
    y = (g.y_true.values >= HIT_MIN).astype(float); s = g.y_pred.values.astype(float); n, H = len(g), y.sum(); rate = H / n
    out = dict(n_test=n, n_hits=H, base_rate=rate)
    for f in FRACS:
        k = max(1, int(np.ceil(f * n))); th = top_hits(y, s, k); t = f"{int(round(f * 100))}%"
        out[f"k@{t}"] = k; out[f"hit_rate@{t}"] = th / k
        out[f"recall@{t}"] = th / H if H > 0 else np.nan
        out[f"enrichment@{t}"] = (th / k) / rate if rate > 0 else np.nan
    return pd.Series(out)

R = P.groupby(["features", "model", "rep"]).apply(screen, include_groups=False).reset_index()
R.to_csv("results/screening_per_rep.csv", index=False)
M = [c for c in R.columns if c.startswith(("hit_rate", "recall", "enrichment"))]
S = R.groupby(["features", "model"])[["base_rate"] + M].agg(["mean", "std"]).round(2)
S.to_csv("results/screening_summary.csv"); pd.set_option("display.width", 250, "display.max_columns", 40)
print(f"{SPLIT} split, hit = measured class >= {HIT_MIN}; base rate (mean over repetitions) = {R.base_rate.mean():.2f}, "
      f"test polymers per repetition = {R.n_test.mean():.0f}\n"); print(S)

# paired difference CNN - baseline, per repetition (t-based 95 % CI)
cn = R[R.model == "CNN"].set_index("rep"); rows = []
for (f, m), g in R[R.model != "CNN"].groupby(["features", "model"]):
    g = g.set_index("rep")
    for c in M:
        d = (cn[c] - g[c]).dropna(); n = len(d); h = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
        rows.append(dict(baseline=f"{f} / {m}", metric=c, diff_mean=d.mean(), ci_low=d.mean() - h, ci_high=d.mean() + h, n_rep=n))
D = pd.DataFrame(rows).round(3); D.to_csv("results/screening_paired_diff.csv", index=False)

# ------------------------------------------------------------------ figure: enrichment (random split)
MODELS = [("3D voxel", "CNN", "3D CNN", "#2a78d6"), ("morgan", ALGO, "Morgan FP", "#eb6834"), ("descriptors", ALGO, "RDKit descriptors", "#1baf7a"),
          ("morgan+descriptors", ALGO, "FP + descriptors", "#eda100"), ("segment_id", ALGO, "Segment identity", "#e87ba4"), ("repeats_only", ALGO, "Repeat numbers only", "#008300")]
fig, axs = plt.subplots(1, len(FRACS), figsize=(4.6 * len(FRACS), 3.6), sharey=True); rng = np.random.default_rng(0)
for ax, f in zip(np.atleast_1d(axs), FRACS):
    t = f"{int(round(f * 100))}%"
    for i, (feat, mod, lab, col) in enumerate(MODELS):
        v = R[(R.features == feat) & (R.model == mod)][f"enrichment@{t}"].dropna().values
        ax.boxplot(v, positions=[i], widths=0.6, showfliers=False, patch_artist=True, boxprops=dict(facecolor=col, alpha=.28, edgecolor=col),
                   medianprops=dict(color=col, lw=1.6), whiskerprops=dict(color=col), capprops=dict(color=col))
        ax.scatter(i + rng.uniform(-.15, .15, len(v)), v, s=9, color=col, edgecolor="white", lw=.3, zorder=3)
    ax.axhline(1, color="#52514e", lw=.8, ls="--"); ax.set_xticks(range(len(MODELS))); ax.set_xticklabels([m[2] for m in MODELS], rotation=35, ha="right")
    ax.set_title(f"Top {t} of predicted values", fontsize=9); ax.yaxis.grid(True, color="#e4e3df", lw=.7); ax.set_axisbelow(True)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
np.atleast_1d(axs)[0].set_ylabel(f"Enrichment of class ≥ {HIT_MIN} polymers\n(hit rate / base rate)")
plt.tight_layout(); plt.savefig("results/screening_enrichment.png", dpi=250); plt.show()
