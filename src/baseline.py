"""
Baseline comparison for polymer mRNA transfection prediction.

Input columns (first 6 columns, in this order; header names are ignored):
    ID, cat_repeat, cat_smiles, hyd_repeat, hyd_smiles, transfection_rate

Feature sets
    repeats_only        : cat_repeat, hyd_repeat only
    segment_id          : one-hot(cationic segment) + one-hot(hydrophobic segment) + repeats
    morgan              : Morgan FP(cat) + Morgan FP(hyd) + repeats
    descriptors         : RDKit descriptors(cat) + RDKit descriptors(hyd) + repeats
    morgan+descriptors  : both of the above

Models: RandomForest, XGBoost (falls back to sklearn GradientBoosting if xgboost is missing)

Split schemes (each repeated --n_rep times)
    random              : plain random 70:30 split of the polymers
    new_combination     : grouped by (cat, hyd) pair -> unseen pairs, segments may be seen
    unseen_cationic     : grouped by cationic segment -> test cationic segments never seen in training
    unseen_hydrophobic  : grouped by hydrophobic segment -> test hydrophobic segments never seen
    unseen_both         : test polymers have BOTH segments unseen; training polymers contain
                          neither held-out segment (polymers mixing the two are dropped)

All split indices are saved to split_indices.json (by ID) so the 3D-CNN can be re-run
on exactly the same splits.

Usage
    python baseline.py data.csv --outdir results --n_rep 10
"""
import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    RandomizedSearchCV,
    ShuffleSplit,
)

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingRegressor

    HAS_XGB = False

RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore")

COLS = ["ID", "cat_repeat", "cat_smiles", "hyd_repeat", "hyd_smiles", "y"]
BIN_EDGES = [1, 6, 13, 30]   # class edges: <1, 1-<6, 6-<13, 13-<30, >=30 (classes 0-4)


# --------------------------------------------------------------------------- data
def canon(smi):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smi}")
    return Chem.MolToSmiles(mol)


def load(path):
    p = Path(path)
    df = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p)
    df = df.iloc[:, :6].copy()
    df.columns = COLS
    df = df.dropna().reset_index(drop=True)
    for c in ("cat_repeat", "hyd_repeat", "y"):
        df[c] = df[c].astype(float)
    # The CNN is trained on the 5 ordinal classes (0-4). If the last column still holds the
    # continuous transfection value (0-100), bin it so that baselines use the SAME target.
    if df["y"].max() > 4 or not np.allclose(df["y"], df["y"].round()):
        df["y_raw"] = df["y"]
        df["y"] = np.digitize(df["y_raw"], BIN_EDGES, right=False).astype(float)   # [0,1),[1,6),[6,13),[13,30),[30,inf)
        print(f"target: continuous values binned with edges {BIN_EDGES} -> class counts "
              f"{np.bincount(df['y'].astype(int), minlength=5).tolist()}")
    else:
        print("target: values already look like class labels (0-4); used as is")
    # segment identity = canonical SMILES (so the same segment written differently is merged)
    df["cat_seg"] = df.cat_smiles.astype(str).str.strip().map(canon)
    df["hyd_seg"] = df.hyd_smiles.astype(str).str.strip().map(canon)
    df["pair"] = df.cat_seg + "||" + df.hyd_seg
    return df


# ----------------------------------------------------------------------- features
def segment_table(segments, radius, n_bits):
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    fps, desc = {}, {}
    for s in segments:
        mol = Chem.MolFromSmiles(s)
        fps[s] = gen.GetFingerprintAsNumPy(mol).astype(float)
        row = {}
        for name, fn in Descriptors.descList:
            try:
                row[name] = float(fn(mol))
            except Exception:
                row[name] = np.nan
        desc[s] = row
    D = pd.DataFrame.from_dict(desc, orient="index")
    D = D.replace([np.inf, -np.inf], np.nan).dropna(axis=1)
    D = D.loc[:, D.nunique() > 1]  # drop constant descriptors
    return fps, D


def build_features(df, radius, n_bits, outdir):
    fp_c, D_c = segment_table(sorted(df.cat_seg.unique()), radius, n_bits)
    fp_h, D_h = segment_table(sorted(df.hyd_seg.unique()), radius, n_bits)
    # saved for reuse (e.g. NumRotatableBonds for the SMILES-length -> flexibility revision)
    D_c.to_csv(outdir / "segment_descriptors_cationic.csv")
    D_h.to_csv(outdir / "segment_descriptors_hydrophobic.csv")

    rep = df[["cat_repeat", "hyd_repeat"]].to_numpy(float)  # trees: no scaling needed
    oh_c = pd.get_dummies(df.cat_seg).to_numpy(float)
    oh_h = pd.get_dummies(df.hyd_seg).to_numpy(float)
    fp = np.hstack(
        [
            np.vstack([fp_c[s] for s in df.cat_seg]),
            np.vstack([fp_h[s] for s in df.hyd_seg]),
        ]
    )
    de = np.hstack([D_c.loc[df.cat_seg].to_numpy(), D_h.loc[df.hyd_seg].to_numpy()])
    return {
        "repeats_only": rep,
        "segment_id": np.hstack([oh_c, oh_h, rep]),
        "morgan": np.hstack([fp, rep]),
        "descriptors": np.hstack([de, rep]),
        "morgan+descriptors": np.hstack([fp, de, rep]),
    }


# ------------------------------------------------------------------------- splits
def strict_split(df, frac, rng, min_test=5, min_train=20):
    cats, hyds = df.cat_seg.unique(), df.hyd_seg.unique()
    nc, nh = max(1, round(len(cats) * frac)), max(1, round(len(hyds) * frac))
    for _ in range(200):
        c_te = set(rng.choice(cats, nc, replace=False))
        h_te = set(rng.choice(hyds, nh, replace=False))
        is_c, is_h = df.cat_seg.isin(c_te).to_numpy(), df.hyd_seg.isin(h_te).to_numpy()
        te = np.where(is_c & is_h)[0]
        tr = np.where(~is_c & ~is_h)[0]
        if len(te) >= min_test and len(tr) >= min_train:
            return tr, te
    raise RuntimeError("Could not build a valid unseen_both split; adjust --strict_frac")


def make_splits(df, n_rep, test_frac, strict_frac, seed):
    idx = np.arange(len(df))
    out = {
        k: []
        for k in [
            "random",
            "new_combination",
            "unseen_cationic",
            "unseen_hydrophobic",
            "unseen_both",
        ]
    }
    for r in range(n_rep):
        s = seed + r
        out["random"].append(
            next(ShuffleSplit(1, test_size=test_frac, random_state=s).split(idx))
        )
        for name, col in [
            ("new_combination", "pair"),
            ("unseen_cationic", "cat_seg"),
            ("unseen_hydrophobic", "hyd_seg"),
        ]:
            gss = GroupShuffleSplit(1, test_size=test_frac, random_state=s)
            out[name].append(next(gss.split(idx, groups=df[col])))
        out["unseen_both"].append(
            strict_split(df, strict_frac, np.random.default_rng(s))
        )
    return out


# -------------------------------------------------------------------------- models
def get_models(seed):
    models = {
        "RandomForest": (
            RandomForestRegressor(random_state=seed, n_jobs=-1),
            {
                "n_estimators": [200, 500],
                "max_depth": [None, 5, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", 0.5, 1.0],
            },
        )
    }
    if HAS_XGB:
        models["XGBoost"] = (
            XGBRegressor(random_state=seed, n_jobs=-1, verbosity=0),
            {
                "n_estimators": [100, 300],
                "max_depth": [2, 3, 5],
                "learning_rate": [0.03, 0.1, 0.3],
                "subsample": [0.7, 1.0],
                "colsample_bytree": [0.5, 1.0],
            },
        )
    else:
        models["GradientBoosting"] = (
            GradientBoostingRegressor(random_state=seed),
            {
                "n_estimators": [100, 300],
                "max_depth": [2, 3, 5],
                "learning_rate": [0.03, 0.1, 0.3],
                "subsample": [0.7, 1.0],
            },
        )
    return models


def fit_predict(est, grid, Xtr, ytr, gtr, Xte, n_iter, seed):
    # inner CV is grouped by (cat, hyd) pair so tuning never sees near-duplicates
    k = min(3, len(np.unique(gtr)))
    search = RandomizedSearchCV(
        est,
        grid,
        n_iter=n_iter,
        cv=GroupKFold(n_splits=k),
        scoring="neg_mean_squared_error",
        random_state=seed,
        n_jobs=1,
    )
    search.fit(Xtr, ytr, groups=gtr)
    return search.predict(Xte)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ok = np.std(y) > 0 and np.std(p) > 0
    return {
        "pearson": pearsonr(y, p)[0] if ok else np.nan,
        "spearman": spearmanr(y, p)[0] if ok else np.nan,
        "mae": float(np.mean(np.abs(y - p))),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
    }


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--n_rep", type=int, default=10)
    ap.add_argument("--test_frac", type=float, default=0.3)
    ap.add_argument("--strict_frac", type=float, default=0.3,
                    help="fraction of cationic AND hydrophobic segments held out in unseen_both")
    ap.add_argument("--n_iter", type=int, default=8, help="random-search iterations per fit")
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--n_bits", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only_splits", nargs="*", default=None,
                    help="e.g. --only_splits random : run only these split types (splits themselves are unchanged)")
    a = ap.parse_args()

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = load(a.data)
    print(
        f"polymers={len(df)}  cationic segments={df.cat_seg.nunique()}  "
        f"hydrophobic segments={df.hyd_seg.nunique()}  unique (cat,hyd) pairs={df.pair.nunique()}"
    )
    if df.pair.nunique() == len(df):
        print("note: every polymer is a unique (cat,hyd) pair -> 'new_combination' is equivalent to 'random'")

    feats = build_features(df, a.radius, a.n_bits, outdir)
    splits = make_splits(df, a.n_rep, a.test_frac, a.strict_frac, a.seed)
    models = get_models(a.seed)
    y = df.y.to_numpy()
    groups = df.pair.to_numpy()

    # save split indices (by ID) for re-running the CNN on identical splits
    with open(outdir / "split_indices.json", "w") as f:
        json.dump(
            {
                name: [
                    {"rep": i, "n_train": len(tr), "n_test": len(te),
                     "train_ID": df.ID.iloc[tr].astype(str).tolist(),
                     "test_ID": df.ID.iloc[te].astype(str).tolist()}
                    for i, (tr, te) in enumerate(lst)
                ]
                for name, lst in splits.items()
            },
            f,
        )

    rows, preds = [], []
    for split_name, lst in splits.items():
        if a.only_splits and split_name not in a.only_splits:
            continue
        for rep, (tr, te) in enumerate(lst):
            print(f"[{split_name}] rep {rep + 1}/{len(lst)}  train={len(tr)} test={len(te)}")
            for fname, X in feats.items():
                for mname, (est, grid) in models.items():
                    pred = fit_predict(est, grid, X[tr], y[tr], groups[tr], X[te], a.n_iter, a.seed + rep)
                    rows.append(
                        dict(split=split_name, rep=rep, features=fname, model=mname,
                             n_train=len(tr), n_test=len(te), **metrics(y[te], pred))
                    )
                    preds += [dict(split=split_name, rep=rep, features=fname, model=mname, ID=i, y_true=t, y_pred=p)
                              for i, t, p in zip(df.ID.iloc[te].astype(str), y[te], pred)]

    res = pd.DataFrame(rows)
    suffix = "" if not a.only_splits else "_" + "_".join(a.only_splits)
    res.to_csv(outdir / f"results_per_split{suffix}.csv", index=False)
    pd.DataFrame(preds).to_csv(outdir / f"predictions_baseline{suffix}.csv", index=False)

    summ = (
        res.groupby(["split", "features", "model"])[["pearson", "spearman", "mae", "rmse", "n_test"]]
        .agg(["mean", "std"])
        .round(3)
    )
    summ.to_csv(outdir / f"summary{suffix}.csv")
    pd.set_option("display.width", 200, "display.max_rows", 500)
    print("\n=== summary (mean/std over repeated splits) ===")
    print(summ)
    print(f"\nsaved to {outdir.resolve()}")


if __name__ == "__main__":
    main()
