"""Build the performance tables (mean +/- s.d. over repetitions) from the result files.

Input  (written by notebooks 01 and 02):
    <results>/results_per_split.csv   baselines: split, rep, features, model, n_train, n_test, pearson, spearman, mae, rmse
    <results>/results_cnn.csv         3D CNN, same columns (optional)
Output (in --out):
    all_metrics.csv                   mean / s.d. of all metrics per split, feature set and model
    tables.md                         one markdown table per metric (best mean per column in bold)
    all_metrics.xlsx                  the same as a spreadsheet (summary sheet + numeric sheet)

Only repetitions 0 ... n_rep-1 are used, so that the CNN and the baselines are compared on the same splits.

Usage:  python make_tables.py --results ../notebooks/results --out tables --n_rep 9
"""
import argparse
from pathlib import Path

import pandas as pd

SPLITS = ["random", "new_combination", "unseen_cationic", "unseen_hydrophobic", "unseen_both"]
SPLIT_LABELS = ["Random", "New combination", "Unseen cationic", "Unseen hydrophobic", "Both unseen"]
FEATURES = [("morgan", "Morgan fingerprint"), ("descriptors", "RDKit descriptors"), ("morgan+descriptors", "Fingerprint + descriptors"),
            ("segment_id", "Segment identity"), ("repeats_only", "Repeat numbers only")]
ROWS = [("3D CNN", "3D voxel", "CNN")]
for feat, lab in FEATURES:
    ROWS += [(f"{lab}, random forest", feat, "RandomForest"), (f"{lab}, XGBoost", feat, "XGBoost")]
METRICS = [("pearson", "Pearson correlation coefficient", "max"), ("spearman", "Spearman correlation coefficient", "max"),
           ("mae", "Mean absolute error", "min"), ("rmse", "Root-mean-square error", "min")]


def load(results, n_rep):
    results = Path(results)
    df = pd.read_csv(results / "results_per_split.csv")
    cnn_file = results / "results_cnn.csv"
    if cnn_file.exists():
        cnn = pd.read_csv(cnn_file)
        cnn["model"] = cnn["model"].astype(str).str.strip()
        df = pd.concat([cnn, df], ignore_index=True)
    return df[df.rep < n_rep]


def cell_stats(df, metric):
    """{(row label, split): (mean, sd, n)} or None where a model/split has no results"""
    out = {}
    for lab, feat, mod in ROWS:
        for s in SPLITS:
            v = df[(df.split == s) & (df.features == feat) & (df.model == mod)][metric]
            out[(lab, s)] = (v.mean(), v.std(ddof=1), len(v)) if len(v) else None
    return out


def best_per_split(stats, how):
    pick = max if how == "max" else min
    return {s: pick(stats[(lab, s)][0] for lab, _, _ in ROWS if stats[(lab, s)]) for s in SPLITS if any(stats[(lab, s)] for lab, _, _ in ROWS)}


def md_table(df, metric, how):
    st = cell_stats(df, metric); best = best_per_split(st, how)
    lines = ["| Model | " + " | ".join(SPLIT_LABELS) + " |", "|---|" + "---|" * len(SPLITS)]
    for lab, _, _ in ROWS:
        cells = []
        for s in SPLITS:
            x = st[(lab, s)]
            if x is None: cells.append("n/a"); continue
            t = f"{x[0]:.2f} ± {x[1]:.2f}" if x[2] > 1 else f"{x[0]:.2f} (n=1)"
            cells.append(f"**{t}**" if round(x[0], 2) == round(best[s], 2) else t)
        lines.append(f"| {lab} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="tables")
    ap.add_argument("--n_rep", type=int, default=9, help="use repetitions 0 .. n_rep-1 (default 9 = seeds 0-8)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df = load(a.results, a.n_rep)

    g = df.groupby(["split", "features", "model"])[[m for m, _, _ in METRICS] + ["n_test"]].agg(["mean", "std"]).round(4)
    g.to_csv(out / "all_metrics.csv")

    with open(out / "tables.md", "w") as f:
        f.write(f"Mean ± s.d. over repetitions 0-{a.n_rep - 1}; best mean per column in bold. n/a = not run.\n\n")
        for i, (key, name, how) in enumerate(METRICS):
            f.write(f"**{'ABCD'[i]}. {name}**\n\n{md_table(df, key, how)}\n\n")

    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    wb = Workbook(); ws = wb.active; ws.title = "Summary (mean ± SD)"; ws2 = wb.create_sheet("Numeric (mean, SD)")
    ws2.append(["Metric", "Model", "Split", "Mean", "SD", "n repetitions", "Best in split"]); r = 1
    for key, name, how in METRICS:
        ws.cell(r, 1, name).font = Font(bold=True); r += 1
        for j, h in enumerate(["Model"] + SPLIT_LABELS, 1):
            ws.cell(r, j, h).font = Font(bold=True)
        r += 1; st = cell_stats(df, key); best = best_per_split(st, how)
        for lab, _, _ in ROWS:
            ws.cell(r, 1, lab)
            for j, s in enumerate(SPLITS, 2):
                x = st[(lab, s)]; c = ws.cell(r, j); c.alignment = Alignment(horizontal="center")
                if x is None:
                    c.value = "n/a"; ws2.append([name, lab, SPLIT_LABELS[j - 2], None, None, 0, ""]); continue
                isb = round(x[0], 2) == round(best[s], 2)
                c.value = f"{x[0]:.2f} ± {x[1]:.2f}" if x[2] > 1 else f"{x[0]:.2f} (n=1)"; c.font = Font(bold=isb)
                ws2.append([name, lab, SPLIT_LABELS[j - 2], round(x[0], 4), round(x[1], 4), x[2], "yes" if isb else ""])
            r += 1
        r += 1
    ws.column_dimensions["A"].width = 34
    for col in "BCDEF": ws.column_dimensions[col].width = 20
    wb.save(out / "all_metrics.xlsx")
    print(f"wrote {out}/all_metrics.csv, tables.md, all_metrics.xlsx  (repetitions 0-{a.n_rep - 1}; {len(df)} result rows)")


if __name__ == "__main__":
    main()
