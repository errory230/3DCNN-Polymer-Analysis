# polymer-voxel-cnn

Code for **[TODO: paper title]** ([TODO: authors], *Journal of Cheminformatics*, [TODO: year/DOI]).

A two-branch 3D convolutional neural network predicts the in-vitro mRNA transfection class (0–4) of cationic amphiphilic polyaspartamide polymers from voxel representations of force-field conformers of their cationic and hydrophobic segments. The repository contains the code for the voxelization, the CNN, the baseline models, the split generation, the evaluation (correlation/error metrics and screening metrics), the conformer-sampling analysis, the rotation-sensitivity analysis and the in-vivo correlation analysis.

## Data availability — please read first

The polymer library (chemical structures of the cationic and hydrophobic segments and their measured activities) is proprietary to [TODO: company name] and **is not distributed with this repository**. Voxel grids, conformers, fingerprints and descriptors are not distributed either, because they allow the structures to be reconstructed. Consequently the numerical results of the paper cannot be regenerated from this repository alone. What is provided:

| item | status |
|---|---|
| all code (voxelization, CNN, baselines, splits, metrics, figures/tables, in-vivo statistics) | this repository |
| `data/toy_polymers.csv` — a **synthetic** table in the same format (arbitrary small molecules as segments, random repeat numbers, *simulated* activities), generator `data/make_toy_data.py` | this repository; runs the full pipeline end-to-end, but its results are meaningless chemically and unrelated to the paper |
| [TODO, after approval by the company: anonymized polymer table (segment identifiers instead of structures, repeat numbers, measured classes, in-vivo GFP+ fractions), split indices, per-polymer predictions and per-repetition metrics] | [TODO: location, e.g. `data/` or Additional file 1 / Zenodo DOI] |
| structure data (SMILES) of the polymer library | not available (commercial confidentiality) |

[TODO: access statement agreed with the journal, e.g. conditions for requesting the structure data.]

> **If you run the code on the proprietary library:** some intermediate files contain segment SMILES (`results/segment_descriptors_*.csv`, `results/segment_bank_diagnostics.csv`, the voxel-bank cache `results/voxel_bank_*.npz`, `conf_results/`). They are excluded by `.gitignore`; do not commit or share them, and clear notebook outputs before committing (e.g. with `nbstripout`).

## Repository layout

```
src/
  baseline.py            split generation + random forest / XGBoost baselines (also: python src/baseline.py -h)
  screening_metrics.py   hit rate, top-k recall and enrichment of CNN vs baselines (random split)
  make_tables.py         performance tables (Pearson, Spearman, MAE, RMSE; mean ± s.d.) from the result files
  invivo_analysis.py     correlation of predictions with in-vivo delivery (Fisher-z CI, Holm, day adjustment)
notebooks/               (Colab-style notebooks; they also run locally in Jupyter)
  01_baselines_and_splits.ipynb                 splits, baselines, merged comparison, screening metrics
  02_cnn_voxel_bank_training_rotation.ipynb     segment bank, 3D CNN training/evaluation, rotation sensitivity
  03_conformer_sampling.ipynb                   conformer-sampling analysis (RMSD diversity, coverage, flexibility)
reference/
  voxel_predictor_original.py   original implementation of the network (the notebook contains a functionally identical copy)
data/
  toy_polymers.csv, make_toy_data.py, README.md
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

A GPU is recommended for notebook 02 (the segment bank of the real library needs several GB of memory). Smoke-tested with Python 3.13, RDKit 2026.09.3, PyTorch 2.15, XGBoost 3.4.1 and scikit-learn 1.9.1. **[TODO: add the versions used for the results in the paper]**

## Input format

A csv/xlsx table whose first six columns are (header names are ignored)

`ID, cat_repeat, cat_smiles, hyd_repeat, hyd_smiles, transfection_rate`

with the repeat numbers (degree of polymerization) of the cationic and hydrophobic segment, the segment SMILES, and the measured transfection rate (0–100). The rate is binned to five classes with the edges 1, 6, 13, 30 (class 0: < 1; 1: 1–<6; 2: 6–<13; 3: 13–<30; 4: ≥ 30). A table that already contains classes 0–4 is used as is. See `data/README.md`.

## Running the pipeline

All notebooks are run from the `notebooks/` folder; they share `notebooks/results/`.

1. **`01_baselines_and_splits.ipynb`** (sections 1–4) writes `results/split_indices.json` — the train/test polymer IDs of every split and repetition — and the baseline results (`results_per_split.csv`, `summary.csv`). Command-line equivalent: `python src/baseline.py data/toy_polymers.csv --outdir results --n_rep 10`.
2. **`02_cnn_voxel_bank_training_rotation.ipynb`** builds the segment bank (every unique segment is voxelized once: 50 conformers), trains the CNN on exactly these splits and writes `results_cnn.csv`, `cnn_predictions.csv` and conformer-level predictions; section 8 is the rotation-sensitivity analysis. Copy `results_cnn.csv` and `cnn_predictions.csv` into the `results/` folder of notebook 01.
3. **`01_...` sections 5–6b**, or the command line, merge baselines and CNN and compute the tables and screening metrics:
   ```bash
   python src/make_tables.py --results notebooks/results --out tables --n_rep 9
   python src/screening_metrics.py          # expects results/cnn_predictions.csv and results/predictions_baseline_random.csv
   ```
4. **`03_conformer_sampling.ipynb`**: per-segment reference ensemble (300 conformers), diversity ratio, coverage, low-energy coverage, relation to the number of rotatable bonds.
5. **In-vivo statistics:** `python src/invivo_analysis.py invivo.tsv --out invivo_results.csv --plot invivo.png` (input format in the docstring; no structures needed).

| paper element | produced by |
|---|---|
| Table 1 (split sizes) and Table 2 / Supplementary Table (metrics) | notebook 01 + `src/make_tables.py` |
| ranking analysis (hit rate, top-k recall, enrichment) | notebook 01 §6b, `src/screening_metrics.py` |
| conformer sampling (Figure 5a–d) | notebook 03 |
| rotation sensitivity (Supplementary Figure S1) | notebook 02 §8 |
| in-vivo correlations (Figure 6e, f) | `src/invivo_analysis.py` |

## Main settings

| step | setting |
|---|---|
| conformers | RDKit `EmbedMolecule(randomSeed=k)`, k = 0…49 (the same seed for the cationic and hydrophobic segment of a pair), explicit hydrogens, no RMSD pruning; `MMFFOptimizeMolecule` (MMFF94, default 200 iterations; non-convergence is counted in `segment_bank_diagnostics.csv`) |
| voxelization | 0.5 Å grid, 2 Å margin, van-der-Waals-radius occupancy, 5 channels (H, C, N, S, O), zero padding to 70 × 48 × 48 voxels (an error is raised if a segment does not fit) |
| network | two 3D CNN branches (3 × Conv3d–BatchNorm–ReLU, max-pooling after the first two), concatenation with the repeat numbers, fully connected block; no dropout; one output (regression on the class index, not bounded to 0–4) |
| training | MSE loss, Adam, learning rate 5e-5, batch size 64, 50 epochs, checkpoint with the lowest validation loss; validation polymers (15 %) are taken from the training polymers only (grouped by segment for the segment hold-out splits) |
| prediction | all 50 conformer pairs of a polymer are predicted and averaged |
| splits | `random` (70:30 on polymers), `new_combination` (30 % of the cationic–hydrophobic pairs held out), `unseen_cationic`, `unseen_hydrophobic` (30 % of the segments held out), `unseen_both` (30 % of the cationic and of the hydrophobic segments held out; polymers mixing a held-out and a seen segment are dropped); repetition *r* uses seed *r*; nine repetitions (0–8) are reported |
| baselines | random forest / XGBoost on Morgan fingerprints (radius 2, 1024 bits), RDKit descriptors, both, one-hot segment identity, or the repeat numbers only (the first four combined with the repeat numbers); hyperparameters by randomized search (8 iterations) with 3-fold cross-validation grouped by segment pair inside the training set |
| metrics | Pearson, Spearman, MAE, RMSE on the unclipped predictions; screening metrics with hits defined as class ≥ 3 |

## Notes and known limitations

- The network is **not rotation-invariant**; notebook 02 §8 quantifies the sensitivity to 180° rotations of the input grid.
- Conformers are force-field structures of isolated segments, not molecular-dynamics trajectories.
- The output is an uncalibrated score on the scale of the class index; it is meant for ranking.
- Repetitions share training data and are therefore not independent; paired differences on identical splits are reported in the paper.

## Not yet included

**[TODO before release — decide whether to add, then delete this section]**
- code that generated the ensemble predictions and the inter-model range (confident flag) used in the in-vivo analysis (`src/invivo_analysis.py` takes the resulting table as input);
- the experiment comparing 10, 30 and 50 conformations per segment (Figure 5e);
- plotting code for Figure 4.

## License and citation

Code: MIT License (see `LICENSE`) **[TODO: confirm the license with the company]**. If you use this code, please cite **[TODO: citation / DOI]**.

Contact: [TODO: corresponding author, e-mail]
