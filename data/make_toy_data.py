"""Generate the SYNTHETIC toy table data/toy_polymers.csv.

The table has the same format as the (proprietary) polymer library used in the paper, but
  * the segments are arbitrary small molecules (glycols, ethers, a thioether, alkanes, arenes) that were picked only
    because they are valid input for the code; they are NOT segments of the real library and have no chemical relation to it,
  * the repeat numbers are random integers between 5 and 30 (numpy seed 0), and
  * the "transfection_rate" values are SIMULATED: an arbitrary smooth function of made-up segment scores and the random
    repeat numbers, plus Gaussian noise. No experimental value is used anywhere.
It exists only so that the code can be run end-to-end. Models trained on it say nothing about real polymers,
and its results are not comparable to any number in the paper.

Columns: ID, cat_repeat, cat_smiles, hyd_repeat, hyd_smiles, transfection_rate
Usage:   python make_toy_data.py   (writes toy_polymers.csv next to this file)
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)

# "cationic"/"hydrophobic" are only roles in the table format; the numbers are made-up scores used to simulate activities
CATIONIC = {"OCCO": 1.0, "COCCOC": 0.8, "CCOCC": 0.6, "OCCOCCO": 1.4, "CSCCO": 1.1}
HYDROPHOBIC = {"CCCCCC": 0.4, "CCCCCCCC": 0.9, "C1CCCCC1": 0.6, "c1ccccc1": 0.5, "Cc1ccccc1": 0.8, "CC(C)CC": 0.3}

rows = []
for cs, cv in CATIONIC.items():
    for hs, hv in HYDROPHOBIC.items():
        for _ in range(2):                                   # two random repeat-number settings per pair
            cr, hr = int(rng.integers(5, 31)), int(rng.integers(5, 31))
            score = 1.2 * cv + 1.4 * hv + 0.03 * cr + 0.015 * hr - 2.4 + rng.normal(0, 0.45)
            rate = 100 / (1 + np.exp(-2.4 * (score - 1.4)))   # 0-100 "transfection rate"
            rows.append(dict(cat_repeat=cr, cat_smiles=cs, hyd_repeat=hr, hyd_smiles=hs, transfection_rate=round(float(rate), 2)))
df = pd.DataFrame(rows)
df.insert(0, "ID", [f"toy{i:03d}" for i in range(len(df))])
out = Path(__file__).with_name("toy_polymers.csv")
df.to_csv(out, index=False)
bins = np.digitize(df.transfection_rate, [1, 6, 13, 30])
print(f"wrote {out} ({len(df)} polymers); class counts:", np.bincount(bins, minlength=5).tolist())
