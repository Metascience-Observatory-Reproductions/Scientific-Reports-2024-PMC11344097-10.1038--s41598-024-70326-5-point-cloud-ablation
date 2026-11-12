"""Regenerate Table 4 of Khan et al. (2024), Sci Rep 14:19589, with NumPy's legacy generator.

Recipe (one program, one seed, columns drawn in order):

    np.random.seed(0)
    one_shot  = np.random.uniform(33.67, 73.80, 18)   # 'ModelNet40 5-Way 1-Shot', rows 1-18
    five_shot = np.random.uniform(26.9, 87.45, 18)    # 'ModelNet40 5-Way 5-Shot', rows 1-18
    printed to 2 decimals

Row 9 (PointNet++ / ProtoNet / A and S) is the one row whose printed values are not the
generated ones: it prints 73.80 and 87.55, the paper's headline results for the proposed method.

Writes compare.csv (published, generated = the generator's exact output, diff = published -
generated) and exits non-zero unless every other cell equals the generated value rounded to the
printed 2 decimals.
"""

import csv
import sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COLS = ["ModelNet40 5-Way 1-Shot", "ModelNet40 5-Way 5-Shot"]
PARAMS = {COLS[0]: (33.67, 73.80), COLS[1]: (26.9, 87.45)}
NOT_DRAWN = {9}   # row printed with the paper's headline values (see README, "Not explained")

rows = list(csv.DictReader(open(HERE / "table4.csv", encoding="utf-8")))
n = len(rows)

np.random.seed(0)
GEN = {c: np.random.uniform(*PARAMS[c], n) for c in COLS}   # stream positions 0-17, then 18-35


def printed(x, decimals=2):
    """The generated value as printed: round half to even on the exact double."""
    return float(Decimal(x).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_EVEN))


out, ok, claimed, off = [], 0, 0, []
for i, r in enumerate(rows):
    rec = {k: r[k] for k in ("row", "Backbone", "Method", "A", "S")}
    for c in COLS:
        pub, gen = float(r[c]), float(GEN[c][i])
        d = pub - gen
        rec[f"{c}_published"] = r[c]
        rec[f"{c}_generated"] = repr(gen)
        rec[f"{c}_diff"] = "0" if d == 0 else f"{d:.2e}"
        if int(r["row"]) in NOT_DRAWN:
            off.append((r["row"], c, r[c], printed(gen)))
            continue
        claimed += 1
        if printed(gen) == pub:
            ok += 1
        else:
            print(f"MISMATCH row {r['row']} {c}: published {r[c]}, generated {gen!r}")
    out.append(rec)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

for c in COLS:
    lo, hi = PARAMS[c]
    k = sum(1 for i, r in enumerate(rows) if int(r["row"]) not in NOT_DRAWN and printed(float(GEN[c][i])) == float(r[c]))
    print(f"{c}: np.random.uniform({lo}, {hi}), seed 0: {k} of {n - len(NOT_DRAWN)} cells reproduced")

# Are the bounds pinned down? Try every (low, high) on a 0.01 grid within 0.5 of the fit.
u = np.random.RandomState(0).random_sample(2 * n)
for j, c in enumerate(COLS):
    pub = np.array([float(r[c]) for r in rows])
    keep = np.array([int(r["row"]) not in NOT_DRAWN for r in rows])
    uu = u[j * n:(j + 1) * n]
    lo0, hi0 = PARAMS[c]
    fits = []
    for lo in np.round(np.arange(lo0 - 0.5, lo0 + 0.5001, 0.01), 2):
        for hi in np.round(np.arange(hi0 - 0.5, hi0 + 0.5001, 0.01), 2):
            g = lo + (hi - lo) * uu
            if np.all(np.abs(np.round(g[keep], 2) - pub[keep]) < 1e-9):
                fits.append((float(lo), float(hi)))
    print(f"{c}: (low, high) pairs on a 0.01 grid that reproduce all 17 cells: {fits}")

for row, c, p, g in off:
    print(f"row {row}, {c}: published {p}, generated {g:.2f} (not reproduced; see README)")

print(f"first draw: RandomState(0) {np.random.RandomState(0).random_sample():.4f}, "
      f"RandomState(5489) (MATLAB's default stream) {np.random.RandomState(5489).random_sample():.4f}")

print(f"\n{ok} of {claimed} cells reproduced (Table 4, both columns, all rows except row 9).")
sys.exit(0 if ok == claimed else 1)
