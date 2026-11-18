# Reproducing data in "3DFFL: privacy-preserving Federated Few-Shot Learning for 3D point clouds in autonomous vehicles" with a random number generator

## Summary

- **34 of the 36 accuracy cells in Table 4** (the ablation study on ModelNet40) equal, to the
  printed 2 decimals, the output of NumPy's legacy generator seeded with 0.
- The recipe is two calls in one program: `np.random.seed(0)`, then
  `np.random.uniform(33.67, 73.80, 18)` for the 5-Way 1-Shot column and
  `np.random.uniform(26.9, 87.45, 18)` for the 5-Way 5-Shot column, in table row order.
- The two cells that do not reproduce are row 9 (PointNet++ / ProtoNet with both layers),
  printed as 73.80 and 87.55. These are the paper's headline results for the proposed method in
  Tables 1, 3 and 5, and 73.80 is also the upper bound of the 1-shot uniform range.
- The paper presents Table 4 as results: "The results presented in Table 4 stem from an ablation
  study". It does not say any values were simulated.
- In 7 of the 18 rows the 5-shot accuracy is lower than the 1-shot accuracy; in Tables 1 and 3
  this happens for none of the 23 methods.

## Paper

Abdullah Aman Khan, Khwaja Mutahir Ahmad, Sidra Shafiq, Waqas Amin, Rajesh Kumar. "3DFFL:
privacy-preserving Federated Few-Shot Learning for 3D point clouds in autonomous vehicles."
*Scientific Reports* 2024; 14: 19589, published 23 August 2024.
[doi:10.1038/s41598-024-70326-5](https://doi.org/10.1038/s41598-024-70326-5) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC11344097).

## Table 4

Table 4 is captioned "Ablation study on the impact of Attention and SoftMax layers in FSL models
on ModelNet40 datasets." It has 18 rows: three backbones (PointNet, PointNet++, DGCNN) × two
few-shot methods (ProtoNet, Relationnet) × three configurations, marked with check marks in
columns A (attention) and S (SoftMax): A only, S only, or both. Each row reports a 5-Way 1-Shot
and a 5-Way 5-Shot accuracy (%). `table4.csv` is the whole table, transcribed from the article
XML; the check marks were read from the PDF.

What the paper says about it (section *Ablation study*):

- "The results presented in Table 4 stem from an ablation study conducted to evaluate the
  performance improvements brought by the addition of attention and SoftMax layers in various
  FSL models."
- "It is evident from the data that the inclusion of these layers, particularly in combination,
  has a significant impact on the model's performance."
- "For instance, in the PointNet++ architecture combined with ProtoNet, the incorporation of both
  attention and SoftMax layers leads to the highest accuracy scores of 73.80% and 87.55% in the
  5-Way 1-Shot and 5-Way 5-Shot settings, respectively."

The section *Testing and training* says "The performance is assessed by averaging the
classification outcomes across these meta-testing episodes." The *Code availability* statement
reads "The code used in this study is available at the following GitHub repository
https://github.com/raja21068/3DFFL/."

## Finding

```python
import numpy as np
np.random.seed(0)
one_shot  = np.random.uniform(33.67, 73.80, 18)   # 'ModelNet40 5-Way 1-Shot', rows 1-18
five_shot = np.random.uniform(26.9, 87.45, 18)    # 'ModelNet40 5-Way 5-Shot', rows 1-18
# printed to 2 decimals; row 9 printed as 73.80 and 87.55 instead
```

- **Ranges.** Both columns are uniform draws: 1-shot on [33.67, 73.80), 5-shot on
  [26.9, 87.45). On a 0.01 grid, these are the only (low, high) pairs within 0.5 of the fit that
  reproduce all 17 cells of each column (`replay.py` prints the search).
- **Stream positions.** The 1-shot column takes draws 0–17 and the 5-shot column draws 18–35, so
  one program seeded once and drew the two columns in order, top to bottom.
- **Row 9.** Its generated values are 72.34 and 35.58; the table prints 73.80 and 87.55, which
  are the values reported for "Proposed (3DFFL)" elsewhere (observation 1). Every other row of
  the table is reproduced.
- **Disclosure.** The paper does not say that any value in Table 4 was simulated or generated.
- **Other tables.** A deep `rngdetect` screen of the 14 columns of Tables 1, 2 and 3 against every
  indexed generator and seed finds no match (output under `screen/out/`). Table 5 has 5 rows,
  too few to screen.

Run `python replay.py`. It regenerates both columns, writes `compare.csv` and exits non-zero on
any mismatch. It ends with:

    34 of 34 cells reproduced (Table 4, both columns, all rows except row 9).

## Published vs generated values

Built from `compare.csv`; generated values are rounded to the printed 2 decimals. The two cells
that differ are in bold. `compare.csv` has the exact generated doubles.

<table>
<tr><th rowspan="2">Row</th><th rowspan="2">Backbone</th><th rowspan="2">Method</th><th rowspan="2">A</th><th rowspan="2">S</th><th colspan="2">5-Way 1-Shot</th><th colspan="2">5-Way 5-Shot</th></tr>
<tr><th>published</th><th>generated</th><th>published</th><th>generated</th></tr>
<tr><td>1</td><td>PointNet</td><td>ProtoNet</td><td>✓</td><td></td><td>55.69</td><td>55.69</td><td>74.02</td><td>74.02</td></tr>
<tr><td>2</td><td>PointNet</td><td>ProtoNet</td><td></td><td>✓</td><td>62.37</td><td>62.37</td><td>79.58</td><td>79.58</td></tr>
<tr><td>3</td><td>PointNet</td><td>ProtoNet</td><td>✓</td><td>✓</td><td>57.86</td><td>57.86</td><td>86.16</td><td>86.16</td></tr>
<tr><td>4</td><td>PointNet</td><td>Relationnet</td><td></td><td>✓</td><td>55.54</td><td>55.54</td><td>75.29</td><td>75.29</td></tr>
<tr><td>5</td><td>PointNet</td><td>Relationnet</td><td>✓</td><td></td><td>50.67</td><td>50.67</td><td>54.84</td><td>54.84</td></tr>
<tr><td>6</td><td>PointNet</td><td>Relationnet</td><td>✓</td><td>✓</td><td>59.59</td><td>59.59</td><td>74.16</td><td>74.16</td></tr>
<tr><td>7</td><td>PointNet++</td><td>ProtoNet</td><td>✓</td><td></td><td>51.23</td><td>51.23</td><td>34.06</td><td>34.06</td></tr>
<tr><td>8</td><td>PointNet++</td><td>ProtoNet</td><td></td><td>✓</td><td>69.46</td><td>69.46</td><td>65.65</td><td>65.65</td></tr>
<tr><td>9</td><td>PointNet++</td><td>ProtoNet</td><td>✓</td><td>✓</td><td><b>73.80</b></td><td><b>72.34</b></td><td><b>87.55</b></td><td><b>35.58</b></td></tr>
<tr><td>10</td><td>PointNet++</td><td>Relationnet</td><td>✓</td><td></td><td>49.06</td><td>49.06</td><td>84.10</td><td>84.10</td></tr>
<tr><td>11</td><td>PointNet++</td><td>Relationnet</td><td></td><td>✓</td><td>65.44</td><td>65.44</td><td>58.50</td><td>58.50</td></tr>
<tr><td>12</td><td>PointNet++</td><td>Relationnet</td><td>✓</td><td>✓</td><td>54.89</td><td>54.89</td><td>52.01</td><td>52.01</td></tr>
<tr><td>13</td><td>DGCNN</td><td>ProtoNet</td><td>✓</td><td></td><td>56.47</td><td>56.47</td><td>42.92</td><td>42.92</td></tr>
<tr><td>14</td><td>DGCNN</td><td>ProtoNet</td><td></td><td>✓</td><td>70.81</td><td>70.81</td><td>73.78</td><td>73.78</td></tr>
<tr><td>15</td><td>DGCNN</td><td>ProtoNet</td><td>✓</td><td>✓</td><td>36.52</td><td>36.52</td><td>54.52</td><td>54.52</td></tr>
<tr><td>16</td><td>DGCNN</td><td>Relationnet</td><td></td><td>✓</td><td>37.17</td><td>37.17</td><td>61.32</td><td>61.32</td></tr>
<tr><td>17</td><td>DGCNN</td><td>Relationnet</td><td>✓</td><td></td><td>34.48</td><td>34.48</td><td>28.04</td><td>28.04</td></tr>
<tr><td>18</td><td>DGCNN</td><td>Relationnet</td><td>✓</td><td>✓</td><td>67.08</td><td>67.08</td><td>64.30</td><td>64.30</td></tr>
</table>

## Supporting observations (`python checks.py`)

1. **Row 9 repeats the headline results.** Table 4 row 9 (73.80, 87.55) equals "Proposed
   (3DFFL)" on ModelNet40 in Table 1 (73.80, 87.55) and Table 3 (73.8, 87.55). Table 5, which
   the text says is for "5-way 5-shot settings", lists the same two numbers as ModelNet40 73.8
   and ShapeNet 87.55; Table 1's ShapeNet 5-shot value is 82.68.
2. **Row 9 is the top of each column.** The other 17 rows reach at most 70.81 (1-shot) and 86.16
   (5-shot). The 1-shot range's upper bound, 73.80, is the row 9 value itself; the 5-shot
   range's upper bound, 87.45, is 0.10 below the row 9 value.
3. **5-shot below 1-shot.** In 7 of 18 rows of Table 4 the 5-shot accuracy is lower than the
   1-shot accuracy, for example row 7 (51.23 vs 34.06) and row 13 (56.47 vs 42.92). The same
   happens in 0 of 28 method-dataset pairs in Table 1, 0 of 18 in Table 3 and 1 of 30
   method-split pairs in Table 2.
4. **"Both layers" is the best configuration in 6 of 12 cases.** Within each backbone-method
   group and column, the A-and-S row is the highest in 6 of the 12 cases. In
   PointNet++ / Relationnet and DGCNN / ProtoNet it is the highest in neither column.
5. **The PointNet / ProtoNet sentence.** The text says "the addition of both layers improves the
   performance to 57.86% and 86.16%". In the 1-shot column the S-only row is higher (62.37).
6. **Comparison with Table 3.** Table 3 reports "PointNet + ProtoNet" at 65.31 (1-shot) and
   "PointNet++ + ProtoNet" at 64.96 (1-shot) and 83.66 (5-shot). All three Table 4 PointNet /
   ProtoNet rows are below 65.31 in 1-shot, and two of the three PointNet++ / ProtoNet rows are
   below 83.66 in 5-shot (34.06 and 65.65). The paper does not say whether these Table 3 rows
   and Table 4 use the same setting.
7. **Table 3 repeats a row.** "ProtoNet" and "PointNet + ProtoNet" are identical in all four
   columns (65.31, 79.04, 65.96, 78.77).

## Not explained

- **Row 9.** Its two cells are not the generated values (72.34 and 35.58). They equal the
  proposed method's results reported in Tables 1, 3 and 5. They may have been entered by hand
  after the draws, or come from a separate run.
- **The 5-shot upper bound.** The 1-shot range ends at the row 9 value (73.80), but the 5-shot
  range ends at 87.45, not 87.55. Why the two bounds differ in this way is not known.
- **Lower bounds.** 33.67 and 26.9 do not appear elsewhere in the paper.

## Open checks

- The *Code availability* statement points to a GitHub repository; it was not downloaded or
  examined here. Whether it contains code or results for Table 4 is open.
- No earlier version (preprint, thesis or conference paper) was found in a web search.
- Fig. 4 shows hyperparameter-tuning accuracies as 3D scatter plots; no underlying values are
  published, so they were not checked.
- Table 5's values for the other federated methods were not checked against their cited sources.

## Technical notes

- `np.random.uniform(low, high, n)` in NumPy's legacy `RandomState` returns
  `low + (high - low) * u` with `u` the 53-bit double from two Mersenne Twister words, so the
  kit's `33.67 + 40.13 * random_sample(18)` (below) is the same recipe.
- The kit's "MATLAB / R" column lists `rng(0)`. In MATLAB, seed 0 gives the default stream, which
  equals NumPy's `RandomState(5489)` (first draw 0.8147), not `RandomState(0)` (first draw
  0.5488); `replay.py` prints both first draws. So the MATLAB call in that column does not give
  these values, and no `replay.m` is included. This was not run in MATLAB.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-08).
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the
  values entered the paper.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents
as data or results exactly from a standard random-number generator with a well-known seed. The
scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used
that language), so you do not need to trust any detection tool: run them and compare the output
with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and
this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
cell it reports as reproduced equals the published value, and any published cell that does not
reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's
output. It does not show how they got there. There can be innocent explanations, such as a
placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
anonymisation. The sections above state what the paper says about the values and what is still
unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Table 4, column 'ModelNet40 / 5-Way 1-Shot' | `np.random.seed(0)`, then `33.67 + 40.13 * np.random.random_sample(18)` | — | 0–17 | 17 of 17 |
| F1B2 | Table 4, column '5-Way 5-Shot' | `np.random.seed(0)`, then `26.9 + 60.55 * np.random.random_sample(36)` | — | 18–35 | 17 of 17 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | this write-up |
| `table4.csv` | Table 4, transcribed: backbone, method, A and S check marks, both accuracy columns |
| `replay.py` | regenerates Table 4 with NumPy, compares every cell, writes `compare.csv`; exits non-zero on any mismatch |
| `compare.csv` | per row: published, generated (exact double) and diff (published − generated) for both columns |
| `checks.py` | consistency checks that need no generator (observations 1–7) |
| `screen/` | Tables 1–3 transcribed (`table1.csv`, `table2.csv`, `table3.csv`) and the `rngdetect screen --deep` output for all four tables (`out/`) |
| `requirements.txt` | `numpy` |
| `.gitignore` | keeps `sources/` out of the repository |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py
```

**Funding stated** (Acknowledgements). "This research was supported by the Zhejiang Provincial Natural Science Foundation of China (Grant No. LY23F020025), Science and Technology Program of Huzhou (Grant No. 2023GZ42), and Ministry of Science and Technology of China (Grant No. QN2023036004L)."

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.
