"""Consistency checks on Table 4 of Khan et al. (2024) that need no random-number generator.

Uses table4.csv (Table 4, transcribed) and the other tables' values as printed in the article
(screen/table1.csv, screen/table3.csv, and Table 5 below).
"""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
C1, C5 = "ModelNet40 5-Way 1-Shot", "ModelNet40 5-Way 5-Shot"


def load(p):
    return list(csv.DictReader(open(HERE / p, encoding="utf-8")))


t4 = load("table4.csv")
t1 = {r["Method"]: r for r in load("screen/table1.csv")}
t3 = {r["Method"]: r for r in load("screen/table3.csv")}
# Table 5 ("Performance comparison of different federated learning methods"), as printed
T5_PROPOSED = {"ModelNet40": "73.8", "ShapeNet": "87.55"}

print("1. Row 9 (PointNet++ / ProtoNet / A and S) equals the proposed method's headline results")
r9 = next(r for r in t4 if r["row"] == "9")
print(f"   Table 4 row 9:             {C1} {r9[C1]}, {C5} {r9[C5]}")
p1 = t1["Proposed (3DFFL)"]
print(f"   Table 1 'Proposed (3DFFL)': {C1} {p1[C1]}, {C5} {p1[C5]}, "
      f"ShapeNet 1-Shot {p1['ShapeNet 5-Way 1-Shot']}, ShapeNet 5-Shot {p1['ShapeNet 5-Way 5-Shot']}")
p3 = t3["Proposed (3DFFL)"]
print(f"   Table 3 'Proposed (3DFFL)': {C1} {p3[C1]}, {C5} {p3[C5]}")
print(f"   Table 5 'Proposed (3DFFL)': ModelNet40 {T5_PROPOSED['ModelNet40']}, ShapeNet {T5_PROPOSED['ShapeNet']}")
print(f"   Table 5's two numbers are Table 1's ModelNet40 1-shot and ModelNet40 5-shot values; "
      f"Table 1's ShapeNet 5-shot value is {p1['ShapeNet 5-Way 5-Shot']}.")

print("\n2. Row 9 is the largest value of each column; every other row is lower")
for c in (C1, C5):
    vals = [(float(r[c]), r["row"]) for r in t4]
    others = [v for v, k in vals if k != "9"]
    print(f"   {c}: row 9 = {r9[c]}; largest of the other 17 rows = {max(others):.2f}; "
          f"smallest = {min(others):.2f}")

print("\n3. 5-shot accuracy below 1-shot accuracy")
lower = [r for r in t4 if float(r[C5]) < float(r[C1])]
print(f"   Table 4: {len(lower)} of {len(t4)} rows have 5-shot < 1-shot: "
      + ", ".join(f"row {r['row']} ({r[C1]} vs {r[C5]})" for r in lower))
for name, tab in (("Table 1", t1), ("Table 3", t3)):
    n = 0
    tot = 0
    for r in tab.values():
        for ds in ("ModelNet40", "ShapeNet"):
            tot += 1
            n += float(r[f"{ds} 5-Way 5-Shot"]) < float(r[f"{ds} 5-Way 1-Shot"])
    print(f"   {name}: {n} of {tot} method-dataset pairs have 5-shot < 1-shot")
t2 = load("screen/table2.csv")
n2 = sum(float(r[f"5-shot Split {s}"]) < float(r[f"1-shot Split {s}"]) for r in t2 for s in (1, 2, 3))
print(f"   Table 2: {n2} of {3 * len(t2)} method-split pairs have 5-shot < 1-shot")

print("\n4. Is 'A and S' the best configuration within each backbone / method group?")
groups = {}
for r in t4:
    groups.setdefault((r["Backbone"], r["Method"]), []).append(r)
best = 0
for (bb, m), rs in groups.items():
    both = next(r for r in rs if r["A"] and r["S"])
    res = []
    for c in (C1, C5):
        top = max(rs, key=lambda r: float(r[c]))
        is_best = top is both
        best += is_best
        res.append(f"{c.split()[-1]}: A+S {both[c]}, {'highest' if is_best else 'not highest (max ' + top[c] + ')'}")
    print(f"   {bb} / {m}: " + "; ".join(res))
print(f"   'A and S' is highest in {best} of {2 * len(groups)} group-column cases")

print("\n5. The text's description of PointNet / ProtoNet ('Ablation study')")
pn = groups[("PointNet", "ProtoNet")]
print("   Text: 'the addition of both layers improves the performance to 57.86% and 86.16%'")
for r in pn:
    tag = "A and S" if r["A"] and r["S"] else ("A only" if r["A"] else "S only")
    print(f"   {tag:8s} {C1} {r[C1]}, {C5} {r[C5]}")

print("\n6. Table 3's 'PointNet + ProtoNet' and 'PointNet++ + ProtoNet' rows vs Table 4's rows for the same backbone and method")
for bb, key in (("PointNet", "PointNet + ProtoNet"), ("PointNet++", "PointNet++ + ProtoNet")):
    base = t3[key]
    rs = groups[(bb, "ProtoNet")]
    for c in (C1, C5):
        below = [r for r in rs if float(r[c]) < float(base[c])]
        print(f"   {key} {c}: Table 3 {base[c]}; Table 4 {bb}/ProtoNet rows below it: "
              f"{len(below)} of 3 ({', '.join(r[c] for r in rs)})")

print("\n7. Table 3 repeats a row")
a, b = t3["ProtoNet"], t3["PointNet + ProtoNet"]
same = all(a[k] == b[k] for k in a if k != "Method")
print(f"   'ProtoNet' and 'PointNet + ProtoNet' rows identical: {same} "
      f"({', '.join(a[k] for k in a if k != 'Method')})")
