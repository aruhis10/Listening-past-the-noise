"""Rank-level fusion of submission CSVs (top-3 lists). usage: rankfuse.py OUT file:w [file:w ...]"""
import csv, sys
from collections import defaultdict
R = [1.0, 0.45, 0.25]           # score for rank 1/2/3
out, specs = sys.argv[1], [a.rsplit(":", 1) for a in sys.argv[2:]]
subs = [({r["id"]: r["label"].split() for r in csv.DictReader(open(f))}, float(w)) for f, w in specs]
ids = [r["id"] for r in csv.DictReader(open(specs[0][0]))]
assert all(set(s) == set(ids) for s, _ in subs) and len(ids) == 1592
rows = []
for i in ids:
    sc = defaultdict(float)
    for k, (s, w) in enumerate(subs):
        for r, c in enumerate(s[i][:3]): sc[c] += w * R[r] + 1e-6 * (len(subs) - k) * (3 - r)  # tie-break: earlier file
    rows.append((i, " ".join(sorted(sc, key=lambda c: -sc[c])[:3])))
with open(out, "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["id", "label"]); wr.writerows(rows)
base = subs[0][0]
print(out, "top1 changed vs first file: %.3f" % (sum(base[i][0] != l.split()[0] for i, l in rows) / len(rows)))
