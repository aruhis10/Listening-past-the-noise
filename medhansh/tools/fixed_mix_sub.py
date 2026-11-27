"""Submission file from a fixed mix, with the same test post-processing as Prajeet's pk08g and
pk09a (src/make_fixed_sub.py on prajeet/blend-fusion): members averaged with equal weights,
mixed `--mix` with a graph's test probabilities, Sinkhorn balance 0.5, then a 0.05 anchor
(+[1, .45, .25]) toward the ranks of the submitted final_top5 file.

    python -I tools/fixed_mix_sub.py --members decoupled_v4:ldaprop2.v4ust fbag_v4ust_s1:ldaprop2.v4ust ... \
        --graph cache/v09K --out submissions/r7_bag_graphK.csv --compare submissions/team/sub_pk09a_bag9_graph.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p4.priors import sinkhorn_balance  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--members", nargs="+", required=True, help="artifact:model, averaged with equal weights")
ap.add_argument("--graph", default="cache/v09", help="prefix of <p>_test.npy")
ap.add_argument("--mix", type=float, default=0.6)
ap.add_argument("--anchor-csv", default="submissions/final_top5_uniform_bal0.5.csv")
ap.add_argument("--anchor", type=float, default=0.05)
ap.add_argument("--balance", type=float, default=0.5)
ap.add_argument("--out", required=True)
ap.add_argument("--compare", nargs="*", default=[])
a = ap.parse_args()

CL = [f"C{i:02d}" for i in range(1, 42)]
nz = lambda p: np.clip(p, 1e-9, None) / np.clip(p, 1e-9, None).sum(1, keepdims=True)  # noqa: E731
ids = [str(i) for i in joblib.load("artifacts/multiview_noisy.joblib")["test_ids"]]
tst = 0
for mem in a.members:
    tag, m = mem.split(":")
    art = joblib.load(os.path.join("artifacts", tag + ".joblib"))
    assert [str(i) for i in art["test_ids"]] == ids and list(art["classes"]) == CL, tag
    tst = tst + nz(np.asarray(art["tst"][m])) / len(a.members)
tst = a.mix * tst + (1 - a.mix) * nz(np.load(a.graph + "_test.npy"))
P = sinkhorn_balance(nz(tst), strength=a.balance)
anchor = pd.read_csv(a.anchor_csv, dtype={"id": str}).set_index("id")["label"].loc[ids]
R = np.zeros_like(P)
for i, lab in enumerate(anchor):
    for r, c in enumerate(lab.split()):
        R[i, CL.index(c)] = [1, .45, .25][r]
top = np.argsort(-(P + a.anchor * R), 1)[:, :3]
df = pd.DataFrame({"id": ids, "label": [" ".join(CL[j] for j in r) for r in top]})
ss = pd.read_csv(os.path.join("data", "sample_submission.csv"), dtype={"id": str})
assert list(df.columns) == list(ss.columns) and list(df["id"]) == list(ss["id"]) and len(df) == 1592
assert df["label"].map(lambda s: len(set(s.split())) == 3).all()
df.to_csv(a.out, index=False)
np.save(a.out.replace(".csv", "_tst.npy"), nz(tst))
print(f"wrote {a.out} ({len(a.members)} members, mix {a.mix}, graph {a.graph})")
t1 = df["label"].str.split().str[0].values
for c in a.compare:
    o = pd.read_csv(c, dtype={"id": str}).set_index("id")["label"].loc[ids]
    t3 = np.mean([len(set(x.split()) & set(y.split())) / 3 for x, y in zip(df["label"], o)])
    print(f"vs {os.path.basename(c)}: top-1 same {np.mean(t1 == o.str.split().str[0].values):.3f}, "
          f"top-3 overlap {t3:.3f}")
