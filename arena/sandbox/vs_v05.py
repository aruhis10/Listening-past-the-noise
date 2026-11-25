"""Compare log-blends against v05 (B .33 / A .11 / F_trim .56) on the shared verified OOF folds.
  python arena/sandbox/vs_v05.py "B:.33 A:.11 F_pcen:.56" "B:.3 A:.1 F_trim:.3 F_pcen:.3" ...
Pass (final day): beat v05 on plain, trainmix and uniform, with d_plain >= +0.005."""
import sys, numpy as np, gate
V05 = {"B": .33, "A": .11, "F_trim": .56}
pb = gate.per(gate.logblend(V05)); mb = gate.metrics(pb); n = len(pb)
print(f"{'v05':38s} plain {mb[0]:.4f} trainmix {mb[1]:.4f} uniform {mb[2]:.4f}")
for spec in sys.argv[1:]:
    s = {x.split(":")[0]: float(x.split(":")[1]) for x in spec.split()}
    pc = gate.per(gate.logblend(s)); d = gate.metrics(pc) - mb
    rng = np.random.RandomState(0)
    bs = np.array([gate.metrics(pc[i], i) - gate.metrics(pb[i], i) for i in (rng.randint(0, n, n) for _ in range(1000))])
    ok = d[0] >= .005 and d[1] > 0 and d[2] > 0
    print(f"{spec:38s} " + "  ".join(f"{k} {d[i]:+.4f} (P>0 {np.mean(bs[:, i] > 0):.2f})" for i, k in enumerate(["plain", "tmix", "uni"])), "PASS" if ok else "fail")
