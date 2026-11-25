"""Sweep transduction configs through the harness (same folds/pools); prints base + final per config."""
import sys, json, warnings
warnings.filterwarnings('ignore')
import harness

CONFIGS = {
    'ls03': dict(ls_w=0.03),
    'ls1s2': dict(ls_w=0.1, sharp=2.0),
    'ls1c': dict(ls_w=1.0, sharp=3.0, ls_conf=True),
    'pl01': dict(pl_w=0.1),
    'pl03': dict(pl_w=0.3),
    'pl1': dict(pl_w=1.0),
    'pl03t5': dict(pl_w=0.3, tau=0.5),
    'pl1t7': dict(pl_w=1.0, tau=0.7),
    'pl03lda': dict(pl_w=0.3, pl_lda=True),
    'tsc': dict(trans_scaler=True, rounds=0),
    'pl03r2': dict(pl_w=0.3, rounds=2),
}
names = sys.argv[1:] or list(CONFIGS)
for n in names:
    T = CONFIGS[n]
    oof = harness.main(n, T)
