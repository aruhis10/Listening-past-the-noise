import sys, json, itertools
import numpy as np
import exp, solution as S

BASE = dict(S.CFG)


def ev(name, cfg, tag="v1"):
    S.CFG.clear(); S.CFG.update(BASE); S.CFG.update(cfg)
    base, parts, st = exp.run({}, tag)
    r = dict(name=name, blend=exp.score(base))
    for i, n in enumerate(["lr1", "lr2", "knn"]):
        r[n] = exp.score({f: parts[f][i] for f in parts})
    if st:
        r["st"] = exp.score(st)
    print(json.dumps(r), flush=True)
    return base, parts, st


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "a":
        ev("default", {})
        ev("bow1.5_fv3", dict(BOW_SCALE=1.5))
        ev("bow1_fv4", dict(BOW_SCALE=1.0, FV_SCALE=4.0))
        ev("w0.05", dict(W_UNVER=0.05, ST=False))
        ev("stat0.3", dict(STAT_SCALE=0.3, ST=False))
