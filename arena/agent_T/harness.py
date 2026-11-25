"""Honest transductive simulation. Kit folds over verified sandbox rows; per fold a seeded POOL of
1,500 unverified clips is removed from training; U = fold-query + pool is predicted jointly; only
fold-query rows are scored.  Usage: python harness.py NAME [JSON_T_CONFIG] [save]"""
import os, sys, json, time
import numpy as np
from sklearn.model_selection import StratifiedKFold
HERE = os.path.dirname(os.path.abspath(__file__)); AR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(AR, 'sandbox')); sys.path.insert(0, HERE)
import kit, tcore

NPOOL = 1500
df = kit.load_train()
Xz = np.load(os.path.join(HERE, '_X.npz'))
B = {n: Xz[n] for n in tcore.BLOCKS}
pos = {i: k for k, i in enumerate(df.id)}
ver = df[df.checked == 1].reset_index(drop=True)
unv_idx = np.where(df.checked.values == 0)[0]
yall = np.array([kit.CIDX[l] for l in df.label]); vall = df.checked.values == 1
_c = ver.label.value_counts(); WU = ver.label.map(1 / _c).values


def folds():
    for f, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(ver, ver.label)):
        q = np.array([pos[i] for i in ver.id.iloc[te]])
        pool = np.random.RandomState(1000 + f).choice(unv_idx, NPOOL, replace=False)
        tr = np.setdiff1d(np.arange(len(df)), np.concatenate([q, pool]))
        yield f, te, q, pool, tr


def report(name, k, P):
    m, mp = kit.scores(ver.label, P)
    per = kit.map3_per(ver.label, P)
    print(f'[{name}] {k:6s} plain {m:.4f} trainmix {mp:.4f} uniform {(per*WU).sum()/WU.sum():.4f}', flush=True)


def main(name, T, save=False):
    oof = {}
    t0 = time.time()
    for f, te, q, pool, tr in folds():
        u = np.concatenate([q, pool])
        sub = lambda idx: {n: B[n][idx] for n in tcore.BLOCKS}
        out = tcore.run(sub(tr), yall[tr], vall[tr], sub(u), T)
        for k, P in out.items():
            oof.setdefault(k, np.zeros((len(ver), 41)))[te] = P[:len(q)]
        print(f'[{name}] fold {f} {time.time()-t0:.0f}s', flush=True)
    for k, P in oof.items():
        report(name, k, P)
    np.savez(os.path.join(HERE, f'_oof_{name}.npz'), **oof)
    if save:
        np.save(os.path.join(kit.OOF_DIR, 'T_base.npy'), oof['base'])
        np.save(os.path.join(kit.OOF_DIR, 'T.npy'), oof['final'])
    return oof


if __name__ == '__main__':
    main(sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else None, len(sys.argv) > 3)
