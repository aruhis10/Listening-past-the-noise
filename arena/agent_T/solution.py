"""Agent T (Round 3): F's features + LR / LDA-kNN, with transduction over the full prediction set.
predict_proba(ids) treats all ids as one unlabelled set U (e.g. the 1,592 test clips) and applies
tcore.run(..., T=TCFG). See REPORT.md."""
import os, sys, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AR = os.path.dirname(HERE)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


ffeats = _load('agentF_feats', os.path.join(AR, 'agent_F', 'feats.py'))  # by path: avoid name clashes
tcore = _load('agentT_tcore', os.path.join(HERE, 'tcore.py'))

CLASSES = [f"C{i:02d}" for i in range(1, 42)]
CIDX = {c: i for i, c in enumerate(CLASSES)}
TCFG = None  # set below after the sweep
_S = {}


def fit(train_df, audio_dir, feat_dir):
    b = ffeats.blocks(list(train_df.id.astype(str)), audio_dir, feat_dir, n_jobs=2)
    _S.update(b={n: b[n] for n in tcore.BLOCKS}, cols=b['CLIP_cols'],
              y=np.array([CIDX[l] for l in train_df.label]), v=train_df.checked.values == 1)


def predict_proba(ids, audio_dir, feat_dir):
    b = ffeats.blocks([str(i) for i in ids], audio_dir, feat_dir, n_jobs=2, cols=_S['cols'])
    out = tcore.run(_S['b'], _S['y'], _S['v'], {n: b[n] for n in tcore.BLOCKS}, TCFG)
    P = out['final'] if TCFG else out['base']
    return P / P.sum(1, keepdims=True)
