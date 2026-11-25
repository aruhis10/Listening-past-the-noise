"""Load F's feature blocks for all sandbox rows once (raw, unscaled) and save to _X.npz."""
import os, sys, importlib.util
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '2')
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location('F_feats', os.path.join(ROOT, 'arena/agent_F/feats.py'))
ff = importlib.util.module_from_spec(spec); spec.loader.exec_module(ff)
SB = os.path.join(ROOT, 'arena/sandbox')
df = pd.read_csv(os.path.join(SB, 'train.csv'))
b = ff.blocks(list(df.id.astype(str)), os.path.join(SB, 'audio'), os.path.join(SB, 'features'), n_jobs=2)
names = ['CLIP', 'D', 'MOD', 'MF40', 'TEMP', 'HP']
np.savez(os.path.join(os.path.dirname(__file__), '_X.npz'), **{n: b[n] for n in names}, cols=np.array(b['CLIP_cols']))
print({n: b[n].shape for n in names}, b['CLIP_cols'][:3])
