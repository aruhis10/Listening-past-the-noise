"""Build the full-sandbox feature dict once (from F's warm cache) and save to _X.npz."""
import os, sys, importlib.util, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); AR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(AR, 'sandbox')); import kit
spec = importlib.util.spec_from_file_location('F_feats', os.path.join(AR, 'agent_F', 'feats.py'))
ff = importlib.util.module_from_spec(spec); spec.loader.exec_module(ff)
t = time.time(); df = kit.load_train()
b = ff.blocks(list(df.id), kit.AUDIO_DIR, kit.FEAT_DIR, n_jobs=2)
np.savez(os.path.join(HERE, '_X.npz'), **{k: v for k, v in b.items() if k != 'CLIP_cols'}, cols=np.array(b['CLIP_cols']))
print({k: np.shape(v) for k, v in b.items()}, time.time() - t)
