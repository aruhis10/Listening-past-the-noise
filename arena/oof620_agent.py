"""OOF probabilities of an arena agent on ALL 620 checked clips with medhansh/run.py's folds
(StratifiedKFold(5, shuffle=True, random_state=42) over checked rows in train.csv order), plus the fold-averaged
test prediction. Unchecked rows always train; held-out checked rows are removed from training entirely.
Usage: python arena/oof620_agent.py arena/agent_B/solution.py B  -> arena/oof620/B_oof.npy, B_tst.npy"""
import os, sys, time, importlib.util, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sol, tag = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.dirname(os.path.abspath(sol))); sys.path.insert(0, os.path.join(ROOT, "arena", "sandbox"))
tr = pd.read_csv(os.path.join(ROOT, "data", "train.csv")); te = pd.read_csv(os.path.join(ROOT, "data", "test.csv"))
CL = [f"C{i:02d}" for i in range(1, 42)]; ver = tr[tr.checked == 1].reset_index(drop=True); y = ver.label.map(CL.index).values
A_TR, F_TR = os.path.join(ROOT, "data/audio/audio/train"), os.path.join(ROOT, "work/full_train/features")
A_TE, F_TE = os.path.join(ROOT, "data/audio/audio/test"), os.path.join(ROOT, "work/test/features")
oof, tst = np.zeros((len(ver), 41)), np.zeros((len(te), 41))
for f, (_, va) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(y, y)):
    t = time.time(); spec = importlib.util.spec_from_file_location(f"sol{f}", sol); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.fit(tr[~tr.id.isin(ver.id[va])].reset_index(drop=True), A_TR, F_TR)
    oof[va] = mod.predict_proba(list(ver.id[va]), A_TR, F_TR); tst += mod.predict_proba(list(te.id), A_TE, F_TE) / 5
    r = (oof[va] > oof[va, y[va]][:, None]).sum(1); print(f"fold {f}: MAP@3 {np.where(r < 3, 1 / (r + 1), 0).mean():.4f} ({time.time()-t:.0f}s)", flush=True)
r = (oof > oof[np.arange(len(y)), y][:, None]).sum(1); ap = np.where(r < 3, 1 / (r + 1), 0); w = 1 / np.bincount(y, minlength=41)[y]
print(f"[{tag}] OOF620 plain {ap.mean():.4f} uniform {(ap * w).sum() / w.sum():.4f}")
os.makedirs(os.path.join(ROOT, "arena", "oof620"), exist_ok=True)
np.save(os.path.join(ROOT, "arena", "oof620", f"{tag}_oof.npy"), oof); np.save(os.path.join(ROOT, "arena", "oof620", f"{tag}_tst.npy"), tst)
