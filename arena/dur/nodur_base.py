"""Agent F with duration/length features neutralised (set constant -> zero after StandardScaler).
MODE 'mild': CLIP duration + D-block log(T).  MODE 'strong': + TEMP attack/decay/att10 (s), log #segments, periodicity lag."""
import os, sys, importlib.util
import numpy as np
F_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "agent_F")


def make(mode):
    spec = importlib.util.spec_from_file_location(f"F_nodur_{mode}", os.path.join(F_DIR, "solution.py"))
    sol = importlib.util.module_from_spec(spec); spec.loader.exec_module(sol)
    orig = sol.feats.blocks

    def blocks(ids, audio_dir, feat_dir, use_audio=False, n_jobs=2, cols=None):
        b = orig(ids, audio_dir, feat_dir, use_audio=use_audio, n_jobs=n_jobs, cols=cols)
        b['CLIP'] = b['CLIP'].copy(); b['CLIP'][:, b['CLIP_cols'].index('duration')] = 0.0
        b['D'] = b['D'].copy(); b['D'][:, 322] = 0.0              # log(T)
        if mode == 'strong':
            b['TEMP'] = b['TEMP'].copy(); b['TEMP'][:, [1, 2, 3, 10, 11]] = 0.0  # att, dec, att10, acl, nseg
        return b
    sol._X = lambda ids, audio_dir, feat_dir, fit_cols=None: blocks(ids, audio_dir, feat_dir, n_jobs=2, cols=fit_cols)
    return sol
