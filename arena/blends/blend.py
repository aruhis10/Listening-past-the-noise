"""Probability-average blend of arena agents. Usage: make a solution via make(['agent_D','agent_B'])."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sandbox"))
import kit  # noqa


class Blend:
    def __init__(self, agents):
        self.mods = [kit.load_solution(os.path.join(HERE, "..", a, "solution.py")) for a in agents]

    def fit(self, train_df, audio_dir, feat_dir):
        for m in self.mods:
            m.fit(train_df, audio_dir, feat_dir)

    def predict_proba(self, ids, audio_dir, feat_dir):
        ps = [np.asarray(m.predict_proba(ids, audio_dir, feat_dir), float) for m in self.mods]
        return np.mean([p / p.sum(1, keepdims=True) for p in ps], 0)
