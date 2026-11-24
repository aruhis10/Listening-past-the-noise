"""Weighted blend of arena agents. Blend(['agent_D','agent_B'], weights=[.5,.5], mode='prob'|'log')."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sandbox"))
import kit  # noqa


def _load_isolated(agent):
    """Load an agent's solution.py so that its helper modules (e.g. feats.py) don't collide with
    same-named helpers of other agents in sys.modules."""
    adir = os.path.abspath(os.path.join(HERE, "..", agent))
    before = set(sys.modules)
    # drop cached helper modules that live in OTHER agent folders
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None) or ""
        if os.sep + "arena" + os.sep + "agent_" in f and not f.startswith(adir):
            del sys.modules[name]
    mod = kit.load_solution(os.path.join(adir, "solution.py"))
    for name in set(sys.modules) - before:  # forget this agent's helpers by name; mod keeps its refs
        f = getattr(sys.modules[name], "__file__", None) or ""
        if f.startswith(adir):
            del sys.modules[name]
    return mod


class Blend:
    def __init__(self, agents, weights=None, mode="prob"):
        self.mods = [_load_isolated(a) for a in agents]
        self.w = np.ones(len(agents)) / len(agents) if weights is None else np.asarray(weights, float) / np.sum(weights)
        self.mode = mode

    def fit(self, train_df, audio_dir, feat_dir):
        for m, w in zip(self.mods, self.w):
            if w > 0:
                m.fit(train_df, audio_dir, feat_dir)

    def predict_proba(self, ids, audio_dir, feat_dir):
        out = 0
        for m, w in zip(self.mods, self.w):
            if w <= 0:
                continue
            p = np.asarray(m.predict_proba(ids, audio_dir, feat_dir), float)
            p = p / p.sum(1, keepdims=True)
            out = out + w * (np.log(np.clip(p, 1e-6, 1)) if self.mode == "log" else p)
        if self.mode == "log":
            out = np.exp(out - out.max(1, keepdims=True))
        return out / out.sum(1, keepdims=True)
