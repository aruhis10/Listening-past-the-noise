"""Agent F, unchanged, on PCEN-filtered frames (arena/prep/featurize_pcen.py). Sandbox feat_dir is redirected."""
import os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("F_pcen_sol", os.path.join(os.path.dirname(HERE), "agent_F", "solution.py"))
_s = importlib.util.module_from_spec(spec); spec.loader.exec_module(_s)
PCEN_SANDBOX = os.path.join(HERE, "sandbox_pcen")

def _redirect(feat_dir):
    sb = os.path.abspath(os.path.join(os.path.dirname(HERE), "sandbox", "features"))
    return PCEN_SANDBOX if os.path.abspath(feat_dir) == sb else feat_dir

def fit(train_df, audio_dir, feat_dir): _s.fit(train_df, audio_dir, _redirect(feat_dir))
def predict_proba(ids, audio_dir, feat_dir): return _s.predict_proba(ids, audio_dir, _redirect(feat_dir))
