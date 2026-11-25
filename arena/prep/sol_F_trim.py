"""Agent F, unchanged, but reading features from the trimmed/padded feature cache.
For sandbox evaluation the kit passes the original feat_dir; we redirect it to the matching trimmed dir."""
import os, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__))
F_DIR = os.path.join(os.path.dirname(HERE), "agent_F")
spec = importlib.util.spec_from_file_location("F_trim_sol", os.path.join(F_DIR, "solution.py"))
_s = importlib.util.module_from_spec(spec); spec.loader.exec_module(_s)
TRIM_SANDBOX = os.path.join(HERE, "sandbox_trim")


def _redirect(feat_dir):
    sb = os.path.abspath(os.path.join(os.path.dirname(HERE), "sandbox", "features"))
    return TRIM_SANDBOX if os.path.abspath(feat_dir) == sb else feat_dir


def fit(train_df, audio_dir, feat_dir):
    _s.fit(train_df, audio_dir, _redirect(feat_dir))


def predict_proba(ids, audio_dir, feat_dir):
    return _s.predict_proba(ids, audio_dir, _redirect(feat_dir))
