"""Agent F on trimmed features (as in v05) + EV block (event timing + spectral concentration)."""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import evfeats
spec = importlib.util.spec_from_file_location("F_ev_trim", os.path.join(os.path.dirname(HERE), "prep", "sol_F_trim.py"))
_t = importlib.util.module_from_spec(spec); spec.loader.exec_module(_t)
_s = _t._s
_orig = _s._X
def _X(ids, audio_dir, feat_dir, fit_cols=None):
    b = _orig(ids, audio_dir, feat_dir, fit_cols); b['EV'] = evfeats.ev_block(ids, feat_dir); return b
_s._X = _X
if 'EV' not in _s.CFG['blocks']: _s.CFG['blocks'].append('EV')
fit, predict_proba = _t.fit, _t.predict_proba
