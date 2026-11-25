"""Agent F (sol_F_pcen) + HIT block (arena/event/hitfeats.py)."""
import os, sys, importlib.util
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import hitfeats
spec = importlib.util.spec_from_file_location("F_pcen_hit_base", os.path.join(os.path.dirname(HERE), "prep", "sol_F_pcen.py"))
_t = importlib.util.module_from_spec(spec); spec.loader.exec_module(_t)
_s = _t._s; _orig = _s._X
def _X(ids, audio_dir, feat_dir, fit_cols=None):
    b = _orig(ids, audio_dir, feat_dir, fit_cols); b['HIT'] = hitfeats.hit_block(ids, feat_dir); return b
_s._X = _X
if 'HIT' not in _s.CFG['blocks']: _s.CFG['blocks'].append('HIT')
fit, predict_proba = _t.fit, _t.predict_proba
