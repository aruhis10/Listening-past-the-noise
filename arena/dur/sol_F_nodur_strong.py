import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nodur_base import make
_s = make("strong")
fit = _s.fit
predict_proba = _s.predict_proba
