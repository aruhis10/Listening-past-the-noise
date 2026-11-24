import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from blend import Blend
_b = Blend(['agent_D','agent_B','agent_A'])
fit = _b.fit
predict_proba = _b.predict_proba
