"""Reference baseline (from EDA): standardized clip stats + LogReg, unverified weight 0.3."""
import os, sys
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sandbox"))
import kit  # noqa

_m = None


def _X(ids, feat_dir):
    f = kit.load_clip_features(feat_dir, ids)
    return np.nan_to_num(f.drop(columns="id").values.astype(float))


def fit(train_df, audio_dir, feat_dir):
    global _m
    X = _X(train_df.id, feat_dir); y = train_df.label.map(kit.CIDX).values
    w = np.where(train_df.checked.values == 1, 1.0, 0.3)
    _m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
    _m.fit(X, y, logisticregression__sample_weight=w)


def predict_proba(ids, audio_dir, feat_dir):
    return _m.predict_proba(_X(ids, feat_dir))
