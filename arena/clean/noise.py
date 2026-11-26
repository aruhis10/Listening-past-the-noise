"""Noise-aware soft labels with a CHECKED-ONLY judge (noise_pipeline_explanation.md sec. 11.3-11.5, with fixes):
- judge = LogReg trained on checked rows only (it never sees a noisy label);
- per-class noise rate from judge disagreement, corrected for the judge's own per-class recall (CV on checked rows):
      d_j = (1-rho_j)(1-a_j) + rho_j(1-eps)   =>   rho_j = (d_j - (1-a_j)) / (a_j - eps)
- confusion-aware posterior for an unchecked row with given label j:
      q(c) proportional to p_judge(c) * P(given=j | true=c),  P = (1-rho_c) if c==j else rho_c * M[c, j]
  where M[c, :] (where wrong labels of true class c go) is estimated from the judge's soft assignments."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold


def judge_probs(Z, y, ver, C=0.1, seed=0):
    """Judge posteriors for all rows (checked rows out-of-fold) and shrunk per-class recall on checked rows."""
    n = len(y); P = np.zeros((n, 41)); vi = np.flatnonzero(ver); ui = np.flatnonzero(~ver)
    m = LogisticRegression(C=C, max_iter=1000).fit(Z[vi], y[vi])
    P[np.ix_(ui, m.classes_)] = m.predict_proba(Z[ui])
    k = int(max(2, min(5, np.bincount(y[vi])[np.bincount(y[vi]) > 0].min())))
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(vi, y[vi]):
        mm = LogisticRegression(C=C, max_iter=1000).fit(Z[vi[tr]], y[vi[tr]])
        pp = np.zeros((len(te), 41)); pp[:, mm.classes_] = mm.predict_proba(Z[vi[te]]); P[vi[te]] = pp
    top = P[vi].argmax(1)
    rec = np.array([(top[y[vi] == c] == c).mean() if (y[vi] == c).any() else np.nan for c in range(41)])
    g = np.nanmean(rec); cnt = np.bincount(y[vi], minlength=41)
    rec = (np.nan_to_num(rec, nan=g) * cnt + 10 * g) / (cnt + 10)
    return P, rec


def soft_labels(P, y, ver, rec, eps=0.02, shrink=30, off_prior=1.0):
    u = ~ver; g = y[u]; Pu = P[u]; top = Pu.argmax(1)
    d = np.array([(top[g == j] != j).mean() if (g == j).any() else np.nan for j in range(41)])
    cnt = np.bincount(g, minlength=41)
    rho = np.clip((d - (1 - rec)) / np.maximum(rec - eps, .05), .02, .95)
    rho = np.nan_to_num(rho, nan=np.nanmean(rho))
    G = (rho * cnt).sum() / cnt.sum(); rho = (rho * cnt + shrink * G) / (cnt + shrink)
    N = np.zeros((41, 41)); np.add.at(N.T, g, Pu)          # N[c, j] = judge mass on true c among rows given j
    N += off_prior / 41; np.fill_diagonal(N, 0); M = N / N.sum(1, keepdims=True)
    L = rho[:, None] * M; L[np.arange(41), np.arange(41)] = 1 - rho   # L[c, j] = P(given j | true c)
    Q = Pu * L[:, g].T; Q /= Q.sum(1, keepdims=True) + 1e-12
    info = dict(noise_rate=float(1 - Q[np.arange(len(g)), g].mean()), rho_mean=float(G), judge_recall=float(rec.mean()))
    return Q, info
