"""Handcrafted frame-level descriptors computed from <feat_dir>/frames/<id>.npy."""
import os, numpy as np, pandas as pd

def skew(x, axis=0):
    x = np.asarray(x, np.float64); m = x.mean(axis, keepdims=True); d = x - m
    m2 = (d**2).mean(axis); m3 = (d**3).mean(axis)
    return np.where(m2 > 1e-12, m3 / np.maximum(m2, 1e-12)**1.5, 0.0)
def kurtosis(x, axis=0):
    x = np.asarray(x, np.float64); m = x.mean(axis, keepdims=True); d = x - m
    m2 = (d**2).mean(axis); m4 = (d**4).mean(axis)
    return np.where(m2 > 1e-12, m4 / np.maximum(m2, 1e-12)**2 - 3, 0.0)
from joblib import Parallel, delayed

NAMES32 = {nm: [f'{nm}{i}' for i in range(32)] for nm in ('m_mu','m_sd','m_p10_','m_p90_','m_sk','m_ku','am_shape')}

def _one(path):
    F = np.load(path).astype(np.float32)
    if F.ndim != 2 or F.shape[0] == 0:
        F = np.zeros((1, 148), np.float32)
    mel = F[:, :128]; mf = F[:, 128:]
    T = mel.shape[0]
    out = {}
    # power envelope
    p = 10 ** (mel / 10.0)
    e = 10 * np.log10(p.sum(1) + 1e-10)
    emax = e.max()
    out['nframes_log'] = np.log1p(T)
    for q in (5, 25, 50, 75, 95):
        out[f'env_p{q}'] = np.percentile(e, q) - emax
    out['env_std'] = e.std(); out['env_skew'] = float(skew(e)) if T > 2 else 0; out['env_kurt'] = float(kurtosis(e)) if T > 3 else 0
    act = e > emax - 20
    out['active_frac'] = act.mean(); out['active_frac30'] = (e > emax - 30).mean(); out['active_frac10'] = (e > emax - 10).mean()
    out['active_dur'] = act.sum() * 512 / 22050
    # number of active segments (onsets)
    d = np.diff(act.astype(int)); nseg = (d == 1).sum() + int(act[0])
    out['n_segments'] = nseg; out['seg_rate'] = nseg / (T * 512 / 22050 + 1e-3)
    de = np.diff(e) if T > 1 else np.zeros(1)
    out['denv_pos_mean'] = np.clip(de, 0, None).mean(); out['denv_std'] = de.std(); out['denv_max'] = de.max()
    out['argmax_pos'] = np.argmax(e) / T
    # attack/decay: frames from start to peak, peak to end-drop
    out['attack_t'] = np.argmax(e) * 512 / 22050
    # spectral flux on normalized mel
    if T > 1:
        fl = np.sqrt((np.clip(np.diff(mel, axis=0), 0, None) ** 2).mean(1))
    else:
        fl = np.zeros(1)
    out['flux_mean'] = fl.mean(); out['flux_std'] = fl.std(); out['flux_p90'] = np.percentile(fl, 90); out['flux_max'] = fl.max()
    # per-clip normalised mel (dB relative to clip max), 32 bands
    mn = mel - mel.max()
    m32 = mn.reshape(T, 32, 4).mean(2)
    mu = m32.mean(0); sd = m32.std(0)
    pct = np.percentile(m32, [10, 50, 90], axis=0)
    sk = skew(m32, axis=0) if T > 2 else np.zeros(32); ku = kurtosis(m32, axis=0) if T > 3 else np.zeros(32)
    sk = np.nan_to_num(sk); ku = np.nan_to_num(ku)
    # active-frame spectrum (mean over loud frames), shape normalised
    am = m32[act].mean(0)
    am_shape = am - am.mean()
    for nm, arr in (('m_mu', mu), ('m_sd', sd), ('m_p10_', pct[0]), ('m_p90_', pct[2]), ('m_sk', sk), ('m_ku', ku), ('am_shape', am_shape)):
        out.update(zip(NAMES32[nm], arr.tolist()))
    # mel-centroid trajectory
    pn = p / (p.sum(1, keepdims=True) + 1e-10)
    cen = (pn * np.arange(128)).sum(1)
    w = act if act.sum() > 0 else np.ones(T, bool)
    out['cen_mean'] = cen[w].mean(); out['cen_std'] = cen[w].std(); out['cen_p10'] = np.percentile(cen[w], 10); out['cen_p90'] = np.percentile(cen[w], 90)
    ent = -(pn * np.log(pn + 1e-12)).sum(1)
    out['sent_mean'] = ent[w].mean(); out['sent_std'] = ent[w].std()
    # spectral flatness on mel
    flat = np.exp(np.log(p + 1e-12).mean(1)) / (p.mean(1) + 1e-12)
    out['flat_mean'] = flat[w].mean(); out['flat_std'] = flat[w].std()
    # MFCC over active frames + skew/kurt + autocorr (periodicity)
    mfa = mf[w]
    out.update(zip([f'mfa_mu{i}' for i in range(20)], mfa.mean(0).tolist()))
    out.update(zip([f'mfa_sd{i}' for i in range(20)], mfa.std(0).tolist()))
    msk = np.nan_to_num(skew(mf, axis=0)) if T > 2 else np.zeros(20)
    mku = np.nan_to_num(kurtosis(mf, axis=0)) if T > 3 else np.zeros(20)
    out.update(zip([f'mf_sk{i}' for i in range(13)], msk[:13].tolist()))
    out.update(zip([f'mf_ku{i}' for i in range(13)], mku[:13].tolist()))
    # envelope autocorrelation: periodicity
    if T > 8:
        x = e - e.mean(); ac = np.correlate(x, x, 'full')[T - 1:]; ac = ac / (ac[0] + 1e-9)
        lagmax = min(T - 1, 200)
        sub = ac[2:lagmax + 1]
        out['ac_max'] = sub.max() if len(sub) else 0; out['ac_lag'] = (np.argmax(sub) + 2) if len(sub) else 0
        out['ac_mean'] = sub.mean() if len(sub) else 0
    else:
        out['ac_max'] = 0; out['ac_lag'] = 0; out['ac_mean'] = 0
    # temporal thirds of mfcc mean (beginning / middle / end)
    thirds = np.array_split(np.arange(T), 3)
    for j, idx in enumerate(thirds):
        if len(idx) == 0: idx = np.arange(T)
        out.update(zip([f'mf_t{j}_{i}' for i in range(6)], mf[idx, :6].mean(0).tolist()))
        out[f'env_t{j}'] = e[idx].mean() - emax
    return out

def frame_features(ids, feat_dir, n_jobs=2):
    paths = [os.path.join(feat_dir, 'frames', i + '.npy') for i in ids]
    rows = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(_one)(p) for p in paths)
    df = pd.DataFrame(rows); df.insert(0, 'id', list(ids))
    return df
