"""Agent F feature blocks. All blocks are computed from the dirs passed in; cache keyed by abs path."""
import os, hashlib
import numpy as np, pandas as pd
from scipy.fft import dct
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, '_cache')
FR = 22050 / 512.0  # frame rate (Hz)


def _key(path):
    return hashlib.md5(os.path.abspath(path).encode()).hexdigest()[:16]


# ---------------- frame-based blocks ----------------
def _frame_block(fp):
    Fm = np.load(fp).astype(np.float32)
    M128 = Fm[:, :128]
    T = len(M128)
    M128n = M128 - M128.max()
    # --- D: agent D's block (323)
    M = M128n.reshape(T, 64, 2).mean(2)
    E = M.mean(1)
    act = E >= np.percentile(E, 50) if T > 3 else np.ones(T, bool)
    dM = np.abs(np.diff(M, axis=0)).mean(0) if T > 1 else np.zeros(64)
    dblk = np.concatenate([M.mean(0), M.std(0), M[act].mean(0), np.percentile(M, 95, 0), dM,
                           [E.std(), np.mean(E > E.max() - 20), np.log(T)]])
    # --- MOD: modulation spectrum of 16 band envelopes (5 mod-freq bins) + 2D-DCT low coefs
    B16 = M128n.reshape(T, 16, 8).mean(2)
    edges = [0.5, 1, 2, 4, 8, 16, 21.5]
    if T >= 16:
        X = B16 - B16.mean(0)
        S = np.abs(np.fft.rfft(X * np.hanning(T)[:, None], axis=0)) ** 2
        f = np.fft.rfftfreq(T, 1 / FR)
        tot = S[f >= edges[0]].sum(0) + 1e-6
        mod = [np.log(S[(f >= a) & (f < b)].sum(0) / tot + 1e-4) for a, b in zip(edges[:-1], edges[1:])]
        mod = np.concatenate(mod)  # 6*16=96
        modc = np.log(S[f >= edges[0]].sum(0) + 1e-3)  # 16 total mod energy
    else:
        mod = np.full(96, np.log(1e-4)); modc = np.zeros(16)
    # 2D DCT on resampled (32 frames x 32 bands) patch
    B32 = M128n.reshape(T, 32, 4).mean(2)
    idx = np.linspace(0, T - 1, 32).round().astype(int)
    P = B32[idx]
    D2 = dct(dct(P, axis=0, norm='ortho'), axis=1, norm='ortho')[:6, :8].ravel()  # 48
    modblk = np.concatenate([mod, modc, D2])
    # --- MF40: MFCC 40 from 128 log-mel (normalised), stats of coefs 20..39 + delta std
    C = dct(M128n, axis=1, norm='ortho')[:, :40]
    Ch = C[:, 20:40]
    dC = np.diff(C, axis=0) if T > 1 else np.zeros((1, 40))
    mfblk = np.concatenate([Ch.mean(0), Ch.std(0), dC.std(0), np.abs(dC).mean(0)[:20]])  # 100
    # --- TEMP: envelope shape
    El = 10 ** (E / 10.0)
    t = np.arange(T)
    tc = (El * t).sum() / (El.sum() + 1e-12) / max(T - 1, 1)
    pk = int(np.argmax(E))
    att = np.log1p(pk / FR); dec = np.log1p((T - 1 - pk) / FR)
    thr = E.max() - 20
    above = np.where(E > thr)[0]
    att10 = np.log1p((pk - above[0]) / FR) if len(above) else 0
    # decay slope after peak (dB/s)
    if T - pk > 4:
        seg = E[pk:min(T, pk + int(FR))]
        slope = np.polyfit(np.arange(len(seg)) / FR, seg, 1)[0]
    else:
        slope = 0.0
    # onset rate from spectral flux on 64 bands
    if T > 2:
        flux = np.maximum(np.diff(M, axis=0), 0).mean(1)
        fz = (flux - flux.mean()) / (flux.std() + 1e-6)
        pkf = (fz[1:-1] > fz[:-2]) & (fz[1:-1] >= fz[2:]) & (fz[1:-1] > 1.5)
        orate = pkf.sum() / (T / FR)
        fstats = [flux.mean(), flux.std(), np.percentile(flux, 95)]
    else:
        orate = 0; fstats = [0, 0, 0]
    # envelope periodicity: max autocorr in lag 2..T/2
    if T > 16:
        e0 = E - E.mean()
        ac = np.correlate(e0, e0, 'full')[T - 1:] / (e0 @ e0 + 1e-9)
        lo, hi = 3, max(4, min(T // 2, int(4 * FR)))
        acm = ac[lo:hi].max(); acl = np.log1p(np.argmax(ac[lo:hi]) + lo)
    else:
        acm = 0; acl = 0
    # number of events (segments above thr-10)
    on = (E > E.max() - 30).astype(int)
    nseg = np.log1p(np.sum(np.diff(np.r_[0, on]) == 1))
    # spectral peakiness / tonality on 128 bands: max - median per frame on active frames
    Pk = (M128n.max(1) - np.median(M128n, 1))
    act128 = act if len(act) == T else np.ones(T, bool)
    lin = 10 ** (M128n / 10.0)
    flat = np.exp(np.log(lin + 1e-10).mean(1)) / (lin.mean(1) + 1e-10)
    argm = M128n.argmax(1) / 127.0
    tempblk = np.array([tc, att, dec, att10, slope, orate, *fstats, acm, acl, nseg,
                        Pk[act128].mean(), Pk[act128].std(), np.percentile(Pk, 90),
                        flat[act128].mean(), flat[act128].std(), argm[act128].mean(), argm[act128].std(),
                        np.abs(np.diff(argm)).mean() if T > 1 else 0])
    # --- HP: harmonic/percussive split on linear mel power (median filters, like librosa hpss)
    from scipy.ndimage import median_filter
    Lm = 10 ** (M128n / 10.0)
    Hh = median_filter(Lm, size=(17, 1), mode='reflect')
    Pp = median_filter(Lm, size=(1, 17), mode='reflect')
    mH = Hh ** 2 / (Hh ** 2 + Pp ** 2 + 1e-20)
    eH = (Lm * mH).sum(1); eP = (Lm * (1 - mH)).sum(1); eT = eH + eP + 1e-12
    r = eH / eT; w = eT / eT.sum()
    hrat = (r * w).sum()
    bb = [0, 16, 32, 64, 128]
    bh = [np.log((Lm[:, a:b] * mH[:, a:b]).sum() + 1e-10) - np.log((Lm[:, a:b] * (1 - mH[:, a:b])).sum() + 1e-10) for a, b in zip(bb[:-1], bb[1:])]
    Ld = 10 * np.log10(Lm + 1e-10)
    pkc = ((Ld[:, 1:-1] > Ld[:, :-2] + 3) & (Ld[:, 1:-1] > Ld[:, 2:] + 3) & (Ld[:, 1:-1] > -40)).sum(1)
    hpblk = np.array([hrat, np.log(hrat + 1e-4), np.log(1 - hrat + 1e-4), r.std(), np.percentile(r, 90), np.percentile(r, 10),
                      *bh, np.log1p(pkc[act128]).mean(), np.log1p(pkc).std(), np.percentile(pkc, 90)])
    return dblk, modblk, mfblk, tempblk, hpblk


# ---------------- audio-based block ----------------
def _audio_block(wp):
    import librosa, soundfile as sf
    y, sr = sf.read(wp, dtype='float32')
    if y.ndim > 1: y = y.mean(1)
    if len(y) < 2048: y = np.pad(y, (0, 2048 - len(y)))
    y = y[: sr * 12]  # cap at 12 s for speed
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    H, Pc = librosa.decompose.hpss(S, kernel_size=31)
    eH = (H ** 2).sum(0); eP = (Pc ** 2).sum(0); eT = eH + eP + 1e-10
    ratio = eH / eT
    w = eT / eT.sum()
    hr = (ratio * w).sum()
    # band-wise harmonic ratio (4 bands)
    nb = S.shape[0]; bands = [0, nb // 16, nb // 8, nb // 4, nb]
    bh = [np.log(((H[a:b] ** 2).sum() + 1e-10) / ((Pc[a:b] ** 2).sum() + 1e-10)) for a, b in zip(bands[:-1], bands[1:])]
    # chroma from harmonic part (key-invariant summary)
    ch = librosa.feature.chroma_stft(S=H ** 2, sr=sr)
    cm = ch.mean(1); cs = np.sort(cm)[::-1]
    cent = -(ch / (ch.sum(0, keepdims=True) + 1e-10) * np.log(ch / (ch.sum(0, keepdims=True) + 1e-10) + 1e-10)).sum(0)
    # pitch salience via spectral autocorrelation peak (crude f0 strength) on frames
    fl = librosa.feature.spectral_flatness(S=S)[0]
    # spectral peaks count per frame (prominent peaks)
    Sd = librosa.amplitude_to_db(S, ref=np.max)
    pkc = ((Sd[1:-1] > Sd[:-2]) & (Sd[1:-1] > Sd[2:]) & (Sd[1:-1] > -40)).sum(0)
    zc = librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=512)[0]
    return np.array([hr, np.log(hr + 1e-4), np.log(1 - hr + 1e-4), ratio.std(), np.percentile(ratio, 90), np.percentile(ratio, 10),
                     *bh, *cs[:4], cs[0] - cs[-1], cent.mean(), cent.std(),
                     np.log(fl + 1e-8).mean(), np.log(fl + 1e-8).std(), np.log1p(pkc).mean(), np.log1p(pkc).std(),
                     zc.std(), np.percentile(zc, 90)])


def _cached(name, ids, paths, fn, n_jobs=1):
    os.makedirs(CACHE, exist_ok=True)
    out = [None] * len(ids)
    todo = []
    for k, p in enumerate(paths):
        cp = os.path.join(CACHE, name + '_' + _key(p) + '.npy')
        if os.path.exists(cp):
            out[k] = np.load(cp, allow_pickle=True)
        else:
            todo.append(k)
    if todo:
        res = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(fn)(paths[k]) for k in todo)
        for k, r in zip(todo, res):
            if isinstance(r, tuple):
                r = np.array([np.asarray(a, np.float64) for a in r], dtype=object)
            out[k] = r
            np.save(os.path.join(CACHE, name + '_' + _key(paths[k]) + '.npy'), r, allow_pickle=True)
    return out


def blocks(ids, audio_dir, feat_dir, use_audio=False, n_jobs=2, cols=None):
    ids = list(ids)
    fps = [os.path.join(feat_dir, 'frames', i + '.npy') for i in ids]
    fr = _cached('fr', ids, fps, _frame_block, n_jobs)
    out = {}
    for j, nm in enumerate(['D', 'MOD', 'MF40', 'TEMP', 'HP']):
        out[nm] = np.nan_to_num(np.array([np.asarray(r[j], np.float64) for r in fr]))
    F = pd.read_csv(os.path.join(feat_dir, 'clip_features.csv'), dtype={'id': str}).set_index('id').loc[ids]
    if cols is not None:
        F = F[cols]  # pin column order learned at fit
    X = F.values.astype(np.float64)
    jd = list(F.columns).index('duration')
    X[:, jd] = np.log(np.maximum(X[:, jd], 1e-3))
    out['CLIP'] = np.nan_to_num(X)
    out['CLIP_cols'] = list(F.columns)
    if use_audio:
        wps = [os.path.join(audio_dir, i + '.wav') for i in ids]
        au = _cached('au', ids, wps, _audio_block, n_jobs)
        out['AUD'] = np.nan_to_num(np.array(au, dtype=np.float64))
    return out
