"""ML Project 4 (Listening Past the Noise): end-to-end training and submission.

Validation protocol: test labels are verified, so models are scored only on
held-out *checked* recordings (stratified K-fold). Unchecked recordings are
always training data, with labels handled by the chosen strategy.

Checked clips are 10 per class (40 for seven rare classes), so MAP@3 is
reported three ways: plain, uniform (every class equal) and trainmix (classes
weighted like the training label mix, predictions moved to that prior). Model
selection uses the mean of uniform and trainmix.

Example
-------
    python -I run.py --data data --strategy em --models logreg,ldaknn --tag em_lin
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Allow `python -I run.py` (isolated mode, recommended when reading downloaded data).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from p4 import features as F  # noqa: E402
from p4.ensemble import evaluate, finalize, make_evals  # noqa: E402
from p4.labels import STRATEGIES, build_training_rows, domain_weights  # noqa: E402
from p4.metrics import map_at_k  # noqa: E402
from p4.models import ALL_MODELS, fit_predict  # noqa: E402
from p4.priors import reweight  # noqa: E402

# The test set looks class-balanced (tools/test_prior.py), so models are chosen on
# the uniform (class-balanced) MAP@3 and submitted with a uniform prior.
OBJECTIVE = ("uniform",)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--train-audio", default=None, help="default: <data>/audio[/audio]/train")
    ap.add_argument("--test-audio", default=None, help="default: <data>/audio[/audio]/test")
    ap.add_argument("--strategy", default="em", choices=STRATEGIES)
    ap.add_argument("--models", default="logreg", help="comma list, or 'all'")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--em-rounds", type=int, default=2)
    ap.add_argument("--em-init", default="observed", choices=["observed", "checked"],
                    help="start EM from the given labels or from a checked-only model")
    ap.add_argument("--w-checked", type=float, default=2.0)
    ap.add_argument("--w-unchecked", type=float, default=1.0)
    ap.add_argument("--filter-topk", type=int, default=3)
    ap.add_argument("--relabel-conf", type=float, default=0.7)
    ap.add_argument("--rel-power", type=float, default=1.0,
                    help="classrel: unchecked weight = w_unchecked * precision**power")
    ap.add_argument("--domain-power", type=float, default=0.0,
                    help=">0: scale unchecked rows by (odds they look like checked/test clips)**power")
    ap.add_argument("--cleaner", default="logreg")
    ap.add_argument("--no-bof", action="store_true", help="skip bag-of-frames features")
    ap.add_argument("--fv", type=int, default=0,
                    help="append Fisher vectors from a GMM with this many components (0 = off)")
    ap.add_argument("--fv-only", action="store_true",
                    help="use the Fisher vectors (+ bag-of-frames) instead of the clip features")
    ap.add_argument("--extra", nargs="+", default=None,
                    help="joblib file(s) with Xtr/Xte (e.g. the team's F features from "
                         "tools/team_features.py); several files are appended in order")
    ap.add_argument("--extra-mode", default="replace", choices=["replace", "append"])
    ap.add_argument("--pseudo-from", default=None,
                    help="tag of an earlier run whose confident test predictions are "
                         "added as training rows (self-training)")
    ap.add_argument("--pseudo-variant", default="saerens")
    ap.add_argument("--pseudo-thr", type=float, default=0.9)
    ap.add_argument("--w-pseudo", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fold-seed", type=int, default=None,
                    help="random_state of the CV folds (default: --seed); fix it to bag model seeds "
                         "on identical folds")
    ap.add_argument("--feature-seed", type=int, default=None,
                    help="seed of the bag-of-frames codebook and Fisher-vector GMM (default: --seed)")
    ap.add_argument("--fast", action="store_true", help="tiny models, for smoke tests")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--features-only", action="store_true", help="build the feature cache and stop")
    ap.add_argument("--param", action="append", default=[],
                    help="model parameter, e.g. ldaknn.k80:n_neighbors=80 (repeatable)")
    ap.add_argument("--holdout-csv", default=None,
                    help="CSV with an 'id' column of checked clips to hold out entirely; reports "
                         "their MAP@3 for the 5-fold average vs a full-data refit")
    ap.add_argument("--full-only", action="store_true",
                    help="skip CV: refit every model on ALL checked + unchecked rows, predict "
                         "the test set, and add it as 'tst_full' to the existing artifact <tag>")
    return ap.parse_args()


def parse_params(items):
    """['ldaknn.k80:n_neighbors=80', ...] -> {'ldaknn.k80': {'n_neighbors': 80}}"""
    import ast
    out: dict = {}
    for item in items:
        name, kv = item.split(":", 1)
        key, val = kv.split("=", 1)
        try:
            val = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            pass
        out.setdefault(name, {})[key] = val
    return out


def id_column(df):
    return next(c for c in df.columns if c.lower() not in ("label", "checked"))


def audio_path(folder, rid):
    p = os.path.join(folder, str(rid))
    for cand in (p, p + ".wav"):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError(f"no audio for id {rid} in {folder}")


def cached_features(paths, cache_file, n_jobs):
    if os.path.exists(cache_file):
        d = joblib.load(cache_file)
        if d["paths"] == paths:
            return d["X"], d["frames"]
    t = time.time()
    X, frames = F.extract_all(paths, n_jobs=n_jobs)
    os.makedirs(os.path.dirname(cache_file), exist_ok=True)
    joblib.dump({"paths": paths, "X": X, "frames": frames}, cache_file)
    print(f"[features] {len(paths)} clips -> {X.shape[1]} dims in {time.time() - t:.0f}s")
    return X, frames


def fmt(scores: dict) -> str:
    return " ".join(f"{k}={v:.4f}" for k, v in scores.items())


def main():
    a = parse_args()
    t0 = time.time()
    tag = a.tag or f"{a.strategy}_{a.models.replace(',', '-')}_{time.strftime('%m%d_%H%M')}"
    models = ALL_MODELS if a.models == "all" else a.models.split(",")
    params = parse_params(a.param)

    train = pd.read_csv(os.path.join(a.data, "train.csv"))
    test = pd.read_csv(os.path.join(a.data, "test.csv"))
    sample_path = os.path.join(a.data, "sample_submission.csv")
    sample = pd.read_csv(sample_path) if os.path.exists(sample_path) else None
    tid, sid = id_column(train), id_column(test)
    id_col = id_column(sample) if sample is not None else sid
    # Kaggle's zip nests the audio as audio/audio/{train,test}.
    audio_root = os.path.join(a.data, "audio", "audio")
    if not os.path.isdir(audio_root):
        audio_root = os.path.join(a.data, "audio")
    tr_dir = a.train_audio or os.path.join(audio_root, "train")
    te_dir = a.test_audio or os.path.join(audio_root, "test")

    classes = np.array(sorted(train["label"].astype(str).unique()))
    c = len(classes)
    y_all = np.searchsorted(classes, train["label"].astype(str).values)
    checked = train["checked"].astype(int).values == 1
    print(f"[data] train={len(train)} (checked={checked.sum()}) test={len(test)} classes={c}")

    key = os.path.basename(os.path.abspath(a.data))
    Xtr, fr_tr = cached_features([audio_path(tr_dir, r) for r in train[tid]],
                                 f"cache/{key}_train_{F.FEATURE_VERSION}.joblib", a.n_jobs)
    Xte, fr_te = cached_features([audio_path(te_dir, r) for r in test[sid]],
                                 f"cache/{key}_test_{F.FEATURE_VERSION}.joblib", a.n_jobs)
    if a.features_only:
        print(f"[features] cached: train {Xtr.shape}, test {Xte.shape}")
        return
    fseed = a.seed if a.feature_seed is None else a.feature_seed
    if not a.no_bof:
        bof_file = f"cache/{key}_bof_{F.FEATURE_VERSION}_s{fseed}.joblib"
        if os.path.exists(bof_file):
            btr, bte = joblib.load(bof_file)
        else:
            cb = F.FrameCodebook(seed=fseed).fit(fr_tr)  # unsupervised, train audio only
            btr, bte = cb.transform(fr_tr), cb.transform(fr_te)
            joblib.dump((btr, bte), bof_file)
        Xtr = np.hstack([Xtr, btr])
        Xte = np.hstack([Xte, bte])
    if a.fv:
        fv_file = f"cache/{key}_fv{a.fv}_{F.FEATURE_VERSION}_s{fseed}.joblib"
        if os.path.exists(fv_file):
            ftr, fte = joblib.load(fv_file)
        else:
            t = time.time()
            fv = F.fisher_vectors(fr_tr + fr_te, k=a.fv, seed=fseed, fit_frames=fr_tr)
            ftr, fte = fv[: len(fr_tr)], fv[len(fr_tr):]
            joblib.dump((ftr, fte), fv_file)
            print(f"[features] Fisher vectors K={a.fv}: {ftr.shape[1]} dims in {time.time() - t:.0f}s")
        if a.fv_only:
            nb = 0 if a.no_bof else btr.shape[1]
            Xtr = np.hstack([Xtr[:, Xtr.shape[1] - nb:], ftr])
            Xte = np.hstack([Xte[:, Xte.shape[1] - nb:], fte])
        else:
            Xtr = np.hstack([Xtr, ftr])
            Xte = np.hstack([Xte, fte])
    if a.extra:
        etr, ete = [], []
        for path in a.extra:
            ex = joblib.load(path)
            assert list(ex["train_ids"]) == train[tid].astype(str).tolist(), f"{path}: train order differs"
            assert list(ex["test_ids"]) == test[sid].astype(str).tolist(), f"{path}: test order differs"
            etr.append(ex["Xtr"])
            ete.append(ex["Xte"])
        if a.extra_mode == "replace":
            Xtr, Xte = np.hstack(etr), np.hstack(ete)
        else:
            Xtr, Xte = np.hstack([Xtr, *etr]), np.hstack([Xte, *ete])
    print(f"[features] dims={Xtr.shape[1]}")

    Xh, yh = np.zeros((0, Xtr.shape[1])), np.zeros(0, int)
    if a.holdout_csv:  # checked clips removed from everything except final scoring
        hold_ids = set(pd.read_csv(a.holdout_csv, dtype=str)["id"])
        hmask = train[tid].astype(str).isin(hold_ids).values & checked
        Xh, yh = Xtr[hmask], y_all[hmask]
        checked = checked & ~hmask
        print(f"[holdout] {hmask.sum()} checked clips held out")
    unchecked = train["checked"].astype(int).values == 0  # holdout clips are in neither set
    Xc, yc = Xtr[checked], y_all[checked]
    Xu, ou = Xtr[unchecked], y_all[unchecked]
    evals, trainmix = make_evals(yc, y_all, c)

    # Optional self-training rows from an earlier run's confident test predictions.
    Xp, yp = np.zeros((0, Xtr.shape[1])), np.zeros(0, int)
    if a.pseudo_from:
        prev = joblib.load(f"artifacts/{a.pseudo_from}.joblib")
        assert list(prev["classes"]) == list(classes), "class mismatch with pseudo run"
        pp = prev["variants"][a.pseudo_variant]
        sel = pp.max(1) >= a.pseudo_thr
        Xp, yp = Xte[sel], pp[sel].argmax(1)
        print(f"[pseudo] {sel.sum()} / {len(sel)} test rows with p >= {a.pseudo_thr}")

    cfg = dict(w_checked=a.w_checked, w_unchecked=a.w_unchecked,
               inner_folds=a.inner_folds, em_rounds=a.em_rounds, em_init=a.em_init,
               filter_topk=a.filter_topk, relabel_conf=a.relabel_conf,
               rel_power=a.rel_power, cleaner=a.cleaner, fast=a.fast)

    if a.domain_power > 0:  # covariate shift: features only, no labels used
        from sklearn.metrics import roc_auc_score
        dw, dp = domain_weights(Xc, Xu, Xte, power=a.domain_power, seed=a.seed)
        dom = np.r_[np.ones(len(Xc) + len(Xte)), np.zeros(len(Xu))]
        print(f"[domain] AUC verified-vs-unchecked={roc_auc_score(dom, dp):.3f} "
              f"weights p5={np.percentile(dw, 5):.2f} p50={np.median(dw):.2f} p95={np.percentile(dw, 95):.2f}")
        cfg["u_scale"] = dw

    uniform = np.full(c, 1.0 / c)
    if a.full_only:  # final model: all 620 checked clips as training data / seeds
        art_path = f"artifacts/{tag}.joblib"
        art = joblib.load(art_path)
        Xf, yf, wf, _ = build_training_rows(Xc, yc, Xu, ou, c, a.strategy, cfg, seed=a.seed + 99)
        if len(yp):
            Xf, yf = np.vstack([Xf, Xp]), np.concatenate([yf, yp])
            wf = np.concatenate([wf, np.full(len(yp), a.w_pseudo)])
        art["tst_full"] = {}
        for m in models:
            (pt,), prior = fit_predict(m, Xf, yf, wf, [Xte], c, seed=a.seed + 99,
                                       fast=a.fast, params=params.get(m))
            art["tst_full"][m] = reweight(pt, prior, uniform)
            agree = (art["tst_full"][m].argmax(1) == art["tst"][m].argmax(1)).mean()
            print(f"[full fit] {m}: top-1 agreement with the 5-fold average {agree:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        joblib.dump(art, art_path)
        print(f"[full fit] added tst_full to {art_path}")
        return

    folds = min(a.folds, int(np.bincount(yc, minlength=c).min()))
    skf = StratifiedKFold(folds, shuffle=True, random_state=a.seed if a.fold_seed is None else a.fold_seed)
    oof = {m: np.zeros((len(yc), c)) for m in models}
    tst = {m: np.zeros((len(Xte), c)) for m in models}
    hold_cv = {m: np.zeros((len(yh), c)) for m in models}
    infos = []

    for f, (tr, va) in enumerate(skf.split(Xc, yc)):
        Xf, yf, wf, info = build_training_rows(Xc[tr], yc[tr], Xu, ou, c,
                                               a.strategy, cfg, seed=a.seed + f)
        if len(yp):
            Xf = np.vstack([Xf, Xp])
            yf = np.concatenate([yf, yp])
            wf = np.concatenate([wf, np.full(len(yp), a.w_pseudo)])
        infos.append(info)
        brief = {k: (round(v, 4) if isinstance(v, float) else "...") for k, v in info.items()}
        print(f"[fold {f}] rows={len(yf)} {brief}  ({time.time() - t0:.0f}s)", flush=True)
        for m in models:
            queries = [Xc[va], Xte] + ([Xh] if len(yh) else [])
            outs, prior = fit_predict(m, Xf, yf, wf, queries, c, seed=a.seed + f,
                                      fast=a.fast, params=params.get(m))
            oof[m][va] = reweight(outs[0], prior, uniform)
            tst[m] += reweight(outs[1], prior, uniform) / folds
            if len(yh):
                hold_cv[m] += reweight(outs[2], prior, uniform) / folds
            print(f"  {m:7s} plain MAP@3={map_at_k(yc[va], oof[m][va]):.4f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    if len(yh):  # held-out clips: 5-fold average vs one full-data refit
        Xf, yf, wf, _ = build_training_rows(Xc, yc, Xu, ou, c, a.strategy, cfg, seed=a.seed + 99)
        hw = 1.0 / np.bincount(yh, minlength=c)[yh]
        full = {}
        for m in models:
            (pt, ph), prior = fit_predict(m, Xf, yf, wf, [Xte, Xh], c, seed=a.seed + 99,
                                          fast=a.fast, params=params.get(m))
            full[m] = reweight(ph, prior, uniform)
        for name, preds in (("5-fold average", hold_cv), ("full-data refit", full)):
            avg = sum(preds.values()) / len(preds)
            print(f"[holdout] {name:16s} " + " ".join(
                f"{m}: plain={map_at_k(yh, p):.4f} balanced={map_at_k(yh, p, w=hw):.4f}"
                for m, p in preds.items())
                + f" | mean of models: plain={map_at_k(yh, avg):.4f} "
                  f"balanced={map_at_k(yh, avg, w=hw):.4f}")

    scores = {m: evaluate(oof[m], yc, evals) for m in models}

    pis = [i["pi_unchecked"] for i in infos if "pi_unchecked" in i]
    variant_priors = {"uniform": uniform, "trainmix": trainmix}
    if pis:  # EM estimate of the true class mix of the whole training set
        pi_u = np.mean(pis, 0)
        variant_priors["emmix"] = (np.bincount(yc, minlength=c) + len(ou) * pi_u) / (len(yc) + len(ou))
    res = finalize(oof, tst, yc, classes, evals, OBJECTIVE, variant_priors,
                   test[sid].values, id_col, tag, seed=a.seed)

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(dict(oof=oof, tst=tst, y_checked=yc, classes=classes, evals=evals,
                     objective=OBJECTIVE, variant_priors=variant_priors,
                     test_ids=test[sid].values, id_col=id_col, variants=res["variants"],
                     weights=res["weights"], temperature=res["temperature"], args=vars(a)),
                f"artifacts/{tag}.joblib")

    print("\n=== results: MAP@3 on held-out checked clips ===")
    for m, s in scores.items():
        print(f"  {m:7s} {fmt(s)}")
    print(f"  ENSEMBLE {fmt(res['scores'])} objective={res['objective']:.4f} "
          f"weights={ {k: round(v, 3) for k, v in res['weights'].items()} } T={res['temperature']:.2f}")
    rels = [i["rel"] for i in infos if "rel" in i]
    if rels:
        rel = np.mean(rels, 0)
        order = np.argsort(rel)
        print("  label precision by class (EM vs checked-only model): lowest "
              + ", ".join(f"{classes[k]}={rel[k]:.2f}" for k in order[:6]) + " | highest "
              + ", ".join(f"{classes[k]}={rel[k]:.2f}" for k in order[-6:]))
    for k in ("noise_rate", "changed_frac", "kept_frac", "relabelled_frac", "rel_min", "rel_max"):
        v = [i[k] for i in infos if k in i]
        if v:
            print(f"  {k}={np.mean(v):.3f}")
    print(f"  Saerens test-prior estimate, L1 distance to: "
          + " ".join(f"{k}={v:.3f}" for k, v in res["pi_test_l1"].items()))
    print(f"  prior-shift check (OOF resampled to trainmix): uniform={res['shift_uniform']:.4f} "
          f"saerens={res['shift_saerens']:.4f}")
    print(f"  submissions/{tag}_{{{','.join(res['variants'])}}}.csv  ({time.time() - t0:.0f}s)")

    os.makedirs("results", exist_ok=True)
    row = dict(tag=tag, time=time.strftime("%Y-%m-%d %H:%M"), strategy=a.strategy,
               em_init=a.em_init if a.strategy == "em" else "", models=a.models,
               cleaner=a.cleaner, domain_power=a.domain_power, folds=folds,
               w_checked=a.w_checked,
               w_unchecked=a.w_unchecked, bof=not a.no_bof, fv=a.fv, fv_only=a.fv_only,
               extra=("+".join(os.path.basename(p) for p in a.extra) + f":{a.extra_mode}"
                      if a.extra else ""),
               pseudo_from=a.pseudo_from or "", n_pseudo=len(yp), fast=a.fast,
               objective=round(res["objective"], 5),
               **{f"map_{k}": round(v, 5) for k, v in res["scores"].items()},
               temperature=round(res["temperature"], 3),
               weights=json.dumps({k: round(v, 3) for k, v in res["weights"].items()}),
               per_model=json.dumps({m: round(float(np.mean([s[k] for k in OBJECTIVE])), 5)
                                     for m, s in scores.items()}),
               seconds=round(time.time() - t0))
    log = "results/experiments.csv"
    pd.DataFrame([row]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)


if __name__ == "__main__":
    main()
