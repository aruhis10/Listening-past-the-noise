"""Evaluation, ensembling, calibration, test-prior variants and submission writing.

All model outputs are kept as *uniform-prior* posteriors. An evaluation is a
pair (row weights, class prior): the rows are re-weighted to a target class mix
and the predictions are moved to that mix's prior before ranking. Ranking by
p * prior is the same as ranking the re-normalised posterior.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .metrics import accuracy, log_loss, map_at_k
from .priors import apply_temperature, fit_temperature, normalize, reweight, saerens_em


def make_evals(y_checked, y_all, c):
    """plain / uniform / trainmix evaluations for the checked clips."""
    cnt = np.bincount(y_checked, minlength=c).astype(float)
    trainmix = np.bincount(y_all, minlength=c) / len(y_all)
    evals = {"plain": (None, None),
             "uniform": (1.0 / cnt[y_checked], None),
             "trainmix": (trainmix[y_checked] / cnt[y_checked], trainmix)}
    return evals, trainmix


def evaluate(p, y, evals) -> dict:
    out = {}
    for name, (w, prior) in evals.items():
        q = p if prior is None else p * prior
        out[name] = map_at_k(y, q, w=w)
    return out


def objective(p, y, evals, keys) -> float:
    s = evaluate(p, y, {k: evals[k] for k in keys})
    return float(np.mean(list(s.values())))


def greedy_ensemble(oof: dict, y, evals, keys, steps: int = 40) -> dict:
    """Caruana forward selection with replacement (log loss breaks ties)."""
    names = list(oof)
    if len(names) == 1:
        return {names[0]: 1.0}
    counts = dict.fromkeys(names, 0)
    cur, best, best_counts = None, -np.inf, None
    for s in range(steps):
        scored = []
        for n in names:
            trial = oof[n] if cur is None else (cur * s + oof[n]) / (s + 1)
            sc = objective(trial, y, evals, keys) - 1e-4 * log_loss(y, normalize(trial))
            scored.append((sc, n, trial))
        sc, n, trial = max(scored, key=lambda t: t[0])
        cur = trial
        counts[n] += 1
        if sc > best + 1e-9:
            best, best_counts = sc, dict(counts)
    total = sum(best_counts.values())
    return {n: c / total for n, c in best_counts.items() if c}


def blend(preds: dict, weights: dict) -> np.ndarray:
    return sum(w * preds[n] for n, w in weights.items())


def prior_shift_check(p_bal, y, target, rng, reps: int = 30):
    """Resample checked OOF rows to a target class mix; compare uniform vs Saerens."""
    c = p_bal.shape[1]
    by_class = [np.flatnonzero(y == k) for k in range(c)]
    present = np.array([len(b) > 0 for b in by_class])
    target = np.where(present, target, 0.0)
    target = target / target.sum()
    uni, sae = [], []
    for _ in range(reps):
        cls = rng.choice(c, size=len(y), p=target)
        idx = np.array([rng.choice(by_class[k]) for k in cls])
        uni.append(map_at_k(y[idx], p_bal[idx]))
        sae.append(map_at_k(y[idx], saerens_em(p_bal[idx], np.full(c, 1.0 / c))[0]))
    return float(np.mean(uni)), float(np.mean(sae))


def write_submission(path, ids, id_col, proba, classes):
    top3 = np.argsort(-proba, 1)[:, :3]
    pd.DataFrame({id_col: ids, "label": [" ".join(classes[r]) for r in top3]}).to_csv(
        path, index=False)


def finalize(oof: dict, tst: dict, yc, classes, evals, keys, variant_priors: dict,
             test_ids, id_col, tag, seed: int = 0, out_dir: str = "submissions") -> dict:
    """Ensemble -> temperature -> test-prior variants (+ Saerens) -> submission files."""
    c = len(classes)
    uniform = np.full(c, 1.0 / c)
    weights = greedy_ensemble(oof, yc, evals, keys)
    ens_oof, ens_tst = blend(oof, weights), blend(tst, weights)
    temp = fit_temperature(ens_oof, yc)
    ens_oof, ens_tst = apply_temperature(ens_oof, temp), apply_temperature(ens_tst, temp)
    sae_tst, pi_test = saerens_em(ens_tst, uniform)
    variants = {name: reweight(ens_tst, uniform, prior) for name, prior in variant_priors.items()}
    variants["saerens"] = sae_tst
    os.makedirs(out_dir, exist_ok=True)
    for name, p in variants.items():
        write_submission(f"{out_dir}/{tag}_{name}.csv", test_ids, id_col, p, classes)
    target = variant_priors.get("trainmix", uniform)
    shift_uni, shift_sae = prior_shift_check(ens_oof, yc, target, np.random.default_rng(seed))
    dist = {name: float(np.abs(pi_test - prior).sum()) for name, prior in variant_priors.items()}
    return dict(weights=weights, temperature=temp, scores=evaluate(ens_oof, yc, evals),
                objective=objective(ens_oof, yc, evals, keys),
                acc=accuracy(yc, ens_oof), logloss=log_loss(yc, ens_oof),
                pi_test=pi_test, pi_test_l1=dist, shift_uniform=shift_uni,
                shift_saerens=shift_sae, variants=variants, ens_oof=ens_oof)
