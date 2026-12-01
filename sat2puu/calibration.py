#!/usr/bin/env python3
"""Correction of predicted shares after training, and the metrics it is fitted and reported with.

The network's softmax cannot give a share of exactly zero and is pulled toward the average
composition. The correction subtracts one threshold per species, clips at zero, renormalises,
raises to one power and renormalises again: eight numbers, no stand features. It is fitted on
stands the models were not trained on (the calibration role) for the share error plus a penalty
on false-pure calls. This module reads no files.
"""
from __future__ import annotations

import numpy as np

SPECIES = ("MA", "KS", "KU", "LV", "LM", "HB", "OTHER")


def share_error(shares, y):
    """Half the summed absolute difference per stand, in percentage points."""
    return 50.0 * np.abs(shares - y).sum(axis=1)


def strict_mixed(y):
    """Stands whose largest register share is below 0.6."""
    return y.max(axis=1) < 0.6


def false_pure_rate(shares, y):
    """Percent of strict-mixed stands where one named species is predicted at 0.8 or more."""
    mixed = strict_mixed(y)
    return float(100.0 * (shares[mixed, :6].max(axis=1) >= 0.8).mean()) if mixed.any() else float("nan")


def dominant_accuracy(shares, y):
    """Percent of stands with a unique largest register share whose largest predicted share is the same species."""
    unique = (y == y.max(axis=1, keepdims=True)).sum(axis=1) == 1
    return float(100.0 * (shares[unique].argmax(axis=1) == y[unique].argmax(axis=1)).mean())


def apply_correction(correction, shares):
    """correction: {"thresholds_pp": seven numbers, "power": one number}. Returns corrected shares."""
    thresholds = np.asarray(correction["thresholds_pp"], dtype=np.float64) / 100.0
    kept = np.clip(np.asarray(shares, dtype=np.float64) - thresholds, 1e-6, None)
    kept /= kept.sum(axis=1, keepdims=True)
    kept = kept ** float(correction["power"])
    return kept / kept.sum(axis=1, keepdims=True)


def fit_correction(shares, y, penalty):
    """Thresholds and power that minimise share error + penalty x false-pure calls on these stands.

    The penalty charges `penalty` percentage points of share error for every percent of ALL stands
    that is a false-pure call (the false-pure rate times the share of strict-mixed stands). The
    false-pure indicator is smoothed (logistic, width 0.01 around 0.8) so that the fit can move.
    """
    from scipy.optimize import minimize

    shares, y = np.asarray(shares, dtype=np.float64), np.asarray(y, dtype=np.float64)
    mixed = strict_mixed(y)
    mixed_share = float(mixed.mean())

    def unpack(w):
        return {"thresholds_pp": w[1:8], "power": np.exp(w[0])}

    def loss(w):
        corrected = apply_correction(unpack(w), shares)
        soft = 1.0 / (1.0 + np.exp(-(corrected[mixed, :6].max(axis=1) - 0.8) / 0.01))
        return share_error(corrected, y).mean() + penalty * 100.0 * soft.mean() * mixed_share

    start = np.concatenate([[np.log(1.1)], np.full(7, 1.5)])
    found = minimize(loss, start, method="Powell", options={"maxiter": 40000, "xtol": 1e-3, "ftol": 1e-6})
    correction = {"thresholds_pp": [float(v) for v in found.x[1:8]], "power": float(np.exp(found.x[0]))}
    return {**correction, "penalty": float(penalty), "objective": float(found.fun), "evaluations": int(found.nfev),
            "strict_mixed_share": mixed_share}


def summary(shares, y):
    """The headline numbers of one set of predictions."""
    return {"stands": int(len(y)), "share_error_pp": float(share_error(shares, y).mean()),
            "false_pure_percent": false_pure_rate(shares, y), "dominant_accuracy_percent": dominant_accuracy(shares, y),
            "strict_mixed_stands": int(strict_mixed(y).sum())}


def cross_fitted(shares, y, penalty, folds=5, seed=20261201):
    """Corrected shares where every stand's correction was fitted on the other folds (a check of how much the fit overfits)."""
    fold = np.random.default_rng(seed).integers(0, folds, len(y))
    out = np.zeros_like(np.asarray(shares, dtype=np.float64))
    for k in range(folds):
        out[fold == k] = apply_correction(fit_correction(shares[fold != k], y[fold != k], penalty), shares[fold == k])
    return out


def confidence_features(composition, dominant, purity):
    """Label-free quantities of one prediction that say how wrong it is likely to be."""
    ordered = np.sort(composition, axis=1)[:, ::-1]
    rows = np.arange(len(composition))
    columns = [ordered[:, 0], ordered[:, 1], ordered[:, 0] - ordered[:, 1],
               -(composition * np.log(composition + 1e-9)).sum(axis=1), (composition >= 0.05).sum(axis=1).astype(np.float64),
               purity, dominant.max(axis=1), -(dominant * np.log(dominant + 1e-9)).sum(axis=1),
               (dominant.argmax(axis=1) == composition.argmax(axis=1)).astype(np.float64), dominant[rows, composition.argmax(axis=1)]]
    return np.column_stack(columns + [composition[:, k] for k in range(composition.shape[1])])


CONFIDENCE_FEATURES = ("largest", "second", "margin", "entropy", "species_at_5_percent", "purity", "dominant_max", "dominant_entropy",
                       "heads_agree", "dominant_at_composition_argmax") + tuple(f"share_{s}" for s in SPECIES)
