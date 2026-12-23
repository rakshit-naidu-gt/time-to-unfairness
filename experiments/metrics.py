"""Group rates, gap metrics and drift from 2014."""

import numpy as np
import pandas as pd

WEIGHT = "PWGTP"
# name: (groups column, protected value, reference value), gaps are protected minus reference
PAIRS = {
    "nonwhite_vs_white": ("race", 1, 0),
    "not_nhwhite_vs_nhwhite": ("nh_white", 0, 1),
    "female_vs_male": ("SEX", 2, 1),
}


def predict(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Turn scores into 0/1 predictions, positive when score >= threshold."""
    scores = np.asarray(scores, dtype=float)
    if np.isnan(scores).any():
        raise ValueError("scores contain NaN")
    return (scores >= threshold).astype(int)


def _weighted_frac_of_ones(
    binary_list: np.ndarray,
    weights: np.ndarray | None,
    y: np.ndarray | None = None,
    keep_label: int = 1,
) -> float:
    """Weighted share of ones, among rows with y == keep_label if y is given; NaN if none."""
    binary_list = np.asarray(binary_list, dtype=float)
    keep = np.ones(len(binary_list), dtype=bool) if y is None else np.asarray(y) == keep_label
    w = np.ones(len(binary_list)) if weights is None else np.asarray(weights, dtype=float)
    if not binary_list.shape == keep.shape == w.shape:
        raise ValueError(f"shapes do not match: {binary_list.shape}, {keep.shape}, {w.shape}")
    if ((binary_list != 0) & (binary_list != 1)).any() or (
        y is not None and ((y != 0) & (y != 1)).any()
    ):
        raise ValueError("predictions and labels must be 0 or 1")
    if not (w >= 0).all():
        raise ValueError("weights must be non-negative numbers")
    w = w * keep
    total = w.sum()
    return float(w @ binary_list / total) if total > 0 else np.nan


def positive_rate(pred: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Share of positive predictions, optionally weighted."""
    return _weighted_frac_of_ones(pred, weights)


def base_rate(y: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Share of true positives p, optionally weighted."""
    return _weighted_frac_of_ones(y, weights)


def tpr(pred: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float:
    """True positive rate."""
    return _weighted_frac_of_ones(pred, weights, np.asarray(y), 1)


def fpr(pred: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float:
    """False positive rate."""
    return _weighted_frac_of_ones(pred, weights, np.asarray(y), 0)


def group_rates(scores: pd.DataFrame, pair: str, threshold: float, weighted: bool) -> pd.DataFrame:
    """Selection rate, TPR, FPR, base rate p and n for the protected and reference rows."""
    column, protected, reference = PAIRS[pair]
    pred = predict(scores["score"], threshold)
    y = scores["y"].to_numpy()
    w = scores[WEIGHT].to_numpy() if weighted else None
    g = scores[column].to_numpy()
    rows = {}
    for role, code in (("protected", protected), ("reference", reference)):
        m = g == code
        pm, ym, wm = pred[m], y[m], None if w is None else w[m]
        rows[role] = {
            "code": code,
            "n": len(pm),
            "selection_rate": positive_rate(pm, wm),
            "p": base_rate(ym, wm),
            "tpr": tpr(pm, ym, wm),
            "fpr": fpr(pm, ym, wm),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def dp_gap(rates: pd.DataFrame) -> float:
    """Protected minus reference selection rate."""
    return rates.at["protected", "selection_rate"] - rates.at["reference", "selection_rate"]


def impact_ratio(rates: pd.DataFrame) -> float:
    """Protected selection rate divided by the reference one."""
    a, b = rates.at["protected", "selection_rate"], rates.at["reference", "selection_rate"]
    return a / b if b > 0 else np.nan


def impact_ratio_minmax(rates: pd.DataFrame) -> float:
    """Smaller group selection rate divided by the larger one."""
    a, b = rates["selection_rate"]
    return np.minimum(a, b) / np.maximum(a, b) if np.maximum(a, b) > 0 else np.nan


def eo_gap(rates: pd.DataFrame) -> float:
    """Larger of the absolute between-group gaps in TPR and FPR."""
    d = rates.loc["protected", ["tpr", "fpr"]] - rates.loc["reference", ["tpr", "fpr"]]
    return float(np.maximum(abs(d["tpr"]), abs(d["fpr"])))


def drift(t: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """Signed change rho(t) - rho(0) for each year, where t=0 is 2014."""
    t, rho = np.asarray(t), np.asarray(rho, dtype=float)
    if t.shape != rho.shape:
        raise ValueError(f"shapes do not match: {t.shape}, {rho.shape}")
    base = rho[t == 0]
    if len(base) != 1:
        raise ValueError(f"need exactly one t=0 value, got {len(base)}")
    return rho - base[0]
