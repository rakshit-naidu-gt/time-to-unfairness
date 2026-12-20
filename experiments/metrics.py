"""Group rates and gap metrics (to be written)."""

import numpy as np
import pandas as pd


def positive_rate(pred: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Share of positive predictions, optionally weighted."""
    raise NotImplementedError


def tpr(pred: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float:
    """True positive rate."""
    raise NotImplementedError


def fpr(pred: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float:
    """False positive rate."""
    raise NotImplementedError


def group_rates(
    scores: pd.DataFrame, attr: str, threshold: float, weighted: bool
) -> pd.DataFrame:
    """Positive rate, TPR, FPR, base rate and n for each group of one attribute."""
    raise NotImplementedError


def dp_gap(rates: dict[str, float]) -> float:
    """Largest difference in positive rate between groups."""
    raise NotImplementedError


def impact_ratio(rates: dict[str, float]) -> float:
    """Smallest group positive rate divided by the largest."""
    raise NotImplementedError


def eo_gap(tprs: dict[str, float], fprs: dict[str, float]) -> float:
    """Largest between-group gap in TPR or FPR; raise on empty groups."""
    raise NotImplementedError
