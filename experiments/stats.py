"""Trend, TTC, hazard ratio and uncertainty estimators (to be written)."""

from collections.abc import Callable

import numpy as np
import pandas as pd


def fit_levels(t: np.ndarray, rho: np.ndarray, break_t: float | None = None) -> dict[str, float]:
    """Fit rho(t) = a + r*t, plus a level shift after break_t if given."""
    raise NotImplementedError


def fit_legacy_abs(t: np.ndarray, rho: np.ndarray) -> dict[str, float]:
    """Legacy fit of |rho(t) - rho(0)| on t with a free intercept."""
    raise NotImplementedError


def ttc(r: float, tau: float) -> float:
    """Years for a linear drift of rate r to move rho by tau."""
    raise NotImplementedError


def crossing_interval(t: np.ndarray, delta: np.ndarray, tau: float) -> tuple[float, float]:
    """Interval-censored time at which |delta| first exceeds tau."""
    raise NotImplementedError


def forecast_check(
    t_fit: np.ndarray, rho_fit: np.ndarray, t_new: np.ndarray, rho_new: np.ndarray, alpha: float
) -> pd.DataFrame:
    """Check whether later points fall inside the forecast intervals of the fit window."""
    raise NotImplementedError


def hazard_ratio(r_minority: float, r_majority: float) -> float:
    """Ratio of the two groups' drift rates."""
    raise NotImplementedError


def fieller_ci(
    r_a: float, se_a: float, r_b: float, se_b: float, cov_ab: float, alpha: float
) -> tuple[float, float, bool]:
    """Fieller interval for r_a / r_b and whether it is bounded."""
    raise NotImplementedError


def within_year_bootstrap(
    scores: pd.DataFrame, stat: Callable[[pd.DataFrame], float], n_boot: int, seed: int
) -> np.ndarray:
    """Resample individuals within each year and return n_boot statistics; never drop a draw."""
    raise NotImplementedError


def bh_reject(pvals: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg rejections at level q."""
    raise NotImplementedError
