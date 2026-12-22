"""Drift slopes, time to unfairness, forecast checks and uncertainty."""

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy import stats

from experiments.data import ORIGIN_YEAR
from experiments.metrics import PAIRS, WEIGHT, drift, group_rates

TINY = 1e-12


def _series(t: np.ndarray, rho: np.ndarray, origin: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Check a yearly series, drop its NaN years and return it sorted by t."""
    t, rho = np.asarray(t, dtype=float), np.asarray(rho, dtype=float)
    if t.ndim != 1 or t.shape != rho.shape:
        raise ValueError(f"t and rho need the same 1-d shape: {t.shape}, {rho.shape}")
    if not np.isfinite(t).all() or (t < 0).any() or (t % 1 != 0).any():
        raise ValueError(f"t must be whole years since {ORIGIN_YEAR}, got {t}")
    if len(np.unique(t)) != len(t):
        raise ValueError(f"duplicate t values in {t}")
    if np.isinf(rho).any():
        raise ValueError("rho contains inf")
    order = np.argsort(t)
    t, rho = t[order], rho[order]
    t, rho = t[~np.isnan(rho)], rho[~np.isnan(rho)]
    if 6 in t:
        raise ValueError("t=6 is 2020, which has no data, 2021 must be t=7")
    if origin and 0 not in t:
        raise ValueError("the series needs a non-missing t=0 (2014) value")
    return t, rho


def _check_range(name: str, value: float) -> None:
    """Raise when value is not strictly between 0 and 1."""
    if not 0 < value < 1:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")


def _design(t: np.ndarray, break_t: float | None) -> np.ndarray:
    """Columns 1, t and, if a break is given, t >= break_t."""
    cols = [np.ones(len(t)), t]
    if break_t is not None:
        cols.append((t >= break_t).astype(float))
    return np.column_stack(cols)


def fit_levels(t: np.ndarray, rho: np.ndarray, break_t: float | None = None) -> dict:
    """OLS fit of signed rho(t) = a + r*t, plus delta from break_t on if given."""
    t, rho = _series(t, rho)
    D = _design(t, break_t)
    df = len(t) - D.shape[1]
    if df < 1 or np.linalg.matrix_rank(D) < D.shape[1]:
        raise ValueError(f"cannot fit {D.shape[1]} coefficients with break_t={break_t} on t={t}")
    inv = np.linalg.inv(D.T @ D)
    coef = np.linalg.lstsq(D, rho)[0]
    resid = rho - D @ coef
    s2 = resid @ resid / df
    out = {"a": coef[0], "r": coef[1], "se_r": np.sqrt(s2 * inv[1, 1]), "df": df, "n": len(t)}
    if break_t is not None:
        out["delta"] = coef[2]
    return out | {"coef": coef, "s2": s2, "inv": inv, "resid": resid}


def slope_ci(fit: dict, alpha: float) -> tuple[float, float]:
    """Student t interval for the signed slope r."""
    _check_range("alpha", alpha)
    half = stats.t.ppf(1 - alpha / 2, fit["df"]) * fit["se_r"]
    return float(fit["r"] - half), float(fit["r"] + half)


def fit_legacy_abs(t: np.ndarray, rho: np.ndarray) -> dict[str, float]:
    """Legacy fit of |rho(t) - rho(0)| on t with a free intercept."""
    t, rho = _series(t, rho)
    if len(t) < 3:
        raise ValueError(f"need at least 3 years, got {len(t)}")
    fit = stats.linregress(t, np.abs(drift(t, rho)))
    return {
        "legacy_slope": float(fit.slope),
        "legacy_intercept": float(fit.intercept),
        "legacy_se": float(fit.stderr),
        "legacy_n": len(t),
    }


def legacy_ttc(fit: dict[str, float], tau: float) -> float:
    """Legacy tau / slope, inf below its 1e-4 floor; huge but finite for negative slopes."""
    _check_range("tau", tau)
    slope = fit["legacy_slope"]
    return tau / max(slope, 1e-8) if abs(slope) >= 1e-4 else np.inf


def ttc(r: float, tau: float) -> float:
    """Years for a linear drift of rate r to move rho by tau, in either direction."""
    _check_range("tau", tau)
    if not np.isfinite(r):
        raise ValueError(f"slope must be finite, got {r}")
    return float(tau / abs(r)) if abs(r) > TINY else np.inf


def fieller_ci(
    r_a: float, se_a: float, r_b: float, se_b: float, cov_ab: float, alpha: float, df: float
) -> list[tuple[float, float]]:
    """Fieller set for r_a / r_b: one interval, two outer rays, or the whole line."""
    _check_range("alpha", alpha)
    if not np.isfinite([r_a, se_a, r_b, se_b, cov_ab]).all() or se_a < 0 or se_b < 0 or not df > 0:
        raise ValueError("estimates must be finite, standard errors >= 0 and df > 0")
    if abs(cov_ab) > se_a * se_b * (1 + 1e-9):
        raise ValueError("covariance is larger than the standard errors allow")
    q2 = stats.t.ppf(1 - alpha / 2, df) ** 2
    A = r_b**2 - q2 * se_b**2
    B = r_a * r_b - q2 * cov_ab
    C = r_a**2 - q2 * se_a**2
    if A == 0:
        raise ValueError("the ratio is undefined: r_b is exactly zero or on the CI boundary")
    disc = B**2 - A * C
    if A < 0 and disc <= 0:
        return [(-np.inf, np.inf)]
    root = np.sqrt(max(disc, 0.0))  # disc >= 0 when A > 0, apart from roundoff
    lo, hi = sorted([float((B - root) / A), float((B + root) / A)])
    return [(lo, hi)] if A > 0 else [(-np.inf, lo), (hi, np.inf)]


def ttc_ci(fit: dict, tau: float, alpha: float) -> dict:
    """TTC with its Fieller interval; hi is inf unless the slope CI excludes zero."""
    r, se = fit["r"], fit["se_r"]
    years = ttc(r, tau)
    if abs(r) <= TINY and se <= TINY:
        return {"ttc": np.inf, "lo": np.inf, "hi": np.inf, "direction": "flat"}
    ends = np.abs(fieller_ci(tau, 0.0, r, se, 0.0, alpha, fit["df"]))
    lo, hi = float(ends.min()), float(ends.max())
    direction = "undetermined" if np.isinf(hi) else "up" if r > 0 else "down"
    return {"ttc": years, "lo": lo, "hi": hi, "direction": direction}


def crossing_interval(t: np.ndarray, delta: np.ndarray, tau: float) -> tuple[float, float]:
    """Observed years (last before, first after) |delta| first exceeds tau, inf if it never does."""
    _check_range("tau", tau)
    t, delta = _series(t, delta)
    if delta[0] != 0:
        raise ValueError("delta must be the drift from t=0, so delta(0) must be 0")
    over = np.flatnonzero(np.abs(delta) > tau)
    if len(over) == 0:
        return float(t[-1]), np.inf
    return float(t[over[0] - 1]), float(t[over[0]])


def forecast_check(
    t_fit: np.ndarray, rho_fit: np.ndarray, t_new: np.ndarray, rho_new: np.ndarray, alpha: float
) -> pd.DataFrame:
    """Compare later years with the prediction intervals of a line fitted on earlier ones."""
    _check_range("alpha", alpha)
    fit = fit_levels(t_fit, rho_fit)
    t_new, rho_new = _series(t_new, rho_new, origin=False)
    if len(t_new) == 0 or t_new[0] <= np.max(t_fit):
        raise ValueError("need at least one non-missing new year, all after the fit window")
    D = _design(t_new, None)
    forecast = D @ fit["coef"]
    se = np.sqrt(fit["s2"] * (1 + np.sum(D @ fit["inv"] * D, axis=1)))
    half = stats.t.ppf(1 - alpha / 2, fit["df"]) * se
    jump = rho_new - forecast
    return pd.DataFrame({
        "t": t_new.astype(int), "actual": rho_new, "forecast": forecast, "lo": forecast - half,
        "hi": forecast + half, "jump": jump, "outside": np.abs(jump) > half + TINY,
    })


def jump_2021(t: np.ndarray, rho: np.ndarray, alpha: float) -> pd.DataFrame:
    """Fit on 2014-2019 (t=0..5) and check 2021 (t=7) against the forecast."""
    t, rho = _series(t, rho)
    return forecast_check(t[t <= 5], rho[t <= 5], t[t == 7], rho[t == 7], alpha)


def hazard_ratio(r_minority: float, r_majority: float) -> float:
    """Signed ratio of drift rates, NaN if the majority does not drift."""
    if not np.isfinite([r_minority, r_majority]).all():
        raise ValueError("slopes must be finite")
    return float(r_minority / r_majority) if abs(r_majority) > TINY else np.nan


def hr_ci(
    t: np.ndarray,
    rho_minority: np.ndarray,
    rho_majority: np.ndarray,
    alpha: float,
    break_t: float | None = None,
) -> list[tuple[float, float]]:
    """Fieller set for the hazard ratio, using the years where both groups have a rate."""
    x, y = np.asarray(rho_minority, dtype=float), np.asarray(rho_majority, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"shapes do not match: {x.shape}, {y.shape}")
    gone = np.isnan(x) | np.isnan(y)
    a = fit_levels(t, np.where(gone, np.nan, x), break_t)
    b = fit_levels(t, np.where(gone, np.nan, y), break_t)
    cov = a["resid"] @ b["resid"] / a["df"] * a["inv"][1, 1]
    return fieller_ci(a["r"], a["se_r"], b["r"], b["se_r"], cov, alpha, a["df"])


def _split_years(scores: pd.DataFrame, pair: str) -> dict[int, pd.DataFrame]:
    """Check one model's scores table and split it by t."""
    missing = {"row_id", "year", "t", "score", "y", WEIGHT, PAIRS[pair][0]} - set(scores.columns)
    if missing:
        raise ValueError(f"join these columns to the scores first: {sorted(missing)}")
    if (scores["t"] != scores["year"] - ORIGIN_YEAR).any():
        raise ValueError(f"t must equal year - {ORIGIN_YEAR}")
    if scores["row_id"].duplicated().any():
        raise ValueError("duplicate row_id: pass one model, seed and dataset at a time")
    return dict(list(scores.groupby("t")))


def yearly_rates(scores: pd.DataFrame, pair: str, threshold: float, weighted: bool) -> pd.DataFrame:
    """Group rates of every year, indexed by (t, role)."""
    years = _split_years(scores, pair)
    rates = {t: group_rates(d, pair, threshold, weighted) for t, d in years.items()}
    return pd.concat(rates, names=["t", "role"])


def within_year_bootstrap(
    scores: pd.DataFrame,
    stat: Callable[[pd.DataFrame], float | np.ndarray],
    n_boot: int,
    seed: int,
    pair: str,
    threshold: float,
    weighted: bool,
) -> np.ndarray:
    """Resample people within each year and apply stat to each draw's yearly_rates table."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")
    rng = np.random.default_rng(seed)
    years = _split_years(scores, pair)
    base = {t: d[WEIGHT].to_numpy() if weighted else np.ones(len(d)) for t, d in years.items()}
    draws = []
    for _ in range(n_boot):
        rates = {}
        for t, d in years.items():
            counts = np.bincount(rng.integers(len(d), size=len(d)), minlength=len(d))
            # counts enter as weights, so weighted=True holds for unweighted runs too
            resampled = d.assign(**{WEIGHT: base[t] * counts})
            rates[t] = group_rates(resampled, pair, threshold, weighted=True)
        draws.append(stat(pd.concat(rates, names=["t", "role"])))
    return np.array(draws)


def percentile_ci(draws: np.ndarray, alpha: float) -> tuple[float, float]:
    """Percentile bootstrap interval, raises if any draw is not finite."""
    _check_range("alpha", alpha)
    draws = np.asarray(draws, dtype=float)
    if draws.ndim != 1 or len(draws) == 0:
        raise ValueError(f"need a non-empty 1-d array of draws, got shape {draws.shape}")
    bad = int((~np.isfinite(draws)).sum())
    if bad:
        raise ValueError(f"{bad} of {len(draws)} bootstrap draws are not finite")
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def ttc_bootstrap_ci(r_draws: np.ndarray, tau: float, alpha: float) -> tuple[float, float]:
    """TTC interval from bootstrap slopes, with hi = inf when their interval includes zero."""
    lo, hi = percentile_ci(r_draws, alpha)
    ends = sorted([ttc(lo, tau), ttc(hi, tau)])
    return (ends[0], np.inf) if lo <= 0 <= hi else (ends[0], ends[1])


def bh_reject(pvals: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg rejections at level q."""
    _check_range("q", q)
    p = np.asarray(pvals, dtype=float)
    if p.ndim != 1 or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("p-values must be a 1-d array of numbers between 0 and 1")
    ranked = np.sort(p)
    ok = ranked <= q * np.arange(1, len(p) + 1) / len(p)
    return p <= ranked[ok].max() if ok.any() else np.zeros(len(p), dtype=bool)
