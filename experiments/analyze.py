"""Turn finished runs into tables of drift, time to unfairness and hazard ratios."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy import stats

from experiments.metrics import drift
from experiments.stats import (
    bh_reject,
    crossing_interval,
    fit_legacy_abs,
    fit_levels,
    forecast_check,
    hazard_ratio,
    hr_ci,
    jump_2021,
    legacy_ttc,
    percentile_ci,
    slope_ci,
    ttc_bootstrap_ci,
    ttc_ci,
    within_year_bootstrap,
)

ROLES = ["protected", "reference"]


def load_runs(run_dirs: list[Path]) -> tuple[dict, pd.DataFrame]:
    """Shared config and yearly rates of COMPLETE runs that used the same settings."""
    shared, tasks, rates = None, {}, []
    for run_dir in run_dirs:
        if (run_dir / "STATUS").read_text().strip() != "COMPLETE":
            raise RuntimeError(f"{run_dir} is not COMPLETE")
        cfg = yaml.safe_load((run_dir / "config.resolved.yaml").read_text())
        same = {"base": cfg["base"], **{k: cfg["experiment"][k] for k in ("windows", "estimators")}}
        shared = shared or same
        if same != shared or any(tasks.get(d, task) != task for d, task in cfg["datasets"].items()):
            raise ValueError(f"{run_dir} used other settings than the runs before it")
        tasks |= cfg["datasets"]
        for d in cfg["datasets"]:
            for m, model in cfg["models"].items():
                for seed in model["seeds"]:
                    table = pd.read_csv(run_dir / "rates" / m / str(seed) / f"{d}.csv")
                    rates.append(table.assign(run_dir=run_dir))
    rates = pd.concat(rates, ignore_index=True)
    if rates.duplicated(["dataset", "model", "seed", "year", "pair", "weighted"]).any():
        raise ValueError("the same dataset, model and seed is in more than one run")
    return {**shared, "datasets": tasks}, rates


def analyze_pair(rates: pd.DataFrame, cfg: dict) -> tuple[list, list, list]:
    """Slope, hazard ratio and forecast rows for one dataset, model, seed, pair and weighting."""
    rates = rates.sort_values("t")
    key = rates.iloc[0][["dataset", "model", "seed", "pair", "weighted"]].to_dict()
    run_dir, base, estimators = rates["run_dir"].iloc[0], cfg["base"], cfg["estimators"]
    tau, unc = base["tau"], base["uncertainty"]
    alpha = unc["alpha"]
    t, years = rates["t"].to_numpy(), rates["year"].to_numpy()
    rho = {role: rates[f"{role}_selection_rate"].to_numpy() for role in ROLES}
    scores = pd.concat([
        pd.read_parquet(run_dir / base["outputs"]["scores_path"].format(**key, year=year))
        for year in years
    ])
    draws = within_year_bootstrap(
        scores, lambda r: r["selection_rate"].unstack("role")[ROLES].to_numpy(),
        unc["n_boot"], unc["seed"], key["pair"], base["threshold"], key["weighted"],
    )

    windows = cfg["datasets"][key["dataset"]]["windows"]
    fits = [(w, *windows[w], None) for w in cfg["windows"] if w != "validate"]
    if "levels_break" in estimators:
        fits.append(("all_with_2021_break", years[0], years[-1], 7))
    slopes, ratios, forecasts = [], [], []
    for window, first, last, break_t in fits:
        m = (years >= first) & (years <= last)
        fit, boot = {}, {}
        for i, role in enumerate(ROLES):
            f = fit[role] = fit_levels(t[m], rho[role][m], break_t)
            boot[role] = np.array([fit_levels(t[m], d[m, i], break_t)["r"] for d in draws])
            lo, hi = slope_ci(f, alpha)
            years_to = ttc_ci(f, tau, alpha)
            boot_lo, boot_hi = ttc_bootstrap_ci(boot[role], tau, alpha)
            flat = years_to["direction"] == "flat"
            row = {
                **key, "role": role, "window": window, "n_years": f["n"], "slope": f["r"],
                "slope_se": f["se_r"], "slope_lo": lo, "slope_hi": hi,
                "p": 1.0 if flat else 2 * stats.t.sf(abs(f["r"]) / f["se_r"], f["df"]),
                "break_2021": f.get("delta", np.nan), "direction": years_to["direction"],
                "ttc": years_to["ttc"], "ttc_lo": years_to["lo"], "ttc_hi": years_to["hi"],
                "ttc_boot_lo": boot_lo, "ttc_boot_hi": boot_hi,
            }
            if "legacy_abs" in estimators:
                legacy = fit_legacy_abs(t[m], rho[role][m])
                row |= {**legacy, "legacy_ttc": legacy_ttc(legacy, tau)}
            if "empirical_crossing" in estimators:
                before, by = crossing_interval(t[m], drift(t[m], rho[role][m]), tau)
                row |= {"last_t_within_tau": before, "first_t_over_tau": by}
            slopes.append(row)

        a, b = fit["protected"], fit["reference"]
        hr = hazard_ratio(a["r"], b["r"])
        row = {**key, "window": window, "hr": hr, "fieller": "undefined", "excludes_1": False,
               "boot_lo": np.nan, "boot_hi": np.nan}
        if np.isfinite(hr):
            sets = hr_ci(t[m], rho["protected"][m], rho["reference"][m], alpha, break_t)
            row["fieller"] = " or ".join(f"[{lo:.6g}, {hi:.6g}]" for lo, hi in sets)
            row["excludes_1"] = not any(lo <= 1 <= hi for lo, hi in sets)
            lo, hi = percentile_ci(boot["reference"], alpha)
            # percentiles of a ratio mean nothing when its denominator can be zero
            row["boot_lo"], row["boot_hi"] = (
                (-np.inf, np.inf) if lo <= 0 <= hi
                else percentile_ci(boot["protected"] / boot["reference"], alpha)
            )
        ratios.append(row)

    for role in ROLES:
        checks = {"jump_2021": jump_2021(t, rho[role], alpha)}
        if "validate" in cfg["windows"]:
            old, new = [(years >= windows[w][0]) & (years <= windows[w][1])
                        for w in ("fit", "validate")]
            checks["validate"] = forecast_check(t[old], rho[role][old], t[new], rho[role][new],
                                                alpha)
        for check, table in checks.items():
            forecasts += [{**key, "role": role, "check": check, **r}
                          for r in table.to_dict("records")]
    return slopes, ratios, forecasts


def analyze(run_dirs: list[Path], out: Path, jobs: int = 1) -> dict[str, pd.DataFrame]:
    """Write gaps, slopes, hazard_ratios and forecasts tables for the given runs."""
    cfg, rates = load_runs(run_dirs)
    groups = rates.groupby(["dataset", "model", "seed", "pair", "weighted"])
    parts = Parallel(n_jobs=jobs)(delayed(analyze_pair)(g, cfg) for _, g in groups)
    slopes, ratios, forecasts = (
        pd.DataFrame([row for part in parts for row in part[i]]) for i in range(3)
    )
    # one family of tests per seed, since seeds repeat the same tests
    slopes["bh_reject"] = slopes.groupby(["window", "weighted", "seed"])["p"].transform(
        lambda p: bh_reject(p, cfg["base"]["uncertainty"]["q"])
    )
    tables = {"gaps": rates.drop(columns="run_dir"), "slopes": slopes,
              "hazard_ratios": ratios, "forecasts": forecasts}
    out.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, na_rep="NaN")
    return tables


def main() -> None:
    """Analyze one or more finished runs from the command line."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="new folder for the tables")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    analyze(args.run_dirs, args.out, args.jobs)


if __name__ == "__main__":
    main()
