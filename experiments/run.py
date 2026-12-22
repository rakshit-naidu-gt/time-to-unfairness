"""Fit the models of one experiment on 2014 and score every year into a run folder."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd
import yaml

from experiments.data import process
from experiments.metrics import (
    PAIRS,
    WEIGHT,
    dp_gap,
    eo_gap,
    group_rates,
    impact_ratio,
    impact_ratio_minmax,
)
from experiments.models import (
    ClassicModel,
    fit_classic,
    fit_model,
    make_model,
    predict_proba,
    tune,
)

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "config.yaml"
BASE_KEYS = ["tau", "threshold", "tuning", "outputs", "uncertainty"]
PROTECTED = {"SEX", "RAC1P", "HISP"}


def load_config(path: Path = CONFIG) -> dict:
    """Read config.yaml and check features, search spaces and experiment names."""
    cfg = yaml.safe_load(path.read_text())
    for name, d in cfg["datasets"].items():
        feats = [c for group in d["features"].values() for c in group]
        if len(feats) != len(set(feats)) or PROTECTED & set(feats):
            raise ValueError(f"{name}: duplicate or protected feature")
    for name, m in cfg["models"].items():
        n_spaces = ("search_space" in m) + ("search_space_ref" in m)
        if n_spaces != int(m["tuned"]):
            raise ValueError(f"{name}: tuned models need one search space, untuned ones none")
    for name, e in cfg["experiments"].items():
        unknown = set(e["datasets"]) - set(cfg["datasets"])
        unknown |= set(e["models"]) - set(cfg["models"])
        if unknown:
            raise ValueError(f"{name}: unknown datasets or models {sorted(unknown)}")
    return cfg


def resolve(
    experiment: str,
    cfg: dict,
    datasets: list[str] | None = None,
    models: list[str] | None = None,
    seeds: list[int] | None = None,
) -> dict:
    """One experiment, or the given part of it, with explicit seeds for every model."""
    exp = dict(cfg["experiments"][experiment])
    for key, chosen in (("datasets", datasets), ("models", models)):
        unknown = set(chosen or []) - set(exp[key])
        if unknown:
            raise ValueError(f"{experiment} has no {key} {sorted(unknown)}, only {exp[key]}")
        exp[key] = chosen or exp[key]
    tasks = {}
    for d in exp["datasets"]:
        tasks[d] = {**cfg[cfg["datasets"][d]["source"]], **cfg["datasets"][d]}
    entries = {}
    for m in exp["models"]:
        entry = cfg["models"][m]
        entries[m] = {**entry, "seeds": seeds or entry.get("seeds", cfg["tuning"]["seeds"])}
    return {
        "experiment": {"name": experiment, **exp},
        "base": {k: cfg[k] for k in BASE_KEYS},
        "datasets": tasks,
        "models": entries,
    }


def create_run(exp: str, config: dict, root: Path = ROOT / "runs") -> Path:
    """Make runs/<id>/ with manifest.json, config.resolved.yaml and STATUS=RUNNING."""
    run_dir = root / f"{datetime.now(UTC):%Y%m%d_%H%M%S}_{exp}"
    run_dir.mkdir(parents=True)
    manifest = {
        "run_id": run_dir.name,
        "experiment": exp,
        "start_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "end_utc": None,
    }
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (run_dir / "STATUS").write_text("RUNNING\n")
    return run_dir


def finish_run(run_dir: Path, status: str = "COMPLETE") -> None:
    """Record the end time, then write STATUS last."""
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["end_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    manifest_path.write_text(json.dumps(manifest, indent=2))
    (run_dir / "STATUS").write_text(f"{status}\n")


def run(config: dict, run_dir: Path) -> None:
    """Tune, fit and score every dataset, model and seed of a resolved config."""
    base = config["base"]
    raw_occp = {m["role"] == "classic" for m in config["models"].values()}
    if len(raw_occp) != 1:
        raise ValueError("classic models need raw OCCP codes, run them apart from the others")
    for dataset, task in config["datasets"].items():
        split_seed = task["sampling"]["seed"]
        data = process(task["states"], task["years"], task, split_seed, raw_occp=True in raw_occp)
        train, val = data["train"], data["val"]
        for name, model in config["models"].items():
            params = {}
            if model["tuned"]:
                n_configs, seed = base["tuning"]["n_configs"], base["tuning"]["seed"]
                best = tune(model, train.X, train.y, val.X, val.y, n_configs, seed)
                params = best["params"]
                path = run_dir / "tuning" / name / f"{dataset}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(best, indent=2))
            for seed in model["seeds"]:
                print(
                    datetime.now(UTC).isoformat(timespec="seconds"), dataset, name, "seed", seed,
                    flush=True,
                )
                if model["role"] == "classic":
                    fitted = fit_classic(model, seed, train.X, train.y)
                else:
                    fitted = fit_model(model, params, seed, train.X, train.y, val.X, val.y)
                if base["outputs"]["save_checkpoints"]:
                    path = run_dir / "checkpoints" / name / str(seed) / f"{dataset}.joblib"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    joblib.dump(fitted, path)
                key = {"dataset": dataset, "model": name, "seed": seed}
                rows = []
                for year, test in data["test"].items():
                    scores = pd.DataFrame({
                        "row_id": test.X.index, **key, "year": year, "t": test.t,
                        "score": predict_proba(fitted, test.X),
                        "y": test.y, WEIGHT: test.weights,
                        **{c: test.groups[c].to_numpy() for c in ("race", "nh_white", "SEX")},
                    })
                    path = run_dir / base["outputs"]["scores_path"].format(**key, year=year)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    scores[base["outputs"]["score_columns"]].to_parquet(path, index=False)
                    for pair in PAIRS:
                        for weighted in (False, True):
                            rates = group_rates(scores, pair, base["threshold"], weighted)
                            rows.append({
                                **key, "year": year, "t": test.t, "pair": pair,
                                "weighted": weighted, "dp_gap": dp_gap(rates),
                                "impact_ratio": impact_ratio(rates),
                                "impact_ratio_minmax": impact_ratio_minmax(rates),
                                "eo_gap": eo_gap(rates),
                                **{f"{role}_{c}": rates.at[role, c]
                                   for role in rates.index for c in rates.columns},
                            })
                path = run_dir / "rates" / name / str(seed) / f"{dataset}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(path, index=False, na_rep="NaN")


def main() -> None:
    """Run one experiment, or a small part of it, from the command line."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--n-configs", type=int, help="replaces tuning.n_configs")
    parser.add_argument("--train-val-n", type=int, help="replaces acs.sampling.train_val_n")
    parser.add_argument("--test-n", type=int, help="replaces acs.sampling.test_n_per_year")
    parser.add_argument("--n-boot", type=int, help="replaces uncertainty.n_boot in analyze.py")
    args = parser.parse_args()
    cfg = load_config()
    for section, key, value in (
        (cfg["tuning"], "n_configs", args.n_configs),
        (cfg["acs"]["sampling"], "train_val_n", args.train_val_n),
        (cfg["acs"]["sampling"], "test_n_per_year", args.test_n),
        (cfg["uncertainty"], "n_boot", args.n_boot),
    ):
        if value is not None:
            section[key] = value
    config = resolve(args.experiment, cfg, args.datasets, args.models, args.seeds)
    for model in config["models"].values():
        ClassicModel(model, 0) if model["role"] == "classic" else make_model(model, {}, 0)
    run_dir = create_run(args.experiment, config)
    print(run_dir)
    try:
        run(config, run_dir)
    except BaseException:
        finish_run(run_dir, "FAILED")
        raise
    finish_run(run_dir)


if __name__ == "__main__":
    main()
