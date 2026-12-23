"""Checks for the data, models, metrics, stats, run and analyze files, on made-up data."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from experiments import data, metrics, run, stats
from experiments.analyze import analyze
from experiments.models import (
    fit_classic,
    fit_model,
    make_model,
    predict_proba,
    sample_configs,
    tune,
)
from experiments.run import CONFIG, create_run, finish_run, load_config, resolve

CFG = load_config()
YEARS = CFG["acs"]["years"]
T = np.array(YEARS) - 2014
SMALL = {
    "logreg": {},
    "catboost": {"iterations": 20},
    "lightgbm": {"n_estimators": 20, "verbosity": -1},
    "xgboost": {"n_estimators": 20},
    "ebm": {"max_rounds": 20, "outer_bags": 2, "n_jobs": 1},
    "realmlp": {"n_epochs": 2, "device": "cpu"},
    "tabm": {"n_epochs": 2, "device": "cpu"},
}


def raw_people(n: int, year: int) -> pd.DataFrame:
    """Random person records with the columns that data.load returns."""
    rng = np.random.default_rng(year)
    df = pd.DataFrame({c: rng.integers(1, 3, n) for c in data.COLUMNS[2:]}, dtype=float)
    df["AGEP"], df["PINCP"] = rng.integers(20, 60, n), rng.integers(20000, 90000, n)
    df["POBP"] = rng.integers(1, 6, n) if year == 2014 else rng.integers(1, 9, n)
    df.index = pd.Index([f"{year}_{i}_1" for i in range(n)], name="row_id")
    return df


def task(name: str = "acs_income_compat") -> dict:
    """A small copy of one resolved task."""
    out = deepcopy(CFG["acs"] | CFG["datasets"][name])
    out["sampling"] |= {"train_val_n": 500, "test_n_per_year": 300}
    return out


@pytest.fixture
def splits(monkeypatch: pytest.MonkeyPatch) -> dict:
    """process() run on made-up people."""
    monkeypatch.setattr(data, "load", lambda path, year, states: raw_people(1000, year))
    return data.process(["CA"], YEARS, task(), seed=0, raw_occp=True)


def scores_table(n: int = 200) -> pd.DataFrame:
    """Random scores for every year, for one model."""
    rng = np.random.default_rng(1)
    k = n * len(YEARS)
    return pd.DataFrame({
        "row_id": range(k), "year": np.repeat(YEARS, n), "t": np.repeat(T, n),
        "score": rng.random(k), "y": rng.integers(0, 2, k), "PWGTP": rng.integers(1, 9, k),
        "race": rng.integers(0, 2, k), "nh_white": rng.integers(0, 2, k),
        "SEX": rng.integers(1, 3, k),
    })


def test_config_loads_and_resolves() -> None:
    cfg = load_config()
    for name in cfg["experiments"]:
        assert resolve(name, cfg)["experiment"]["name"] == name


def test_protected_feature_is_rejected(tmp_path: Path) -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["datasets"]["acs_income_compat"]["features"]["categorical"].append("RAC1P")
    bad = tmp_path / "config.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_config(bad)


def test_run_folder_lifecycle(tmp_path: Path) -> None:
    run_dir = create_run("unit", {"a": 1}, root=tmp_path / "runs")
    assert (run_dir / "STATUS").read_text().strip() == "RUNNING"
    assert (run_dir / "config.resolved.yaml").exists()
    finish_run(run_dir)
    assert (run_dir / "STATUS").read_text().strip() == "COMPLETE"


def test_resolve_part_of_an_experiment() -> None:
    config = resolve("acs_main_2day", CFG, ["acs_income_compat"], ["logreg"], [3])
    assert list(config["datasets"]) == ["acs_income_compat"]
    assert config["models"]["logreg"]["seeds"] == [3]
    with pytest.raises(ValueError):
        resolve("acs_main_2day", CFG, models=["lightgbm"])


@pytest.mark.parametrize(("name", "column"), [
    ("acs_income_compat", "PINCP"), ("acs_income_compat", "POVPIP"),
    ("acs_poverty_compat", "PINCP"), ("acs_poverty_compat", "POVPIP"),
    ("acs_employment_compat", "ESR"), ("acs_coverage_compat", "PUBCOV"),
    ("acs_income_compat", "SEX"), ("acs_income_compat", "RAC1P"), ("acs_income_compat", "HISP"),
    ("acs_income_compat", "PWGTP"),
])
def test_leaking_column_is_rejected(name: str, column: str) -> None:
    bad = task(name)
    bad["features"]["numeric"].append(column)
    with pytest.raises(ValueError, match="cannot be in X"):
        data.clean(raw_people(50, 2014), bad, 2014, raw_occp=True)


def test_protected_columns_stay_in_groups(splits: dict) -> None:
    train = splits["train"]
    assert not {"SEX", "RAC1P", "HISP", "race", "nh_white", "PWGTP"} & set(train.X.columns)
    assert {"SEX", "race", "nh_white"} <= set(train.groups.columns)


def test_2021_is_t7_and_2020_is_rejected() -> None:
    parts = data.clean(raw_people(50, 2021), task(), 2021, raw_occp=True)
    assert data.to_bundle(*parts, 2021).t == 7
    with pytest.raises(ValueError, match="2020"):
        data.load(Path("unused"), 2020)
    with pytest.raises(ValueError, match="2020"):
        stats.fit_levels(np.arange(8), np.arange(8) / 100)


def test_splits_share_no_rows(splits: dict) -> None:
    ids = [set(splits[k].X.index) for k in ("train", "val")]
    ids += [set(b.X.index) for b in splits["test"].values()]
    assert [len(i) for i in ids] == [400, 100] + [300] * len(YEARS)
    assert len(set.union(*ids)) == sum(len(i) for i in ids)


@pytest.mark.parametrize("name", SMALL)
def test_model_scores_unseen_categories(name: str, splits: dict) -> None:
    model = CFG["models"][name]
    if model["env"] == "ttu-tabdl":
        pytest.importorskip("pytabkit")
    train, val, test = splits["train"], splits["val"], splits["test"][2024]
    assert set(test.X["POBP"]) - set(train.X["POBP"])
    p = [
        predict_proba(fit_model(model, SMALL[name], 0, train.X, train.y, val.X, val.y), test.X)
        for _ in range(2)
    ]
    assert p[0].shape == (300,) and ((p[0] >= 0) & (p[0] <= 1)).all()
    np.testing.assert_allclose(p[0], p[1], atol=1e-6)


@pytest.mark.parametrize("name", ["classic_lr", "classic_gb", "classic_mlp"])
def test_classic_model_scores_new_codes(name: str, splits: dict) -> None:
    pytest.importorskip("torch")
    train, test = splits["train"], splits["test"][2024]
    p = [predict_proba(fit_classic(CFG["models"][name], 42, train.X, train.y), test.X)
         for _ in range(2)]
    assert p[0].shape == (300,) and ((p[0] >= 0) & (p[0] <= 1)).all()
    np.testing.assert_allclose(p[0], p[1], atol=1e-6)


def test_encoder_only_knows_train_rows(splits: dict) -> None:
    train, val = splits["train"], splits["val"]
    X_val = val.X.assign(POBP="999")
    fitted = fit_model(CFG["models"]["xgboost"], SMALL["xgboost"], 0, train.X, train.y, X_val,
                       val.y)
    codes = fitted.encoder.transform(X_val)["POBP"]
    assert "999" not in codes.cat.categories and (codes == "UNKNOWN").all()


def test_tune_returns_the_lowest_val_loss(splits: dict) -> None:
    train, val = splits["train"], splits["val"]
    args = (CFG["models"]["logreg"], train.X, train.y, val.X, val.y)
    best = tune(*args, n_configs=3, seed=0)
    assert best["val_log_loss"] == min(trial["val_log_loss"] for trial in best["trials"])
    assert best == tune(*args, n_configs=3, seed=0)


def test_search_spaces_are_seeded_and_in_range() -> None:
    for model in CFG["models"].values():
        space = model.get("search_space", {})
        configs = sample_configs(space, 50, seed=0)
        assert configs == sample_configs(space, 50, seed=0)
        for name, s in space.items():
            values = [c[name] for c in configs]
            if s["type"] == "choice":
                assert all(v in s["values"] for v in values)
            else:
                assert s["low"] <= min(values) and max(values) <= s["high"]


def test_bad_models_fail(splits: dict) -> None:
    train = splits["train"]
    logreg = CFG["models"]["logreg"]
    args = ({}, 0, train.X, train.y, train.X, train.y)
    with pytest.raises(ValueError, match="search space type"):
        sample_configs({"a": {"type": "normal"}}, 1, 0)
    with pytest.raises(ValueError, match="preprocess"):
        fit_model({**logreg, "preprocess": "none"}, *args)
    with pytest.raises(AttributeError):
        make_model({**logreg, "impl": "sklearn.linear_model.Nope"}, {}, 0)
    with pytest.raises(ImportError, match="needs the ttu-tabdl env"):
        make_model({**logreg, "impl": "not_installed.Model", "env": "ttu-tabdl"}, {}, 0)
    fitted = fit_model(logreg, *args)
    with pytest.raises(ValueError, match="columns"):
        predict_proba(fitted, train.X.iloc[:, ::-1])
    fitted.estimator.predict_proba = lambda X: np.full((X.shape[0], 2), np.nan)
    with pytest.raises(ValueError, match="finite"):
        predict_proba(fitted, train.X)


def test_empty_groups_give_nan() -> None:
    scores = scores_table().assign(race=0)
    rates = metrics.group_rates(scores, "nonwhite_vs_white", 0.5, weighted=False)
    assert rates.at["protected", "n"] == 0
    assert rates.loc["protected", ["selection_rate", "p", "tpr", "fpr"]].isna().all()
    for gap in (metrics.dp_gap, metrics.impact_ratio, metrics.eo_gap):
        assert np.isnan(gap(rates))
    assert np.isnan(metrics.tpr([1, 0], [0, 0])) and np.isnan(metrics.fpr([1, 0], [1, 1]))
    nobody = metrics.group_rates(scores_table(), "female_vs_male", 1.1, weighted=True)
    assert np.isnan(metrics.impact_ratio(nobody)) and metrics.dp_gap(nobody) == 0


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("pair", metrics.PAIRS)
def test_selection_rate_identity(pair: str, weighted: bool) -> None:
    r = metrics.group_rates(scores_table(), pair, 0.5, weighted)
    np.testing.assert_allclose(r["selection_rate"], r["tpr"] * r["p"] + r["fpr"] * (1 - r["p"]))


def test_gaps_are_protected_minus_reference() -> None:
    # row 0 is a non-white woman, row 1 a white non-Hispanic man, only row 1 is selected
    scores = pd.DataFrame({"score": [0.1, 0.9], "y": [1, 1], "PWGTP": [1, 1], "race": [1, 0],
                           "nh_white": [0, 1], "SEX": [2, 1]})
    for pair in metrics.PAIRS:
        assert metrics.dp_gap(metrics.group_rates(scores, pair, 0.5, weighted=False)) == -1


def test_linear_drift_is_recovered() -> None:
    for r in (0.01, -0.01):
        fit = stats.fit_levels(T, 0.4 + r * T)
        assert fit["r"] == pytest.approx(r) and stats.ttc(fit["r"], 0.05) == pytest.approx(5)
    assert stats.hazard_ratio(0.02, -0.01) == pytest.approx(-2)
    # the legacy fit loses the sign
    assert stats.fit_legacy_abs(T, 0.4 - 0.01 * T)["legacy_slope"] == pytest.approx(0.01)


def test_flat_and_noisy_slopes_have_unbounded_ttc() -> None:
    flat = stats.ttc_ci(stats.fit_levels(T, np.full(len(T), 0.3)), 0.05, 0.05)
    assert flat["direction"] == "flat" and flat["ttc"] == np.inf
    noisy = stats.fit_levels(T, 0.3 + 0.02 * (-1.0) ** np.arange(len(T)))
    ci = stats.ttc_ci(noisy, 0.05, 0.05)
    assert ci["direction"] == "undetermined" and np.isfinite(ci["lo"]) and ci["hi"] == np.inf
    assert stats.fieller_ci(0.1, 1, 0.1, 1, 0, 0.05, 4) == [(-np.inf, np.inf)]
    [left, right] = stats.fieller_ci(1, 0.1, 0.1, 1, 0, 0.05, 4)
    assert left[0] == -np.inf and left[1] < right[0] and right[1] == np.inf


def test_jump_2021_and_break() -> None:
    rho = 0.4 + 0.01 * T + 0.07 * (T >= 7) + 1e-4 * (-1.0) ** np.arange(len(T))
    [jump] = stats.jump_2021(T, rho, 0.05).to_dict("records")
    assert jump["t"] == 7 and jump["outside"] and jump["jump"] == pytest.approx(0.07, abs=1e-3)
    fit = stats.fit_levels(T, rho, break_t=7)
    assert fit["delta"] == pytest.approx(0.07, abs=1e-3)
    assert fit["r"] == pytest.approx(0.01, abs=1e-4)


def test_bootstrap_is_seeded() -> None:
    a, b, c = (
        stats.within_year_bootstrap(
            scores_table(50), lambda r: r["selection_rate"].to_numpy(), 5, seed,
            "nonwhite_vs_white", 0.5, True,
        ) for seed in (0, 0, 1)
    )
    assert (a == b).all() and (a != c).any()


def test_run_then_analyze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, splits: dict
) -> None:
    cfg = deepcopy(CFG)
    cfg["tuning"]["n_configs"], cfg["uncertainty"]["n_boot"] = 2, 5
    config = resolve("acs_main_2day", cfg, ["acs_income_compat"], ["logreg"], [0, 1])
    monkeypatch.setattr(run, "process", lambda *args, **kwargs: splits)
    run_dir = create_run("unit", config, tmp_path / "runs")
    with pytest.raises(RuntimeError, match="not COMPLETE"):
        analyze([run_dir], tmp_path / "tables")
    run.run(config, run_dir)
    finish_run(run_dir)

    saved = pd.read_parquet(run_dir / "scores/logreg/1/acs_income_compat_2021.parquet")
    assert saved.columns.tolist() == cfg["outputs"]["score_columns"]
    assert saved["row_id"].tolist() == splits["test"][2021].X.index.tolist()
    assert (saved["t"] == 7).all()

    tables = analyze([run_dir], tmp_path / "tables")
    n = 2 * len(metrics.PAIRS) * 2  # seeds, pairs, weightings
    assert len(tables["gaps"]) == n * len(YEARS)
    assert len(tables["slopes"]) == n * 2 * 2 and len(tables["hazard_ratios"]) == n * 2
    assert len(tables["forecasts"]) == n * 2 * 5
    slopes = pd.read_csv(tmp_path / "tables" / "slopes.csv")
    undetermined = slopes["direction"] == "undetermined"
    assert undetermined.any() and np.isinf(slopes.loc[undetermined, "ttc_hi"]).all()
    with pytest.raises(ValueError, match="more than one run"):
        analyze([run_dir, run_dir], tmp_path / "again")
