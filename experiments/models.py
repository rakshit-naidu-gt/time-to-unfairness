"""Build, tune and fit the models in config.yaml, using 2014 rows only."""

import inspect
import sys
import warnings
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import log_loss
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


@dataclass(frozen=True)
class FittedModel:
    """A fitted estimator with the encoder and columns of its 2014 train rows."""

    encoder: Any
    estimator: Any
    columns: list[str]


class ClassicModel:
    """Prior models imported from core/ and idea_t1_gate/ as they are."""

    def __init__(self, model: dict, seed: int) -> None:
        module, name = model["impl"].rsplit(".", 1)
        gate = module == "idea_t1_gate.extended_gate"
        stubs = []
        if gate and "matplotlib" not in sys.modules and find_spec("matplotlib") is None:
            warnings.warn("no matplotlib, so extended_gate.py loads without plots", stacklevel=2)
            stubs = ["matplotlib", "matplotlib.pyplot", "matplotlib.gridspec"]
            sys.modules.update({m: MagicMock() for m in stubs})
        try:
            self.impl = getattr(import_module(module), name)
        except ModuleNotFoundError as e:
            raise ImportError(f"{model['impl']} needs the {model['env']} env: {e}") from e
        finally:
            # other libraries, such as pytabkit, must not find the stand-in later
            for m in stubs:
                del sys.modules[m]
        self.params, self.seed = model["params"], seed

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ClassicModel":
        """Train with the original code, seeded with self.seed."""
        if inspect.isclass(self.impl):
            seeded = "random_state" in inspect.signature(self.impl).parameters
            kwargs = {**self.params, "random_state": self.seed} if seeded else self.params
            self.model = self.impl(**kwargs).fit(X, y)
            return self
        gate = import_module(self.impl.__module__)
        fixed = {"lr": gate.LR, "epochs": gate.EPOCHS, "batch_size": gate.BATCH_SIZE}
        if fixed != self.params:
            raise ValueError(f"{gate.__name__} trains with {fixed}, config.yaml says {self.params}")
        import torch

        torch.manual_seed(self.seed)
        self.model = self.impl(X.astype(np.float32), y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilities of class 0 and class 1."""
        if inspect.isclass(self.impl):
            p = self.model.predict_proba(X)
        else:
            p = import_module(self.impl.__module__).predict_proba(*self.model, X.astype(np.float32))
        return np.column_stack([1 - p, p])


def _raw_codes(X: pd.DataFrame) -> np.ndarray:
    """Integer codes as plain numbers with blanks as 0, as in the original scripts."""
    return X.replace("NA", "0").astype(float).to_numpy()


def fit_classic(model: dict, seed: int, X: pd.DataFrame, y: np.ndarray) -> FittedModel:
    """Fit a classic model on raw codes, it scales them itself."""
    encoder = FunctionTransformer(_raw_codes)
    return FittedModel(encoder, ClassicModel(model, seed).fit(encoder.transform(X), y),
                       X.columns.tolist())


def sample_configs(space: dict, n: int, seed: int) -> list[dict]:
    """Draw n random configs from a search space in config.yaml."""
    rng = np.random.default_rng(seed)
    configs = []
    for _ in range(n):
        config = {}
        for name, s in space.items():
            if s["type"] == "choice":
                value = s["values"][rng.choice(len(s["values"]), p=s.get("p"))]
            elif s["type"] == "uniform":
                value = float(rng.uniform(s["low"], s["high"]))
            elif s["type"] == "int":
                value = int(rng.integers(s["low"], s["high"], endpoint=True))
            elif s["type"] in ("loguniform", "logint"):
                value = float(np.exp(rng.uniform(np.log(s["low"]), np.log(s["high"]))))
                value = int(value) if s["type"] == "logint" else value
            else:
                raise ValueError(f"{name}: unknown search space type {s['type']!r}")
            config[name] = value
        configs.append(config)
    return configs


def make_model(model: dict, params: dict, seed: int) -> Any:
    """Build an unfitted model from its config.yaml entry and chosen params."""
    module, name = model["impl"].rsplit(".", 1)
    try:
        return getattr(import_module(module), name)(
            **{**model["params"], **params}, random_state=seed
        )
    except ModuleNotFoundError as e:
        raise ImportError(f"{model['impl']} needs the {model['env']} env: {e}") from e


def _mark_unknown(X: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Categorical columns with the 2014 train categories, any other code becomes UNKNOWN."""
    return X.assign(**{
        c: pd.Categorical(X[c].where(X[c].isin(cats), "UNKNOWN"), categories=[*cats, "UNKNOWN"])
        for c, cats in categories.items()
    })


def fit_model(
    model: dict,
    params: dict,
    seed: int,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
) -> FittedModel:
    """Fit the encoder and the model on train, with val used only for early stopping."""
    cats = X_train.select_dtypes(exclude="number").columns.tolist()
    if model["preprocess"] == "one_hot_scaled":
        encoder = ColumnTransformer([
            ("numeric", StandardScaler(), X_train.columns.drop(cats).tolist()),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), cats),
        ])
    elif model["preprocess"] == "native_categorical":
        categories = {c: sorted(X_train[c].unique()) for c in cats}
        encoder = FunctionTransformer(_mark_unknown, kw_args={"categories": categories})
    else:
        raise ValueError(f"unknown preprocess {model['preprocess']!r}")
    X_transformed = encoder.fit_transform(X_train)
    X_val_transformed = encoder.transform(X_val)

    estimator = make_model(model, params, seed)
    package = model["impl"].split(".")[0]
    if package == "catboost":
        eval_set = (X_val_transformed, y_val)
        estimator.fit(X_transformed, y_train, cat_features=cats, eval_set=eval_set, verbose=False)
    elif package == "lightgbm":
        estimator.fit(X_transformed, y_train, eval_X=X_val_transformed, eval_y=y_val)
    elif package == "xgboost":
        estimator.fit(X_transformed, y_train, eval_set=[(X_val_transformed, y_val)], verbose=False)
    elif package == "pytabkit":
        estimator.fit(
            X_transformed, y_train, X_val=X_val_transformed, y_val=y_val, cat_col_names=cats
        )
    elif package in ("sklearn", "interpret", "tabicl"):
        estimator.fit(X_transformed, y_train)
    else:
        raise ValueError(f"unknown model package {package!r}")
    return FittedModel(encoder, estimator, X_train.columns.tolist())


def tune(
    model: dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_configs: int,
    seed: int,
) -> dict:
    """Try n_configs random configs on the t=0 holdout and return the best by log-loss."""
    if "search_space" in model:
        configs = sample_configs(model["search_space"], n_configs, seed)
    elif "RandomParamsTabMAlgInterface" in model["search_space_ref"]:
        tabm = import_module("pytabkit.models.alg_interfaces.tabm_interface")
        sampler = tabm.RandomParamsTabMAlgInterface(model_idx=0)
        seeds = np.random.SeedSequence(seed).generate_state(n_configs)
        configs = [sampler._sample_params(True, int(s), len(X_train)) for s in seeds]
        configs = [
            {k: v.item() if isinstance(v, np.generic) else v for k, v in c.items()} for c in configs
        ]
    else:
        raise ValueError(f"unknown search_space_ref {model['search_space_ref']!r}")
    trials = []
    for params in configs:
        fitted = fit_model(model, params, seed, X_train, y_train, X_val, y_val)
        loss = log_loss(y_val, predict_proba(fitted, X_val), labels=[0, 1])
        trials.append({"params": params, "val_log_loss": float(loss)})
    best = min(trials, key=lambda trial: trial["val_log_loss"])
    return {**best, "trials": trials}


def predict_proba(model: FittedModel, X: pd.DataFrame) -> np.ndarray:
    """Positive-class probabilities from a fitted model, in the row order of X."""
    if X.columns.tolist() != model.columns:
        raise ValueError(f"columns do not match the train rows: {X.columns.tolist()}")
    p = np.asarray(model.estimator.predict_proba(model.encoder.transform(X)), dtype=float)
    if p.shape != (len(X), 2):
        raise ValueError(f"expected probabilities of shape {(len(X), 2)}, got {p.shape}")
    if not (np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()):
        raise ValueError("probabilities must be finite and between 0 and 1")
    return p[:, 1]
