"""Model wrappers and the random-config tuning loop (to be written)."""

from typing import Any

import numpy as np
import pandas as pd


def sample_configs(space: dict, n: int, seed: int) -> list[dict]:
    """Draw n random configs from a search space in config.yaml."""
    raise NotImplementedError


def make_model(model: dict, params: dict, seed: int) -> Any:
    """Build an unfitted model from its config.yaml entry and chosen params."""
    raise NotImplementedError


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
    raise NotImplementedError


def predict_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Positive-class probabilities from a fitted model."""
    raise NotImplementedError
