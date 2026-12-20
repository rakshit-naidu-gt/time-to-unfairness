"""Dataset bundle plus the load, split and harmonize steps (to be written)."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetBundle:
    """One year of rows, X.index holds stable row ids."""

    X: pd.DataFrame
    y: np.ndarray
    groups: pd.DataFrame
    weights: np.ndarray | None
    year: int


def load_year(dataset: dict, year: int) -> DatasetBundle:
    """Load one year of a dataset from data/raw, raise if anything is missing."""
    raise NotImplementedError


def elapsed_t(years: np.ndarray, origin_year: int) -> np.ndarray:
    """Convert calendar years to elapsed years since origin_year."""
    raise NotImplementedError


def split_t0(
    row_ids: pd.Index, n_train_val: int, n_test: int, val_frac: float, seed: int
) -> dict[str, pd.Index]:
    """Split t=0 rows into disjoint train, val and test row ids."""
    raise NotImplementedError


def sample_year(row_ids: pd.Index, n: int, seed: int) -> pd.Index:
    """Draw the evaluation sample of row ids for one later year."""
    raise NotImplementedError


def occp_major(occp: pd.Series, data_dictionary: dict) -> pd.Series:
    """Map detailed OCCP codes to their label-prefix group (MGR, BUS, ...)."""
    raise NotImplementedError


def pobp_region(pobp: pd.Series) -> pd.Series:
    """Map POBP place-of-birth codes to broad regions."""
    raise NotImplementedError


def fit_vocab(train: pd.Series, min_count: int) -> list[str]:
    """Categories seen at least min_count times in the t=0 training rows."""
    raise NotImplementedError


def apply_vocab(values: pd.Series, vocab: list[str]) -> pd.Series:
    """Replace categories outside vocab with UNK."""
    raise NotImplementedError
