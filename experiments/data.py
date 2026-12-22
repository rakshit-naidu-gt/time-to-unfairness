"""Load ACS person files, apply the task rules and split them into yearly bundles."""

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "acs"
DICTIONARY = ROOT / "data" / "data_dictionary"
STATES = ["CA", "TX", "NY"]
ORIGIN_YEAR = 2014
COLUMNS = [
    "SERIALNO", "SPORDER", "ST", "PWGTP", "SEX", "RAC1P", "HISP", "AGEP", "SCHL", "MAR",
    "COW", "OCCP", "POBP", "WKHP", "DIS", "ESP", "CIT", "MIG", "MIL", "ANC", "NATIVITY",
    "DEAR", "DEYE", "DREM", "GCL", "ESR", "FER", "PINCP", "POVPIP", "PUBCOV",
]
# blank WKHP means no work in the past year, blank SCHL means under 3 years old
NOT_APPLICABLE = {"WKHP": 0, "SCHL": 0}
NEVER_IN_X = {"SEX", "RAC1P", "HISP", "PWGTP", "RELP", "RELSHIPP"}
INCOME = {"PINCP", "POVPIP", "WAGP", "PERNP", "SEMP", "INTP", "RETP", "SSP", "SSIP", "PAP", "OIP"}
LEAKS = {
    "PINCP": INCOME,
    "POVPIP": INCOME,
    "ESR": {"WKL", "NWAB", "NWAV", "NWLA", "NWLK", "NWRE"},
    "PUBCOV": {"HICOV", "PRIVCOV", "HINS3", "HINS4", "HINS5"},
}


@dataclass(frozen=True)
class DatasetBundle:
    """One year of rows, X.index holds stable row ids."""

    X: pd.DataFrame
    y: np.ndarray
    groups: pd.DataFrame
    weights: np.ndarray | None
    year: int

    @property
    def t(self) -> int:
        """Years since 2014."""
        # 2020 has no data but still counts, so 2021 is t=7
        return self.year - ORIGIN_YEAR


def load(path: Path, year: int, states: list[str] = STATES) -> pd.DataFrame:
    """Read one year of person records for the given states, indexed by row id."""
    if year == 2020:
        raise ValueError("2020 has no standard 1-year ACS person files")
    parts = []
    for st in states:
        with zipfile.ZipFile(Path(path) / str(year) / f"csv_p{st.lower()}.zip") as z:
            [csv] = [n for n in z.namelist() if n.endswith(".csv")]
            with z.open(csv) as f:
                df = pd.read_csv(
                    f,
                    usecols=lambda c: c in COLUMNS or c == "STATE",
                    dtype=str,
                    keep_default_na=False,
                    na_values=["", " "],
                )
        df = df.rename(columns={"STATE": "ST"})  # ST is called STATE from 2023 on
        missing = set(COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"{year} {st}: missing columns {sorted(missing)}")
        parts.append(df)
    data = pd.concat(parts)
    data.index = str(year) + "_" + data.pop("SERIALNO") + "_" + data.pop("SPORDER")
    data.index.name = "row_id"
    if not data.index.is_unique:
        raise ValueError(f"{year}: duplicate row ids")
    return data.apply(pd.to_numeric)


def occp_major(occp: pd.Series, year: int) -> pd.Series:
    """Map OCCP codes to the three-letter prefix of their Census label, like MGR or BUS."""
    items = json.loads((DICTIONARY / str(year) / "OCCP.json").read_text())["values"]["item"]
    major = {str(int(k)): v[:3] if v[3] == "-" else k for k, v in items.items() if k.isdigit()}
    major["NA"] = "NA"
    unknown = set(occp) - set(major)
    if unknown:
        raise ValueError(f"{year}: OCCP codes not in the data dictionary {sorted(unknown)}")
    return occp.map(major)


def clean(
    data: pd.DataFrame, task: dict, year: int, raw_occp: bool = False
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Apply the task filter and label, then split the rows into X, y, groups and weights."""
    if task["harmonize"] not in ({}, {"OCCP": "occp_major"}):
        raise ValueError(f"only OCCP: occp_major is supported, got {task['harmonize']}")
    for rule in task["filter"]:
        data = data[data.eval(rule)]
    target = task["label"].split()[0]
    y = data.eval(task["label"]).astype(int)

    f = task["features"]
    numeric = f["numeric"] + f["ordinal"]
    X = data[numeric + f["categorical"]].copy()
    leaks = (NEVER_IN_X | {target} | LEAKS[target]) & set(X.columns)
    if leaks:
        raise ValueError(f"{sorted(leaks)} cannot be in X when the target is {target}")

    X[numeric] = X[numeric].fillna(NOT_APPLICABLE).astype(float)
    blank = X[numeric].columns[X[numeric].isna().any()].tolist()
    if blank:
        raise ValueError(f"{year}: unexpected blanks in {blank}")
    for c in f["categorical"]:
        X[c] = X[c].astype("Int64").astype(str).fillna("NA")
    if "OCCP" in task["harmonize"] and not raw_occp:
        X["OCCP"] = occp_major(X["OCCP"], year)

    groups = data[["SEX", "RAC1P", "HISP"]].astype(int)
    groups["race"] = (groups["RAC1P"] != 1).astype(int)
    groups["nh_white"] = ((groups["RAC1P"] == 1) & (groups["HISP"] == 1)).astype(int)
    return X, y, groups, data["PWGTP"]


def to_bundle(
    X: pd.DataFrame, y: pd.Series, groups: pd.DataFrame, weights: pd.Series, year: int
) -> DatasetBundle:
    """Check that the four parts share one row index and pack them into a bundle."""
    if not all(X.index.equals(p.index) for p in (y, groups, weights)):
        raise ValueError(f"{year}: X, y, groups and weights are not aligned")
    return DatasetBundle(X, y.to_numpy(), groups, weights.to_numpy(), year)


def process(
    states: list[str],
    years: list[int],
    task: dict,
    seed: int,
    path: Path = RAW,
    raw_occp: bool = False,
) -> dict:
    """Split 2014 into train, val and test, and draw a test sample from every later year."""
    if years[0] != ORIGIN_YEAR:
        raise ValueError(f"years must start at {ORIGIN_YEAR}, got {years}")
    n_train_val = task["sampling"]["train_val_n"]
    n_val = round(n_train_val * task["sampling"]["val_frac"])
    n_test = task["sampling"]["test_n_per_year"]
    out = {"test": {}}
    for year in years:
        parts = clean(load(path, year, states), task, year, raw_occp)
        y = parts[1]
        rows = y.index.to_numpy()
        if year == ORIGIN_YEAR:
            train_val, test = train_test_split(
                rows, train_size=n_train_val, test_size=n_test, random_state=seed, stratify=y
            )
            train, val = train_test_split(
                train_val, test_size=n_val, random_state=seed, stratify=y.loc[train_val]
            )
            out["train"] = to_bundle(*[p.loc[train] for p in parts], year)
            out["val"] = to_bundle(*[p.loc[val] for p in parts], year)
        else:
            if len(rows) < n_test:
                raise ValueError(f"{year}: only {len(rows)} rows, need {n_test}")
            test = np.random.default_rng([seed, year]).choice(rows, n_test, replace=False)
        out["test"][year] = to_bundle(*[p.loc[test] for p in parts], year)
    return out
