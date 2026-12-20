"""Download ACS 1-year PUMS person files and the Census API data dictionary for CA, TX and NY."""

import argparse
import hashlib
import json
import sys
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "manifest.json"
DATA_DICT = ROOT / "data" / "data_dictionary"
CONFIG = ROOT / "experiments" / "config.yaml"
DICT_SUMMARY = ROOT / "experiments" / "data_dictionary_summary.json"

STATES = ["CA", "TX", "NY"]
YEARS = [2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022, 2023, 2024]
VARS = [
    "OCCP", "POBP", "RAC1P", "HISP", "SEX", "RELP", "RELSHIPP",
    "COW", "MAR", "SCHL", "PINCP", "ADJINC", "PWGTP",
]
DIFF_VARS = ["OCCP", "RAC1P", "HISP", "RELP", "RELSHIPP"]
PUMS_URL = "https://www2.census.gov/programs-surveys/acs/data/pums/{year}/1-Year/csv_p{st}.zip"
API_URL = "https://api.census.gov/data/{year}/acs/acs1/pums/variables/{var}.json"
EXPECTED_404 = {("RELP", y) for y in YEARS if y >= 2019}
EXPECTED_404 |= {("RELSHIPP", y) for y in YEARS if y <= 2018}
REASON_2020 = (
    "Census Bureau released only experimental 2020 ACS 1-year data because COVID-19 disrupted "
    "collection; the standard 1-year PUMS file is not published"
)
TRAIN_VAL_PLUS_TEST = 100_000
TEST_PER_YEAR = 50_000


def now_utc() -> str:
    """Current UTC time in ISO format."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    """sha256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, path: Path) -> dict:
    """Stream url to path and return its download record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        expected = r.headers.get("Content-Length")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    size = tmp.stat().st_size
    if expected is not None and size != int(expected):
        raise OSError(f"{url}: got {size} bytes, expected {expected}")
    tmp.rename(path)
    return {
        "url": url,
        "http_status": r.status_code,
        "downloaded_utc": now_utc(),
        "bytes": size,
        "sha256": sha256(path),
    }


def load_tasks() -> dict[str, dict]:
    """Read each dataset from config.yaml, merged with its source defaults."""
    cfg = yaml.safe_load(CONFIG.read_text())
    return {name: {**cfg[d["source"]], **d} for name, d in cfg["datasets"].items()}


def task_columns(cfg: dict) -> set[str]:
    """Every raw column a task needs: features, label, filter, groups and kept columns."""
    exprs = [cfg["label"], *cfg["filter"], *cfg["groups"].values()]
    cols = {c for group in cfg["features"].values() for c in group}
    return cols | {e.split()[0] for e in exprs} | set(cfg["keep_columns"])


def read_pums(path: Path, columns: set[str]) -> tuple[pd.DataFrame, list[str], str]:
    """Read the header and the selected columns of the single CSV inside a PUMS zip."""
    with zipfile.ZipFile(path) as z:
        csvs = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if len(csvs) != 1:
            raise ValueError(f"{path}: expected one CSV, found {csvs}")
        with z.open(csvs[0]) as f:
            header = list(pd.read_csv(f, nrows=0).columns)
        with z.open(csvs[0]) as f:
            df = pd.read_csv(f, usecols=sorted(columns & set(header)), dtype=str)
    return df, header, csvs[0]


def summarize_file(path: Path, tasks: dict[str, dict]) -> dict:
    """Row count, header and aggregate counts for one PUMS file."""
    wanted = {"RAC1P", "HISP", "OCCP", "RELP", "RELSHIPP"}.union(*map(task_columns, tasks.values()))
    df, header, member = read_pums(path, wanted)
    # some years write N/A as a single space instead of an empty field
    spaces = (df == " ").sum()
    df = df.mask(df == " ")
    occp = df["OCCP"].dropna()
    num = df.drop(columns=["OCCP"]).apply(pd.to_numeric)
    task_rows, missing = {}, {}
    for name, cfg in tasks.items():
        missing[name] = sorted(task_columns(cfg) - set(header))
        if missing[name]:
            continue
        mask = pd.Series(True, index=num.index)
        for expr in cfg["filter"]:
            mask &= num.eval(expr)
        task_rows[name] = int(mask.sum())
    return {
        "csv_member": member,
        "rows": len(df),
        "columns": header,
        "space_na": {c: int(n) for c, n in spaces.items() if n},
        "rac1p": Counter({int(k): int(v) for k, v in num["RAC1P"].value_counts().items()}),
        "hisp": Counter({int(k): int(v) for k, v in num["HISP"].value_counts().items()}),
        "hispanic_white": int(((num["RAC1P"] == 1) & (num["HISP"] != 1)).sum()),
        "occp_codes": set(occp),
        "task_rows": task_rows,
        "missing": missing,
    }


def check_2020() -> dict:
    """Record that the standard 2020 1-year files return 404."""
    checks = []
    for state in STATES:
        url = PUMS_URL.format(year=2020, st=state.lower())
        r = requests.head(url, timeout=60, allow_redirects=True)
        if r.status_code != 404:
            raise RuntimeError(f"{url} returned {r.status_code}, expected 404")
        checks.append({"url": url, "http_status": r.status_code, "checked_utc": now_utc()})
    return {"2020": {"reason": REASON_2020, "checks": checks}}


def fetch_data_dictionary() -> list[dict]:
    """Save Census API variable metadata per year, only known RELP/RELSHIPP gaps may 404."""
    records = []
    for year in YEARS:
        for var in VARS:
            url = API_URL.format(year=year, var=var)
            r = requests.get(url, timeout=60)
            expected_missing = (var, year) in EXPECTED_404
            if r.status_code == 404 and expected_missing:
                records.append({"year": year, "var": var, "url": url, "http_status": 404})
                continue
            r.raise_for_status()
            if expected_missing:
                raise RuntimeError(f"{url} exists but was expected to 404")
            json.loads(r.content)
            path = DATA_DICT / str(year) / f"{var}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            records.append({
                "year": year,
                "var": var,
                "url": url,
                "http_status": r.status_code,
                "fetched_utc": now_utc(),
                "bytes": len(r.content),
                "sha256": hashlib.sha256(r.content).hexdigest(),
            })
    (DATA_DICT / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def dictionary_items(year: int, var: str) -> dict[str, str] | None:
    """Code-to-label map of one saved variable, or None if it did not exist that year."""
    path = DATA_DICT / str(year) / f"{var}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["values"].get("item", {})


def dictionary_changes() -> list[dict]:
    """Codes added, removed and relabelled against the previous year a variable existed."""
    rows = []
    for var in DIFF_VARS:
        prev = None
        for year in YEARS:
            items = dictionary_items(year, var)
            if items is None:
                rows.append({"var": var, "year": year, "codes": None})
                continue
            row = {"var": var, "year": year, "codes": len(items)}
            if prev is not None:
                row["added"] = len(items.keys() - prev.keys())
                row["removed"] = len(prev.keys() - items.keys())
                kept = items.keys() & prev.keys()
                row["relabelled"] = sum(items[k] != prev[k] for k in kept)
                row["relabelled_ignoring_case"] = sum(norm(items[k]) != norm(prev[k]) for k in kept)
            rows.append(row)
            prev = items
    return rows


def norm(label: str) -> str:
    """Lower-case a label and drop commas and extra spaces."""
    return " ".join(label.lower().replace(",", " ").split())


def write_dictionary_summary() -> None:
    """Write one compact JSON of checksums and code changes from the local data dictionary."""
    files = {}
    for rec in json.loads((DATA_DICT / "manifest.json").read_text()):
        entry = {"http_status": rec["http_status"]}
        if rec["http_status"] == 200:
            path = DATA_DICT / str(rec["year"]) / f"{rec['var']}.json"
            if sha256(path) != rec["sha256"]:
                raise ValueError(f"{path} does not match its recorded sha256")
            entry["codes"] = len(dictionary_items(rec["year"], rec["var"]))
            entry["sha256"] = rec["sha256"]
        files.setdefault(str(rec["year"]), {})[rec["var"]] = entry
    summary = {"source": API_URL, "files": files, "changes": dictionary_changes()}
    DICT_SUMMARY.write_text(json.dumps(summary, indent=1) + "\n")


def summarize_years(per_file: dict, tasks: dict[str, dict]) -> dict:
    """Aggregate the per-file summaries over states for each year."""
    out = {}
    for year in YEARS:
        infos = {s: per_file[(s, year)] for s in STATES}
        rac1p, hisp = Counter(), Counter()
        for info in infos.values():
            rac1p += info["rac1p"]
            hisp += info["hisp"]
        out[year] = {
            "rows": {s: i["rows"] for s, i in infos.items()},
            "relp_states": [s for s, i in infos.items() if "RELP" in i["columns"]],
            "relshipp_states": [s for s, i in infos.items() if "RELSHIPP" in i["columns"]],
            "rac1p": dict(sorted(rac1p.items())),
            "hisp": dict(sorted(hisp.items())),
            "hispanic_white": sum(i["hispanic_white"] for i in infos.values()),
            "occp_unique": len(set().union(*(i["occp_codes"] for i in infos.values()))),
            "task_rows": {
                t: sum(i["task_rows"].get(t, 0) for i in infos.values()) for t in tasks
            },
            "missing_task_columns": {
                t: sorted(set().union(*(i["missing"][t] for i in infos.values()))) for t in tasks
            },
        }
    return out


def print_report(summary: dict, changes: list[dict]) -> list[str]:
    """Print the summary tables and return a list of problems found."""
    problems = []
    years = pd.DataFrame({
        y: {
            **s["rows"],
            "total": sum(s["rows"].values()),
            "RELP": ",".join(s["relp_states"]) or "-",
            "RELSHIPP": ",".join(s["relshipp_states"]) or "-",
            "OCCP_unique": s["occp_unique"],
        }
        for y, s in summary.items()
    }).T
    print("\nRows per year and state\n", years.to_string(), sep="")

    race = pd.DataFrame({y: s["rac1p"] for y, s in summary.items()}).T.fillna(0).astype(int)
    race.columns = [f"RAC1P={c}" for c in race.columns]
    race["Hispanic"] = [sum(v for k, v in s["hisp"].items() if k != 1) for s in summary.values()]
    race["Hisp_in_RAC1P=1"] = [s["hispanic_white"] for s in summary.values()]
    race["share"] = (race["Hisp_in_RAC1P=1"] / race["RAC1P=1"]).round(3)
    print("\nRAC1P and HISP counts (CA+TX+NY, unweighted)\n", race.to_string(), sep="")

    tasks = pd.DataFrame({y: s["task_rows"] for y, s in summary.items()}).T
    print("\nTask rows after filters (CA+TX+NY)\n", tasks.to_string(), sep="")
    for task, n in summary[2014]["task_rows"].items():
        status = "OK" if n >= TRAIN_VAL_PLUS_TEST else "TOO FEW"
        print(f"2014 {task}: {n:,} rows, need {TRAIN_VAL_PLUS_TEST:,} -> {status}")
        if n < TRAIN_VAL_PLUS_TEST:
            problems.append(f"2014 {task} has {n} rows")
    for year, s in summary.items():
        for task, n in s["task_rows"].items():
            if year != 2014 and n < TEST_PER_YEAR:
                problems.append(f"{year} {task} has {n} rows, below {TEST_PER_YEAR}")
        for task, cols in s["missing_task_columns"].items():
            if cols:
                problems.append(f"{year} {task} missing columns {cols}")

    changes = pd.DataFrame(changes).to_string(index=False)
    print("\nData dictionary changes vs previous available year\n", changes, sep="")
    return problems


def main() -> None:
    """Download, verify and summarize all files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary-only", action="store_true")
    if parser.parse_args().summary_only:
        write_dictionary_summary()
        return

    tasks = load_tasks()
    old = {}
    if MANIFEST.exists():
        old = {(f["state"], f["year"]): f for f in json.loads(MANIFEST.read_text())["files"]}

    files, per_file = [], {}
    for year in YEARS:
        for state in STATES:
            path = RAW / "acs" / str(year) / f"csv_p{state.lower()}.zip"
            rec = old.get((state, year))
            if not (path.exists() and rec and sha256(path) == rec["sha256"]):
                url = PUMS_URL.format(year=year, st=state.lower())
                print(f"downloading {url}", flush=True)
                rec = download(url, path)
            info = summarize_file(path, tasks)
            per_file[(state, year)] = info
            files.append({
                "state": state,
                "year": year,
                "path": str(path.relative_to(ROOT)),
                **{k: rec[k] for k in ("url", "http_status", "downloaded_utc", "bytes", "sha256")},
                "csv_member": info["csv_member"],
                "rows": info["rows"],
                "space_coded_na": info["space_na"],
                "columns": info["columns"],
            })
            print(f"{year} {state}: {info['rows']:,} rows, N/A as space {info['space_na']}")

    manifest = {
        "created_utc": now_utc(),
        "states": STATES,
        "years": YEARS,
        "skipped": check_2020(),
        "files": files,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")

    fetch_data_dictionary()
    write_dictionary_summary()
    summary = summarize_years(per_file, tasks)
    (RAW / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    problems = print_report(summary, dictionary_changes())
    if problems:
        print("\nPROBLEMS:\n" + "\n".join(problems))
        sys.exit(1)


if __name__ == "__main__":
    main()
