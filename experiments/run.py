"""Load config.yaml and manage run folders."""

import hashlib
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments" / "config.yaml"
BASE_KEYS = ["time", "tau", "epsilon", "W", "threshold", "tuning", "outputs", "uncertainty"]
PROTECTED = {"SEX", "RAC1P", "HISP"}
PACKAGES = [
    "numpy", "pandas", "scikit-learn", "catboost", "lightgbm", "xgboost", "interpret",
    "torch", "pytabkit", "tabicl", "folktables",
]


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


def resolve(experiment: str, cfg: dict) -> dict:
    """One experiment with only its own datasets and models, ready to hash and save."""
    exp = cfg["experiments"][experiment]
    datasets = {}
    for d in exp["datasets"]:
        datasets[d] = {**cfg[cfg["datasets"][d]["source"]], **cfg["datasets"][d]}
    return {
        "experiment": {"name": experiment, **exp},
        "base": {k: cfg[k] for k in BASE_KEYS},
        "datasets": datasets,
        "models": {m: cfg["models"][m] for m in exp["models"]},
    }


def now_utc() -> str:
    """Current UTC time in ISO format."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def config_hash(config: dict) -> str:
    """First 8 hex digits of the sha256 of a config in canonical JSON."""
    blob = json.dumps(config, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:8]


def git_state() -> tuple[str, bool]:
    """Current commit and whether the tree has uncommitted or untracked files."""
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()

    return git("rev-parse", "HEAD"), git("status", "--porcelain") != ""


def package_versions() -> dict[str, str | None]:
    """Versions of the main packages, None for ones not installed in this env."""
    out = {}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def create_run(
    exp: str,
    config: dict,
    root: Path = ROOT / "runs",
    data_manifest: Path = ROOT / "data" / "raw" / "manifest.json",
    allow_dirty: bool = False,
) -> Path:
    """Make runs/<id>/ with manifest.json, config.resolved.yaml and STATUS=RUNNING."""
    sha, dirty = git_state()
    if dirty and not allow_dirty:
        raise RuntimeError("git tree is dirty; commit before a real run")
    h = config_hash(config)
    run_dir = root / f"{datetime.now(UTC):%Y%m%d_%H%M}_{exp}_{h}"
    run_dir.mkdir(parents=True)
    manifest = {
        "run_id": run_dir.name,
        "experiment": exp,
        "config_hash": h,
        "git_sha": sha,
        "git_dirty": dirty,
        "data_manifest_sha256": hashlib.sha256(data_manifest.read_bytes()).hexdigest(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "start_utc": now_utc(),
        "end_utc": None,
    }
    (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (run_dir / "STATUS").write_text("RUNNING\n")
    return run_dir


def check_writable(run_dir: Path) -> None:
    """Raise if the run is already COMPLETE."""
    if (run_dir / "STATUS").read_text().strip() == "COMPLETE":
        raise RuntimeError(f"{run_dir.name} is COMPLETE and read-only")


def finish_run(run_dir: Path, status: str = "COMPLETE") -> None:
    """Record the end time, then write STATUS last."""
    check_writable(run_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["end_utc"] = now_utc()
    manifest_path.write_text(json.dumps(manifest, indent=2))
    (run_dir / "STATUS").write_text(f"{status}\n")
