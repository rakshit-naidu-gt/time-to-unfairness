"""Core checks; more to be written."""

from pathlib import Path

import pytest
import yaml

from experiments.run import CONFIG, check_writable, create_run, finish_run, load_config, resolve


def test_config_loads_and_resolves() -> None:
    cfg = load_config()
    for name in cfg["experiments"]:
        assert resolve(name, cfg)["base"]["time"]["origin_year"] == 2014


def test_protected_feature_is_rejected(tmp_path: Path) -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["datasets"]["acs_income_compat"]["features"]["categorical"].append("RAC1P")
    bad = tmp_path / "config.yaml"
    bad.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_config(bad)


def test_run_folder_lifecycle(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    run_dir = create_run(
        "unit", {"a": 1}, root=tmp_path / "runs", data_manifest=manifest, allow_dirty=True
    )
    assert (run_dir / "STATUS").read_text().strip() == "RUNNING"
    assert (run_dir / "config.resolved.yaml").exists()
    finish_run(run_dir)
    assert (run_dir / "STATUS").read_text().strip() == "COMPLETE"
    with pytest.raises(RuntimeError):
        check_writable(run_dir)


def test_missing_data_manifest_fails(tmp_path: Path) -> None:
    missing = tmp_path / "nope.json"
    with pytest.raises(FileNotFoundError):
        create_run("unit", {}, root=tmp_path, data_manifest=missing, allow_dirty=True)
