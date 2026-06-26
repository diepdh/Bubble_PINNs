"""Tests for the runner scaffold — validates CLI parsing and case mapping."""

from __future__ import annotations

import os
import tempfile

import pytest
import yaml

from src.numerical.run_cases import load_case_config, main

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS_DIR = os.path.join(REPO_ROOT, "configs")


@pytest.mark.parametrize("case", ["A1", "A2", "B1", "B2", "C1"])
def test_load_case_config_exists(case):
    config = load_case_config(case)
    assert isinstance(config, dict)
    assert "epsilon" in config
    assert config["frequency_ratio"] == 1.0


def test_load_case_config_missing():
    with pytest.raises(FileNotFoundError):
        load_case_config("NONEXISTENT")


def test_cli_parse_default_cases():
    ret = main(["--cases", "A1", "B2"])
    assert ret == 0


def test_cli_parse_all_cases():
    ret = main(["--cases", "A1", "A2", "B1", "B2", "C1"])
    assert ret == 0


def test_cli_parse_method_radau():
    ret = main(["--cases", "A1", "--method", "Radau"])
    assert ret == 0


def test_cli_parse_default_args():
    ret = main([])
    assert ret == 0


def test_case_yaml_has_required_physical_params():
    physical_fields = {"rho", "mu", "sigma", "R0", "k", "p_atm", "c_l", "eta_R"}
    for case in ["A1", "A2", "B1", "B2", "C1"]:
        config = load_case_config(case)
        missing = physical_fields - set(config.keys())
        assert not missing, f"case_{case}.yaml missing: {missing}"
