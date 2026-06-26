import os
import yaml

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS_DIR = os.path.join(REPO_ROOT, "configs")
BASE_CONFIG_PATH = os.path.join(CONFIGS_DIR, "base.yaml")

REQUIRED_CASES = ["A1", "A2", "B1", "B2", "C1"]

MIN_REQUIRED_FIELDS = [
    "rho",
    "mu",
    "sigma",
    "R0",
    "k",
    "p_atm",
    "c_l",
    "eta_R",
    "epsilon",
    "frequency_ratio",
]


def _load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_base_config():
    return _load_yaml(BASE_CONFIG_PATH)


@pytest.fixture(scope="session")
def base_config():
    return load_base_config()


@pytest.mark.parametrize("case", REQUIRED_CASES)
def test_case_config_exists(case):
    path = os.path.join(CONFIGS_DIR, f"case_{case}.yaml")
    assert os.path.exists(path), f"Missing config file: case_{case}.yaml"


@pytest.mark.parametrize("case", REQUIRED_CASES)
def test_case_config_schema(case, base_config):
    path = os.path.join(CONFIGS_DIR, f"case_{case}.yaml")
    config = _load_yaml(path)
    for field in MIN_REQUIRED_FIELDS:
        assert field in config, f"case_{case}.yaml missing field: {field}"


@pytest.mark.parametrize("case", REQUIRED_CASES)
def test_case_epsilon_present(case):
    path = os.path.join(CONFIGS_DIR, f"case_{case}.yaml")
    config = _load_yaml(path)
    assert "epsilon" in config, f"case_{case}.yaml missing epsilon"
    assert isinstance(config["epsilon"], (int, float)), (
        f"case_{case}.yaml epsilon must be numeric"
    )


@pytest.mark.parametrize("case", REQUIRED_CASES)
def test_case_frequency_ratio(case):
    path = os.path.join(CONFIGS_DIR, f"case_{case}.yaml")
    config = _load_yaml(path)
    assert config.get("frequency_ratio") == 1.0, (
        f"case_{case}.yaml frequency_ratio must be 1.0"
    )


@pytest.mark.parametrize("case", REQUIRED_CASES)
def test_case_physical_params_match_base(case, base_config):
    path = os.path.join(CONFIGS_DIR, f"case_{case}.yaml")
    config = _load_yaml(path)
    physical_fields = ["rho", "mu", "sigma", "R0", "k", "p_atm", "c_l"]
    for field in physical_fields:
        assert field in config, f"case_{case}.yaml missing physical field: {field}"
        expected = base_config.get(field)
        if expected is not None:
            assert config[field] == expected, (
                f"case_{case}.yaml.{field} = {config[field]}, "
                f"expected {expected} from base.yaml"
            )
