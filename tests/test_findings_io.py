"""Tests for findings.py (reports/findings.yaml read/write and merging)."""

from pathlib import Path
import copy
import numpy as np
import pytest
import yaml

from src.pharmacy import load_params
from src.pharmacy.findings import _merge, _plain, update_findings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def temp_findings_params(tmp_path):
    p = copy.deepcopy(load_params())
    out_file = tmp_path / "out" / "findings.yaml"
    p["paths"]["findings"] = str(out_file)
    return p, out_file


def test_first_call_creates_file_from_blank_form(temp_findings_params):
    params, out_path = temp_findings_params
    assert not out_path.exists(), "Target findings file should not exist yet"

    update_findings({"group_id": "G044"}, params=params)
    assert out_path.is_file(), "First call must create the findings file"

    with open(PROJECT_ROOT / "findings.yaml", "r", encoding="utf-8") as f:
        blank = yaml.safe_load(f)

    with open(out_path, "r", encoding="utf-8") as f:
        saved = yaml.safe_load(f)

    # Every key in the blank form should still be in the saved output
    for key in blank:
        assert key in saved, f"Expected key '{key}' from blank form in created file"
    assert saved["group_id"] == "G044"


def test_merge_preserves_sibling_keys(temp_findings_params):
    params, out_path = temp_findings_params
    update_findings({"monitoring": {"decision": "keep"}}, params=params)

    with open(out_path, "r", encoding="utf-8") as f:
        saved = yaml.safe_load(f)

    # Siblings inside monitoring, like 'psi', must not be wiped
    assert saved["monitoring"]["decision"] == "keep"
    assert "psi" in saved["monitoring"], "Sibling key 'psi' must be preserved"
    assert "most_drifted_feature" in saved["monitoring"]


def test_merge_direct_helper():
    target = {"a": {"x": 1, "y": 2}, "b": 3}
    updates = {"a": {"x": 10}, "c": 4}
    _merge(target, updates)
    assert target == {"a": {"x": 10, "y": 2}, "b": 3, "c": 4}


def test_numpy_types_saved_as_plain_numbers(temp_findings_params):
    params, out_path = temp_findings_params
    int_val = np.int64(42)
    float_val = np.float64(3.14159)

    updates = {
        "data_issues": {"duplicate_rows": {"count": int_val}},
        "monitoring": {"mae_v1_on_check": float_val},
    }
    update_findings(updates, params=params)

    with open(out_path, "r", encoding="utf-8") as f:
        saved = yaml.safe_load(f)

    saved_int = saved["data_issues"]["duplicate_rows"]["count"]
    saved_float = saved["monitoring"]["mae_v1_on_check"]

    assert isinstance(saved_int, int) and not isinstance(saved_int, np.generic), (
        f"Expected plain Python int, got {type(saved_int)}"
    )
    assert isinstance(saved_float, float) and not isinstance(saved_float, np.generic), (
        f"Expected plain Python float, got {type(saved_float)}"
    )
    assert saved_int == 42
    assert abs(saved_float - 3.14159) < 1e-5


def test_second_update_does_not_erase_first(temp_findings_params):
    params, out_path = temp_findings_params

    update_findings({"tracking": {"experiment_name": "exp_v1"}}, params=params)
    update_findings({"tracking": {"champion_version": 2}}, params=params)

    with open(out_path, "r", encoding="utf-8") as f:
        saved = yaml.safe_load(f)

    assert saved["tracking"]["experiment_name"] == "exp_v1", (
        "First update value 'experiment_name' was erased"
    )
    assert saved["tracking"]["champion_version"] == 2, (
        "Second update value 'champion_version' is missing"
    )
