"""Findings contract tests: verify reports/findings.yaml against specifications and blank form."""

from pathlib import Path
import re
import pandas as pd
import pytest
import yaml

from pharmacy import load_params

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _assert_keys_exist_recursively(blank, report, current_path=""):
    """Assert every key of the blank form exists in the report (recursively)."""
    for key, value in blank.items():
        path = f"{current_path}.{key}" if current_path else key
        assert key in report, f"Missing key '{path}' in reports/findings.yaml"
        if isinstance(value, dict):
            assert isinstance(report[key], dict), (
                f"Expected dict at '{path}', got {type(report[key]).__name__}"
            )
            _assert_keys_exist_recursively(value, report[key], path)


def test_findings_keys_match_blank_form():
    blank_path = PROJECT_ROOT / "findings.yaml"
    report_path = PROJECT_ROOT / "reports" / "findings.yaml"
    assert blank_path.is_file(), f"{blank_path} not found"
    assert report_path.is_file(), f"{report_path} not found"

    with open(blank_path, "r", encoding="utf-8") as f:
        blank = yaml.safe_load(f)
    with open(report_path, "r", encoding="utf-8") as f:
        report = yaml.safe_load(f)

    _assert_keys_exist_recursively(blank, report)


def test_group_and_problem_id():
    report_path = PROJECT_ROOT / "reports" / "findings.yaml"
    with open(report_path, "r", encoding="utf-8") as f:
        report = yaml.safe_load(f)

    assert report.get("group_id") == "G044", "reports/findings.yaml group_id must be 'G044'"
    assert report.get("problem_id") == "MP170", "reports/findings.yaml problem_id must be 'MP170'"


def test_data_issues_contract():
    report_path = PROJECT_ROOT / "reports" / "findings.yaml"
    with open(report_path, "r", encoding="utf-8") as f:
        report = yaml.safe_load(f)

    data_issues = report.get("data_issues", {})
    expected_issues = [
        "leaking_column",
        "unit_mixup",
        "sentinel_value",
        "duplicate_rows",
        "stuck_sensor",
        "target_typos",
        "spelling_variants",
    ]

    for name in expected_issues:
        assert name in data_issues, f"Missing data issue '{name}' in reports/findings.yaml"
        issue = data_issues[name]
        assert isinstance(issue, dict), f"Issue '{name}' must be a dict"
        present = issue.get("present")
        assert isinstance(present, bool), f"Issue '{name}' field 'present' must be a bool"

        if not present:
            for field, val in issue.items():
                if field != "present":
                    assert val is None, (
                        f"Issue '{name}' field '{field}' must be None when present is False"
                    )
        else:
            for field, val in issue.items():
                assert val is not None, (
                    f"Issue '{name}' field '{field}' must not be None when present is True"
                )


def test_monitoring_psi():
    params = load_params()
    report_path = PROJECT_ROOT / "reports" / "findings.yaml"
    with open(report_path, "r", encoding="utf-8") as f:
        report = yaml.safe_load(f)

    monitoring = report.get("monitoring", {})
    psi = monitoring.get("psi", {})

    expected_numeric = params["numeric_features"]
    assert set(psi.keys()) == set(expected_numeric), (
        f"monitoring.psi must have exactly numeric features: {expected_numeric}"
    )

    for feat in expected_numeric:
        assert isinstance(psi[feat], (float, int)), (
            f"monitoring.psi['{feat}'] must be a float, got {type(psi[feat]).__name__}"
        )

    most_drifted = monitoring.get("most_drifted_feature")
    expected_most_drifted = max(psi, key=psi.get)
    assert most_drifted == expected_most_drifted, (
        f"most_drifted_feature '{most_drifted}' does not match argmax of psi '{expected_most_drifted}'"
    )


def test_mae_by_group():
    params = load_params()
    report_path = PROJECT_ROOT / "reports" / "findings.yaml"
    with open(report_path, "r", encoding="utf-8") as f:
        report = yaml.safe_load(f)

    monitoring = report.get("monitoring", {})
    mae_by_group = monitoring.get("mae_by_group", {})

    expected_localities = params["category_levels"]["locality"]
    assert set(mae_by_group.keys()) == set(expected_localities), (
        f"mae_by_group must have exactly localities: {expected_localities}"
    )

    worst_group = monitoring.get("worst_served_group")
    expected_worst = max(mae_by_group, key=mae_by_group.get)
    assert worst_group == expected_worst, (
        f"worst_served_group '{worst_group}' does not match argmax of mae_by_group '{expected_worst}'"
    )


def test_promotion_decision():
    params = load_params()
    report_path = PROJECT_ROOT / "reports" / "findings.yaml"
    with open(report_path, "r", encoding="utf-8") as f:
        report = yaml.safe_load(f)

    monitoring = report.get("monitoring", {})
    decision = monitoring.get("decision")
    assert decision in ("promote", "keep"), "decision must be 'promote' or 'keep'"

    mae_v1 = monitoring.get("mae_v1_on_check")
    mae_v2 = monitoring.get("mae_v2_on_check")
    assert isinstance(mae_v1, (float, int)), "mae_v1_on_check must be a number"
    assert isinstance(mae_v2, (float, int)), "mae_v2_on_check must be a number"

    min_improvement = params["monitoring"]["promote_min_improvement"]
    expected_decision = "promote" if mae_v2 <= (1 - min_improvement) * mae_v1 else "keep"
    assert decision == expected_decision, (
        f"decision '{decision}' is not consistent with promotion rule (expected '{expected_decision}')"
    )


def test_champion_version():
    report_path = PROJECT_ROOT / "reports" / "findings.yaml"
    with open(report_path, "r", encoding="utf-8") as f:
        report = yaml.safe_load(f)

    decision = report.get("monitoring", {}).get("decision")
    champion_version = report.get("tracking", {}).get("champion_version")

    assert isinstance(champion_version, int) and champion_version >= 1, (
        f"champion_version must be an int >= 1, got {champion_version}"
    )
    if decision == "promote":
        assert champion_version >= 2, (
            f"champion_version must be >= 2 when decision is 'promote', got {champion_version}"
        )


def test_holdout_predictions():
    holdout_path = PROJECT_ROOT / "data" / "raw" / "holdout_features.csv"
    preds_path = PROJECT_ROOT / "predictions" / "holdout_predictions.csv"

    if not holdout_path.is_file() or not preds_path.is_file():
        pytest.skip("holdout_features.csv or holdout_predictions.csv is missing")

    preds_df = pd.read_csv(preds_path)
    assert list(preds_df.columns) == ["record_id", "prediction"], (
        "holdout_predictions.csv columns must be exactly ['record_id', 'prediction']"
    )
    assert not preds_df.isna().any().any(), "holdout_predictions.csv contains NaN values"
    assert (preds_df["prediction"] >= 0).all(), "All predictions must be >= 0"

    holdout_df = pd.read_csv(holdout_path)
    assert len(preds_df) == len(holdout_df), (
        f"Prediction row count ({len(preds_df)}) must equal holdout row count ({len(holdout_df)})"
    )
    assert set(preds_df["record_id"]) == set(holdout_df["record_id"]), (
        "record_id sets in holdout_predictions.csv and holdout_features.csv must be identical"
    )


def test_readme_contains_required_identifiers():
    readme_path = PROJECT_ROOT / "README.md"
    group_path = PROJECT_ROOT / "GROUP.md"
    assert readme_path.is_file(), "README.md not found"
    assert group_path.is_file(), "GROUP.md not found"

    readme_text = readme_path.read_text(encoding="utf-8")
    group_text = group_path.read_text(encoding="utf-8")

    assert "G044" in readme_text, "README.md must contain 'G044'"
    assert "MP170" in readme_text, "README.md must contain 'MP170'"

    enrolment_numbers = re.findall(r"\bS\d{2}[A-Z]{4}\d{4}\b", group_text)
    assert len(enrolment_numbers) == 4, (
        f"Expected 4 enrolment numbers in GROUP.md, found {len(enrolment_numbers)}: {enrolment_numbers}"
    )

    for enrol in enrolment_numbers:
        assert enrol in readme_text, f"README.md missing enrolment number '{enrol}' from GROUP.md"
