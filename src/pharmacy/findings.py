"""Write computed values into reports/findings.yaml.

reports/findings.yaml starts as a copy of the original form (findings.yaml in
the project root). update_findings() changes only the keys we pass in; every
other key stays. (yaml.safe_dump drops the comments; the values are what the
marking tool reads.)
"""

import shutil

import numpy as np
import yaml

from pharmacy import load_params, project_path


def _plain(value):
    """Turn numpy numbers into plain Python numbers so YAML can save them."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    return value


def _merge(target, updates):
    """Copy `updates` into `target`, going into nested dicts instead of replacing them."""
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge(target[key], value)
        else:
            target[key] = value


def update_findings(updates, params=None):
    """Merge `updates` (a nested dict) into reports/findings.yaml and save it."""
    p = params or load_params()
    path = project_path(p["paths"]["findings"])
    if not path.exists():                                  # first time: copy the blank form
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(project_path("findings.yaml"), path)
    with open(path, "r", encoding="utf-8") as f:
        findings = yaml.safe_load(f)
    _merge(findings, _plain(updates))
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False, allow_unicode=True)
    return findings
