"""MP170 pharmacy daily sales package: data cleaning and model training."""

from pathlib import Path

import yaml

# The project root is two folders above this file: src/pharmacy/__init__.py -> project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_params(path=None):
    """Read params.yaml (with yaml.safe_load) and return it as a dict."""
    path = Path(path) if path else PROJECT_ROOT / "params.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(relative):
    """Turn a path from params.yaml (relative to the project root) into an absolute Path."""
    return PROJECT_ROOT / relative
