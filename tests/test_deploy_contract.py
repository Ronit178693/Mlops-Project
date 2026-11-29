"""Deployment contract tests: verify k8s, Docker, CI, requirements, and params configuration."""

from pathlib import Path
import re
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_k8s_deployment():
    path = PROJECT_ROOT / "k8s" / "deployment.yaml"
    assert path.is_file(), f"{path} does not exist"
    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)

    assert doc.get("kind") == "Deployment", "k8s/deployment.yaml kind must be Deployment"
    metadata = doc.get("metadata", {})
    assert metadata.get("name") == "mp170-api", "Deployment metadata.name must be 'mp170-api'"

    spec = doc.get("spec", {})
    assert spec.get("replicas") == 2, "Deployment spec.replicas must be 2"

    template = spec.get("template", {})
    template_spec = template.get("spec", {})
    containers = template_spec.get("containers", [])
    assert containers, "Deployment must define at least one container"
    assert containers[0].get("image") == "mp170-api:1.0", (
        "First container image must be 'mp170-api:1.0'"
    )

    ports = containers[0].get("ports", [])
    container_ports = [p.get("containerPort") for p in ports]
    assert 8000 in container_ports, "First container must expose containerPort 8000"

    match_labels = spec.get("selector", {}).get("matchLabels", {})
    pod_labels = template.get("metadata", {}).get("labels", {})
    assert match_labels.items() <= pod_labels.items(), (
        "spec.selector.matchLabels must be a subset of spec.template.metadata.labels"
    )

    readiness = containers[0].get("readinessProbe", {})
    liveness = containers[0].get("livenessProbe", {})

    assert readiness.get("httpGet", {}).get("path") == "/health", (
        "readinessProbe httpGet path must be '/health'"
    )
    assert readiness.get("httpGet", {}).get("port") == 8000, (
        "readinessProbe httpGet port must be 8000"
    )

    assert liveness.get("httpGet", {}).get("path") == "/health", (
        "livenessProbe httpGet path must be '/health'"
    )
    assert liveness.get("httpGet", {}).get("port") == 8000, (
        "livenessProbe httpGet port must be 8000"
    )

    readiness_delay = readiness.get("initialDelaySeconds", 0)
    liveness_delay = liveness.get("initialDelaySeconds", 0)
    assert liveness_delay > readiness_delay, (
        f"livenessProbe.initialDelaySeconds ({liveness_delay}) must be strictly greater than "
        f"readinessProbe.initialDelaySeconds ({readiness_delay})"
    )


def test_k8s_service():
    service_path = PROJECT_ROOT / "k8s" / "service.yaml"
    deployment_path = PROJECT_ROOT / "k8s" / "deployment.yaml"
    assert service_path.is_file(), f"{service_path} does not exist"

    with open(service_path, "r", encoding="utf-8") as f:
        svc = yaml.safe_load(f)
    with open(deployment_path, "r", encoding="utf-8") as f:
        dep = yaml.safe_load(f)

    assert svc.get("kind") == "Service", "k8s/service.yaml kind must be Service"
    assert svc.get("metadata", {}).get("name") == "mp170-svc", (
        "Service metadata.name must be 'mp170-svc'"
    )

    ports = svc.get("spec", {}).get("ports", [])
    assert any(p.get("port") == 80 and p.get("targetPort") == 8000 for p in ports), (
        "Service must expose port 80 forwarding to targetPort 8000"
    )

    svc_selector = svc.get("spec", {}).get("selector", {})
    pod_labels = dep.get("spec", {}).get("template", {}).get("metadata", {}).get("labels", {})
    assert svc_selector.items() <= pod_labels.items(), (
        "Every selector label in service.yaml must be present in the Deployment pod template labels"
    )


def test_dockerfile():
    path = PROJECT_ROOT / "Dockerfile"
    assert path.is_file(), f"{path} does not exist"
    text = path.read_text(encoding="utf-8")

    from_line = next((line for line in text.splitlines() if line.strip().startswith("FROM")), "")
    assert "python:3.12-slim" in from_line, "Dockerfile must start from python:3.12-slim"

    copy_req_idx = text.find("COPY requirements.txt")
    pip_install_idx = text.find("pip install")
    copy_app_idx = text.find("COPY app/")

    assert copy_req_idx != -1, "Dockerfile must contain 'COPY requirements.txt'"
    assert pip_install_idx != -1, "Dockerfile must contain 'pip install'"
    assert copy_app_idx != -1, "Dockerfile must contain 'COPY app/'"

    assert copy_req_idx < pip_install_idx, (
        "'COPY requirements.txt' must appear BEFORE 'pip install'"
    )
    assert pip_install_idx < copy_app_idx, (
        "'pip install' line must appear BEFORE 'COPY app/'"
    )

    assert "EXPOSE 8000" in text, "Dockerfile must contain 'EXPOSE 8000'"

    cmd_line = next((line for line in text.splitlines() if line.strip().startswith("CMD")), "")
    assert "uvicorn" in cmd_line, "CMD line must contain uvicorn"
    assert "app.main:app" in cmd_line, "CMD line must contain 'app.main:app'"
    assert "0.0.0.0" in cmd_line, "CMD line must contain '0.0.0.0'"
    assert "8000" in cmd_line, "CMD line must contain '8000'"


def test_dockerignore():
    path = PROJECT_ROOT / ".dockerignore"
    assert path.is_file(), ".dockerignore must exist"
    content = path.read_text(encoding="utf-8").strip()
    assert len(content) > 0, ".dockerignore must not be empty"


def test_ci_workflow():
    path = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
    assert path.is_file(), f"{path} does not exist"
    text = path.read_text(encoding="utf-8")

    assert re.search(r"^on:\s*$", text, re.MULTILINE) is not None, (
        r"ci.yml must contain a line matching ^on:\s*$"
    )
    for line in text.splitlines():
        assert not line.strip().startswith("true:"), (
            f"ci.yml must not contain a line starting with 'true:': found '{line}'"
        )
    assert "push" in text, "ci.yml must contain 'push'"
    assert "pytest" in text, "ci.yml must contain 'pytest'"


def test_requirements_pinned():
    path = PROJECT_ROOT / "requirements.txt"
    assert path.is_file(), f"{path} does not exist"
    lines = path.read_text(encoding="utf-8").splitlines()
    pin_pattern = re.compile(r"^[A-Za-z0-9_.\-\[\]]+==\S+$")

    checked = 0
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert pin_pattern.match(stripped), f"Line '{stripped}' in requirements.txt is not pinned"
        checked += 1

    assert checked > 0, "requirements.txt must have at least one dependency"


def test_params_config():
    path = PROJECT_ROOT / "params.yaml"
    assert path.is_file(), f"{path} does not exist"
    with open(path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)

    for key in ["paths", "models", "tracking_uri", "champion_alias"]:
        assert key in params, f"params.yaml missing required key '{key}'"

    assert isinstance(params["models"], list) and len(params["models"]) >= 3, (
        "params.yaml 'models' must be a list with at least 3 entries"
    )
