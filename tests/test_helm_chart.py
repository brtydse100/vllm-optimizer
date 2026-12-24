import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

from vllm_optimizer.config.loader import load_config
from vllm_optimizer.orchestrator import Orchestrator

CHART = Path(__file__).parents[1] / "charts" / "vllm-optimizer"
VOLUMES = """models: {persistentVolumeClaim: {claimName: my-models}}
results: {persistentVolumeClaim: {claimName: my-results}}
"""

pytestmark = pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")


def _helm(tmp_path: Path, values: str, *options: str) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "values.yaml"
    path.write_text(values, encoding="utf-8")
    command = ["helm", "template", "demo", str(CHART), "-f", str(path), *options]
    return subprocess.run(command, capture_output=True, text=True, timeout=60)


def _render(tmp_path: Path, values: str = "", *options: str) -> dict[str, Any]:
    result = _helm(tmp_path, VOLUMES + values, *options)
    assert result.returncode == 0, result.stderr
    return {document["kind"]: document for document in yaml.safe_load_all(result.stdout) if document}


def _pod(rendered: dict[str, Any]) -> dict[str, Any]:
    return rendered["Job"]["spec"]["template"]["spec"]


def _validate(rendered: dict[str, Any], tmp_path: Path, model: str = "opt-125m") -> Any:
    (tmp_path / model).mkdir(parents=True)
    text = rendered["ConfigMap"]["data"]["experiment.yaml"].replace("/models/", f"{tmp_path}/")
    (tmp_path / "experiment.yaml").write_text(text, encoding="utf-8")
    config = load_config(tmp_path / "experiment.yaml")
    Orchestrator(config).validate()
    return config


def test_default_experiment_is_valid_and_saved_to_the_results_volume(tmp_path: Path) -> None:
    rendered = _render(tmp_path)
    config = _validate(rendered, tmp_path)
    assert str(config.experiment.output_dir) == "/results"
    volumes = {volume["name"]: volume for volume in _pod(rendered)["volumes"]}
    assert volumes["results"]["persistentVolumeClaim"]["claimName"] == "my-results"
    assert volumes["models"]["persistentVolumeClaim"]["claimName"] == "my-models"


def test_example_values_cache_the_model_the_experiment_uses(tmp_path: Path) -> None:
    rendered = _render(tmp_path, "", "-f", str(CHART / "values-example.yaml"))
    model = _pod(rendered)["initContainers"][0]["args"][0]
    config = _validate(rendered, tmp_path, model)
    assert config.server["model"] == str(tmp_path / model)


def test_model_cache_is_optional_and_only_its_download_can_write(tmp_path: Path) -> None:
    assert "initContainers" not in _pod(_render(tmp_path))
    pod = _pod(_render(tmp_path, "modelCache: [org/first, org/second]\nenv: [{name: HF_TOKEN, value: mock}]\n"))
    download = pod["initContainers"][0]
    assert download["args"] == ["org/first", "org/second"]
    assert download["env"][0]["name"] == "HF_TOKEN"
    assert download["volumeMounts"] == [{"name": "models", "mountPath": "/models"}]
    mounts = {mount["name"]: mount for mount in pod["containers"][0]["volumeMounts"]}
    assert mounts["models"]["readOnly"] is True


def test_packages_are_passed_as_arguments_and_replaceable(tmp_path: Path) -> None:
    container = _pod(_render(tmp_path, 'packages: ["vllm-optimizer==9.9", "extra>=1,<2"]\n'))["containers"][0]
    assert container["args"] == ["vllm-optimizer==9.9", "extra>=1,<2"]
    assert '"$@"' in container["command"][2]


def test_pod_settings_are_configurable(tmp_path: Path) -> None:
    values = """image: registry.example/vllm:custom
env: [{name: UV_INDEX_URL, value: "https://pypi.example"}]
resources: {limits: {nvidia.com/gpu: 4}}
nodeSelector: {gpu: l40}
tolerations: [{key: nvidia.com/gpu, operator: Exists}]
"""
    pod = _pod(_render(tmp_path, values))
    container = pod["containers"][0]
    assert container["image"] == "registry.example/vllm:custom"
    assert container["env"][0]["name"] == "UV_INDEX_URL"
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 4
    assert pod["nodeSelector"] == {"gpu": "l40"}
    assert pod["tolerations"][0]["operator"] == "Exists"


@pytest.mark.parametrize("missing", ["models", "results"])
def test_missing_volume_is_rejected(tmp_path: Path, missing: str) -> None:
    result = _helm(tmp_path, re.sub(rf"(?m)^{missing}:.*\n", "", VOLUMES))
    assert result.returncode != 0
    assert f"{missing} needs a volume source" in result.stderr
