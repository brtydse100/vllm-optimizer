import hashlib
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


def _validate(rendered: dict[str, Any], tmp_path: Path) -> Any:
    (tmp_path / "opt-125m").mkdir()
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


def test_example_reads_the_openshift_ai_cache_on_the_selected_gpu_node(tmp_path: Path) -> None:
    rendered = _render(tmp_path, "", "-n", "tuning", "-f", str(CHART / "values-example.yaml"))
    pod = _pod(rendered)
    volume, claim = rendered["PersistentVolume"], rendered["PersistentVolumeClaim"]
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-H100-80GB-HBM3"}
    assert volume["spec"]["hostPath"]["path"] == "/var/lib/kserve/models"
    term = volume["spec"]["nodeAffinity"]["required"]["nodeSelectorTerms"][0]["matchExpressions"][0]
    assert term == {"key": "kserve/localmodel", "operator": "In", "values": ["worker"]}
    assert volume["spec"]["claimRef"] == {"namespace": "tuning", "name": claim["metadata"]["name"]}
    assert claim["spec"]["volumeName"] == volume["metadata"]["name"]
    source = {item["name"]: item for item in pod["volumes"]}["models"]["persistentVolumeClaim"]
    assert source == {"claimName": claim["metadata"]["name"], "readOnly": True}
    key = hashlib.sha256(b"hf://Qwen/Qwen3-0.6B").hexdigest()[:16]
    assert f"ln -sfn /model-cache/models/{key} /tmp/model\n" in pod["containers"][0]["command"][2]


def test_example_experiment_is_valid(tmp_path: Path) -> None:
    rendered = _render(tmp_path, "", "-f", str(CHART / "values-example.yaml"))
    text = rendered["ConfigMap"]["data"]["experiment.yaml"].replace("/tmp/model", str(tmp_path))
    (tmp_path / "experiment.yaml").write_text(text, encoding="utf-8")
    Orchestrator(load_config(tmp_path / "experiment.yaml")).validate()


def test_cache_volumes_are_only_created_for_the_model_cache(tmp_path: Path) -> None:
    rendered = _render(tmp_path)
    assert set(rendered) == {"ConfigMap", "Job"}
    assert "/tmp/model" not in _pod(rendered)["containers"][0]["command"][2]


def test_kueue_queue_label_is_optional(tmp_path: Path) -> None:
    assert "labels" not in _render(tmp_path)["Job"]["metadata"]
    metadata = _render(tmp_path, "queue: gpu-queue\n")["Job"]["metadata"]
    assert metadata["labels"] == {"kueue.x-k8s.io/queue-name": "gpu-queue"}


def test_gpu_type_is_combined_with_the_node_selector(tmp_path: Path) -> None:
    pod = _pod(_render(tmp_path, "gpuType: NVIDIA-B200\nnodeSelector: {zone: a}\n"))
    assert pod["nodeSelector"] == {"nvidia.com/gpu.product": "NVIDIA-B200", "zone": "a"}


def test_packages_are_passed_as_arguments_and_replaceable(tmp_path: Path) -> None:
    container = _pod(_render(tmp_path, 'packages: ["vllm-optimizer==9.9", "extra>=1,<2"]\n'))["containers"][0]
    assert container["args"] == ["vllm-optimizer==9.9", "extra>=1,<2"]
    assert '"$@"' in container["command"][2]


def test_pod_settings_are_configurable(tmp_path: Path) -> None:
    values = """image: registry.example/vllm:custom
env: [{name: PIP_INDEX_URL, value: "https://pypi.example"}]
resources: {limits: {nvidia.com/gpu: 4}}
nodeSelector: {gpu: l40}
tolerations: [{key: nvidia.com/gpu, operator: Exists}]
"""
    pod = _pod(_render(tmp_path, values))
    container = pod["containers"][0]
    assert container["image"] == "registry.example/vllm:custom"
    assert container["env"][-1]["name"] == "PIP_INDEX_URL"
    assert container["resources"]["limits"]["nvidia.com/gpu"] == 4
    assert pod["nodeSelector"] == {"gpu": "l40"}
    assert pod["tolerations"][0]["operator"] == "Exists"


@pytest.mark.parametrize(
    ("missing", "message"), [("models", "set modelCache.uri or models"), ("results", "results needs a volume source")]
)
def test_missing_volume_is_rejected(tmp_path: Path, missing: str, message: str) -> None:
    result = _helm(tmp_path, re.sub(rf"(?m)^{missing}:.*\n", "", VOLUMES))
    assert result.returncode != 0
    assert message in result.stderr
