import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

CHART = Path(__file__).parents[1] / "charts" / "vllm-optimizer"
URI = "s3://bucket/model"

pytestmark = pytest.mark.skipif(shutil.which("helm") is None, reason="helm is not installed")


def _template(tmp_path: Path, create: dict[str, Any], *options: str) -> list[dict[str, Any]]:
    values = {"results": {"emptyDir": {}}, "modelCache": {"uri": URI, "create": create}}
    path = tmp_path / "values.yaml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    command = ["helm", "template", "demo", str(CHART), "-n", "tuning", "-f", str(path), *options]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    return [document for document in yaml.safe_load_all(result.stdout) if document]


def _only(documents: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    (document,) = [item for item in documents if item["kind"] == kind]
    return document


def test_created_cache_is_kept_and_accepts_any_spec_field(tmp_path: Path) -> None:
    documents = _template(tmp_path, {"modelSize": "40Gi", "serviceAccountName": "s3-reader"})
    cache = _only(documents, "LocalModelCache")
    assert cache["metadata"]["annotations"]["helm.sh/resource-policy"] == "keep"
    assert cache["metadata"]["name"].endswith(hashlib.sha256(URI.encode()).hexdigest()[:16])
    assert cache["spec"] == {
        "sourceModelUri": URI,
        "modelSize": "40Gi",
        "nodeGroups": ["workers"],
        "serviceAccountName": "s3-reader",
    }


def test_experiment_is_validated_before_waiting_and_run_after(tmp_path: Path) -> None:
    documents = _template(tmp_path, {"modelSize": "40Gi"})
    pod = _only(documents, "Job")["spec"]["template"]["spec"]
    script = pod["containers"][0]["command"][2]
    steps = ["vllm-opt validate", "wait_for_cache.py", "ln -sfn", "exec vllm-opt"]
    assert sorted(steps, key=script.index) == steps
    assert "wait_for_cache.py" in _only(documents, "ConfigMap")["data"]
    assert pod["serviceAccountName"] == _only(documents, "ServiceAccount")["metadata"]["name"]
    assert _only(documents, "ClusterRole")["rules"] == [
        {"apiGroups": ["serving.kserve.io"], "resources": ["localmodelcaches"], "verbs": ["list"]}
    ]


def test_an_existing_cache_does_not_wait_or_need_cluster_access(tmp_path: Path) -> None:
    documents = _template(tmp_path, {})
    pod = _only(documents, "Job")["spec"]["template"]["spec"]
    assert pod["automountServiceAccountToken"] is False
    assert "wait_for_cache" not in pod["containers"][0]["command"][2]
    kinds = {item["kind"] for item in documents}
    assert kinds == {"ConfigMap", "PersistentVolume", "PersistentVolumeClaim", "Job"}


@pytest.mark.parametrize(
    ("existing", "created"),
    [
        (None, True),
        ((URI, "", ""), False),
        ((URI, "", "another"), False),
        ((URI, "", "demo"), True),
        (("hf://other/model", "", ""), True),
    ],
)
def test_a_cache_with_the_same_uri_is_reused(
    cluster: Any, tmp_path: Path, existing: tuple[str, str, str] | None, created: bool
) -> None:
    cluster.polls = [[cluster.cache(*existing)] if existing else []]
    kubeconfig = tmp_path / "kubeconfig"
    kubeconfig.write_text(
        yaml.safe_dump(
            {
                "apiVersion": "v1",
                "kind": "Config",
                "current-context": "mock",
                "clusters": [{"name": "mock", "cluster": {"server": cluster.url}}],
                "contexts": [{"name": "mock", "context": {"cluster": "mock", "user": ""}}],
            }
        ),
        encoding="utf-8",
    )
    documents = _template(
        tmp_path,
        {"modelSize": "40Gi"},
        "--dry-run=server",
        "--disable-openapi-validation",
        "--kubeconfig",
        str(kubeconfig),
    )
    assert any(item["kind"] == "LocalModelCache" for item in documents) is created
    assert "wait_for_cache.py" in _only(documents, "Job")["spec"]["template"]["spec"]["containers"][0]["command"][2]
