"""A minimal Kubernetes API for Helm chart tests. It holds no real cluster data."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

KSERVE = "serving.kserve.io/v1alpha1"
KINDS = {"v1": ["ConfigMap", "PersistentVolumeClaim", "ServiceAccount"], "batch/v1": ["Job"], KSERVE: []}
CLUSTER_KINDS = {
    "v1": ["PersistentVolume"],
    "rbac.authorization.k8s.io/v1": ["ClusterRole", "ClusterRoleBinding"],
    KSERVE: ["LocalModelCache"],
}


def _discovery() -> dict[str, Any]:
    documents: dict[str, Any] = {
        "/version": {"major": "1", "minor": "33", "gitVersion": "v1.33.0"},
        "/api": {"kind": "APIVersions", "versions": ["v1"]},
    }
    groups = []
    for version in KINDS | CLUSTER_KINDS:
        resources = [
            {"name": f"{kind.lower()}s", "kind": kind, "namespaced": kind in KINDS.get(version, []), "verbs": ["list"]}
            for kind in KINDS.get(version, []) + CLUSTER_KINDS.get(version, [])
        ]
        path = "/api/v1" if version == "v1" else f"/apis/{version}"
        documents[path] = {"kind": "APIResourceList", "groupVersion": version, "resources": resources}
        if version != "v1":
            entry = {"groupVersion": version, "version": version.split("/")[1]}
            groups.append({"name": version.split("/")[0], "versions": [entry], "preferredVersion": entry})
    documents["/apis"] = {"kind": "APIGroupList", "groups": groups}
    return documents


class Cluster(ThreadingHTTPServer):
    """Serves one list of LocalModelCaches per poll and repeats the last one."""

    polls: list[list[dict[str, Any]]]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    @staticmethod
    def cache(uri: str, state: str = "", release: str = "") -> dict[str, Any]:
        owner = {"meta.helm.sh/release-name": release, "meta.helm.sh/release-namespace": "tuning"} if release else {}
        return {
            "apiVersion": KSERVE,
            "kind": "LocalModelCache",
            "metadata": {"name": "existing", "annotations": owner},
            "spec": {"sourceModelUri": uri},
            "status": {"nodeStatus": {"gpu-1": state, "gpu-2": "NodeDownloaded"}} if state else {},
        }


class _Handler(BaseHTTPRequestHandler):
    server: Cluster
    discovery = _discovery()

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        document: Any = self.discovery.get(path)
        if path == f"/apis/{KSERVE}/localmodelcaches":
            polls = self.server.polls
            items = polls.pop(0) if len(polls) > 1 else polls[0]
            document = {"apiVersion": KSERVE, "kind": "LocalModelCacheList", "items": items}
        body = json.dumps(document or {}).encode()
        self.send_response(200 if document else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def cluster() -> Iterator[Cluster]:
    server = Cluster(("127.0.0.1", 0), _Handler)
    server.polls = [[]]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()
