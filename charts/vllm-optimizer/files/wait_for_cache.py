"""Wait until OpenShift AI has finished caching the model on this pod's node."""

import json
import os
import ssl
import sys
import time
import urllib.request
from pathlib import Path

API = os.environ.get("CACHE_API", "https://kubernetes.default.svc")
CREDENTIALS = Path(os.environ.get("CACHE_CREDENTIALS", "/var/run/secrets/kubernetes.io/serviceaccount"))
INTERVAL = float(os.environ.get("CACHE_POLL_SECONDS", "15"))
# A download may take hours, but any other state must recover within this time.
STALL_LIMIT = float(os.environ.get("CACHE_STALL_SECONDS", "600"))


def cache_status(uri: str, node: str) -> str:
    request = urllib.request.Request(
        f"{API}/apis/serving.kserve.io/v1alpha1/localmodelcaches",
        headers={"Authorization": f"Bearer {(CREDENTIALS / 'token').read_text()}"},
    )
    context = ssl.create_default_context(cafile=CREDENTIALS / "ca.crt") if API.startswith("https") else None
    try:
        with urllib.request.urlopen(request, timeout=30, context=context) as response:
            items = json.load(response)["items"]
    except (OSError, ValueError) as error:
        return f"cannot read LocalModelCache: {error}"
    for item in items:
        if item["spec"]["sourceModelUri"] == uri:
            return item.get("status", {}).get("nodeStatus", {}).get(node) or "node is not in the cache's node group"
    return "no LocalModelCache has this URI"


def main() -> int:
    uri, node = os.environ["MODEL_URI"], os.environ["NODE_NAME"]
    healthy, previous = time.monotonic(), ""
    while (status := cache_status(uri, node)) != "NodeDownloaded":
        if status != previous:
            print(f"Waiting for {uri} on {node}: {status}", flush=True)
            previous = status
        if status in ("NodeDownloading", "NodeDownloadPending"):
            healthy = time.monotonic()
        elif time.monotonic() - healthy >= STALL_LIMIT:
            print(f"Model cache is not available on {node}: {status}", file=sys.stderr)
            return 1
        time.sleep(INTERVAL)
    print(f"{uri} is cached on {node}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
