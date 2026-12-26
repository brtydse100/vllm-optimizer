import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).parents[1] / "charts" / "vllm-optimizer" / "files" / "wait_for_cache.py"
URI = "s3://bucket/model"


def _wait(cluster: Any, tmp_path: Path, stall: str = "0.2") -> subprocess.CompletedProcess[str]:
    (tmp_path / "token").write_text("mock", encoding="utf-8")
    environment = os.environ | {
        "MODEL_URI": URI,
        "NODE_NAME": "gpu-1",
        "CACHE_API": cluster.url,
        "CACHE_CREDENTIALS": str(tmp_path),
        "CACHE_POLL_SECONDS": "0.05",
        "CACHE_STALL_SECONDS": stall,
    }
    return subprocess.run([sys.executable, SCRIPT], env=environment, capture_output=True, text=True, timeout=30)


def test_wait_follows_the_download_on_its_own_node(cluster: Any, tmp_path: Path) -> None:
    downloading = [cluster.cache(URI, "NodeDownloading")]
    cluster.polls = [
        [],
        [cluster.cache(URI, "NodeDownloadPending")],
        *[downloading] * 8,
        [cluster.cache(URI, "NodeDownloaded")],
    ]
    result = _wait(cluster, tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("NodeDownloading") == 1
    assert "is cached on gpu-1" in result.stdout


@pytest.mark.parametrize(
    ("uri", "state", "message"),
    [
        (URI, "NodeDownloadError", "NodeDownloadError"),
        (URI, "", "node is not in the cache's node group"),
        ("hf://other/model", "NodeDownloaded", "no LocalModelCache has this URI"),
    ],
)
def test_wait_gives_up_when_the_download_cannot_finish(
    cluster: Any, tmp_path: Path, uri: str, state: str, message: str
) -> None:
    cluster.polls = [[cluster.cache(uri, state)]]
    result = _wait(cluster, tmp_path)
    assert result.returncode == 1
    assert message in result.stderr
