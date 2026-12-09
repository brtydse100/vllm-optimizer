"""Reject settings that make vLLM 0.35 fail at startup, naming what replaces each one."""

from __future__ import annotations

from collections.abc import Mapping

from vllm_optimizer.config.arguments import canonical_argument_name
from vllm_optimizer.config.models import VTuneConfig
from vllm_optimizer.search.grid import definition_values

# `vllm serve` arguments that vLLM 0.35 removed; argument parsing now fails on them.
REMOVED_ARGUMENTS = {
    "disable-cascade-attn": "removed in vLLM 0.35; delete it",
    "mamba-cache-mode": "removed in vLLM 0.35 (it had no effect); delete it",
    "log-config-file": "removed in vLLM 0.35; set the VLLM_LOGGING_CONFIG_PATH environment variable instead",
}

# Environment variables that vLLM 0.35 refuses at startup.
REMOVED_ENVIRONMENT = {
    "VLLM_MARLIN_INPUT_DTYPE": (
        "removed in vLLM 0.34; use the --quantization humming server argument with VLLM_HUMMING_INPUT_QUANT_CONFIG"
    )
}

_RUNNER = "VLLM_USE_V2_MODEL_RUNNER"
_RUNNER_HINT = (
    "vLLM 0.34 removed Model Runner V1 and refuses any value other than 1; "
    "delete it (WSL2 no longer needs the old workaround)"
)


def validate_vllm_settings(config: VTuneConfig) -> None:
    """Raise ValueError naming every removed vLLM setting and what replaces it."""
    problems: list[str] = []
    for label, values in (
        ("server", config.server),
        ("server.config", config.external_server_config or {}),
        ("tune", config.tune),
    ):
        for name in values:
            canonical = canonical_argument_name(name)
            if canonical in REMOVED_ARGUMENTS:
                problems.append(f"{label}.{name} was {REMOVED_ARGUMENTS[canonical]}")
    for label, values in (("env", config.env), ("tune_env", config.tune_env)):
        problems.extend(_environment_problems(label, values))
    if problems:
        raise ValueError("unsupported vLLM setting(s): " + "; ".join(problems))


def _environment_problems(label: str, values: Mapping[str, object]) -> list[str]:
    problems = [f"{label}.{name} was {REMOVED_ENVIRONMENT[name]}" for name in values if name in REMOVED_ENVIRONMENT]
    if _RUNNER in values:
        raw = values[_RUNNER]
        candidates = definition_values(raw, f"{label}.{_RUNNER}") if label == "tune_env" else (raw,)
        if any(str(value).strip() != "1" for value in candidates):
            problems.append(f"{label}.{_RUNNER}: {_RUNNER_HINT}")
    return problems
