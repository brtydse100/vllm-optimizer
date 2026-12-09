from pathlib import Path

import pytest

from vllm_optimizer.config.errors import ConfigValidationError
from vllm_optimizer.config.loader import load_config


def _write(tmp_path: Path, extra: str) -> Path:
    (tmp_path / "model").mkdir(exist_ok=True)
    source = tmp_path / "experiment.yaml"
    source.write_text(
        f"""experiment:
  name: vllm-settings
server:
  model: model
{extra}benchmark:
  runs:
    - name: requests
      profile: {{kind: synchronous}}
      constraints: [{{kind: max_requests, count: 2}}]
      data: [{{kind: synthetic_text, prompt_tokens: 4, output_tokens: 2}}]
optimization:
  maximize: output_tokens_per_second
""",
        encoding="utf-8",
    )
    return source


@pytest.mark.parametrize("value", ['"0"', "0", "false"])
def test_v1_runner_switch_is_rejected_with_the_fix(tmp_path: Path, value: str) -> None:
    source = _write(tmp_path, f"env:\n  VLLM_USE_V2_MODEL_RUNNER: {value}\n")

    with pytest.raises(ConfigValidationError, match="env.VLLM_USE_V2_MODEL_RUNNER: vLLM 0.34 removed Model Runner V1"):
        load_config(source)


def test_redundant_v2_runner_switch_is_allowed(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, 'env:\n  VLLM_USE_V2_MODEL_RUNNER: "1"\n'))

    assert config.env["VLLM_USE_V2_MODEL_RUNNER"] == "1"


def test_tuned_runner_switch_is_rejected_when_any_value_is_refused(tmp_path: Path) -> None:
    source = _write(tmp_path, 'tune_env:\n  VLLM_USE_V2_MODEL_RUNNER:\n    values: ["1", "0"]\n')

    with pytest.raises(ConfigValidationError, match="tune_env.VLLM_USE_V2_MODEL_RUNNER"):
        load_config(source)


@pytest.mark.parametrize(
    ("name", "hint"),
    [
        ("disable-cascade-attn", "removed in vLLM 0.35; delete it"),
        ("--mamba_cache_mode", "removed in vLLM 0.35 (it had no effect)"),
        ("log-config-file", "set the VLLM_LOGGING_CONFIG_PATH environment variable instead"),
    ],
)
def test_removed_server_arguments_are_rejected(tmp_path: Path, name: str, hint: str) -> None:
    source = _write(tmp_path, "")
    text = source.read_text(encoding="utf-8").replace("  model: model\n", f"  model: model\n  {name}: x\n")
    source.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigValidationError) as error:
        load_config(source)

    assert f"server.{name.removeprefix('--').replace('_', '-')} was removed" in str(error.value)
    assert hint in str(error.value)


def test_removed_arguments_are_rejected_in_tune_and_native_config(tmp_path: Path) -> None:
    (tmp_path / "vllm.yaml").write_text("model: model\nlog-config-file: logging.json\n", encoding="utf-8")
    source = _write(tmp_path, "tune:\n  disable-cascade-attn:\n    values: [true, false]\n")
    text = source.read_text(encoding="utf-8").replace("  model: model\n", "  config: vllm.yaml\n")
    source.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigValidationError) as error:
        load_config(source)

    assert "server.config.log-config-file was removed" in str(error.value)
    assert "tune.disable-cascade-attn was removed" in str(error.value)


def test_removed_environment_variable_names_its_replacement(tmp_path: Path) -> None:
    source = _write(tmp_path, "env:\n  VLLM_MARLIN_INPUT_DTYPE: int8\n")

    with pytest.raises(ConfigValidationError, match="VLLM_HUMMING_INPUT_QUANT_CONFIG"):
        load_config(source)


def test_current_settings_still_load(tmp_path: Path) -> None:
    source = _write(tmp_path, 'tune:\n  block-size:\n    values: [16, 64]\nenv:\n  VLLM_USE_FLASHINFER_SAMPLER: "0"\n')

    config = load_config(source)

    assert config.tune["block-size"] == {"values": [16, 64]}
