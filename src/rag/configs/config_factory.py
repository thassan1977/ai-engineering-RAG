from pathlib import Path
from typing import Any

from rag.configs.config import ExperimentSettings, load_settings


class ConfigFactory:
    def __init__(self, default_yaml: Path = Path("configs/default.yaml")) -> None:
        self.default_yaml = default_yaml

    def from_default(self) -> ExperimentSettings:
        return load_settings(self.default_yaml)

    def from_yaml(self, path: str | Path) -> ExperimentSettings:
        if not path:
            raise ValueError("path must be provided")
        return load_settings(path)

    def from_overrides(
        self,
        overrides: dict[str, Any],
        base_yaml: str | Path | None = None,
    ) -> ExperimentSettings:
        target_yaml = Path(base_yaml) if base_yaml is not None else self.default_yaml
        base = load_settings(target_yaml)
        merged = base.model_dump()
        _deep_update(merged, overrides)
        return ExperimentSettings.model_validate(merged)


# deep update instead of shallow update
def _deep_update(target: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    for key, value in updates.items():
        if key in target and isinstance(target[key], dict) and isinstance(value, dict):
            _deep_update(target[key], value)
        else:
            target[key] = value
    return target
