"""Typed settings loaded from YAML, so no thresholds or paths live in code."""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, PositiveFloat


class _Strict(BaseModel):
    # forbid: a misspelt key fails loudly instead of silently using a default.
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataSettings(_Strict):
    root: Path
    soccernet_repo: str
    soccertrack_repo: str
    soccertrack_validation: list[str]
    soccertrack_test: list[str]


class PitchSettings(_Strict):
    length_m: PositiveFloat
    width_m: PositiveFloat


class Settings(_Strict):
    data: DataSettings
    pitch: PitchSettings


def load_settings(path: Path = Path("configs/default.yaml")) -> Settings:
    return Settings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
