"""Typed settings loaded from YAML, so no thresholds or paths live in code."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, PositiveFloat, PositiveInt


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


class DetectionSettings(_Strict):
    weights: Path
    confidence: float = Field(ge=0, le=1)
    tile_width: PositiveInt
    tile_overlap: PositiveInt
    roi_top: int = Field(ge=0)
    roi_bottom: PositiveInt
    duplicate_overlap: float = Field(gt=0, le=1)


class TrackingSettings(_Strict):
    method: Literal["bytetrack", "botsort"]
    # BoT-SORT only: estimate how the camera moved between frames, and correct for it.
    camera_motion: Literal["none", "sparseOptFlow"]
    high_threshold: float = Field(ge=0, le=1)
    low_threshold: float = Field(ge=0, le=1)
    new_track_threshold: float = Field(ge=0, le=1)
    lost_frames: PositiveInt
    match_threshold: float = Field(ge=0, le=1)


class PipelineSettings(_Strict):
    frame_stride: PositiveInt
    pitch_margin_m: NonNegativeFloat
    preview_width: PositiveInt
    preview_quality: int = Field(ge=1, le=100)


class Settings(_Strict):
    data: DataSettings
    pitch: PitchSettings
    detection: DetectionSettings
    tracking: TrackingSettings
    pipeline: PipelineSettings


class TuningGrid(_Strict):
    stride: PositiveInt
    lost_frames: list[PositiveInt]
    match_threshold: list[float]


class TrackingEvalSettings(_Strict):
    """configs/tracking_eval.yaml: how trackers are scored on SoccerNet."""

    image_size: PositiveInt
    batch: PositiveInt
    strides: list[PositiveInt]
    tune: TuningGrid


def load_tracking_eval(path: Path = Path("configs/tracking_eval.yaml")) -> TrackingEvalSettings:
    return TrackingEvalSettings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_settings(path: Path = Path("configs/default.yaml")) -> Settings:
    return Settings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
