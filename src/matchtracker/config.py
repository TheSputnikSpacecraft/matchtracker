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
    # cpu for PyTorch weights (.pt). An OpenVINO export (a *_openvino_model folder) can also
    # run on xpu (the Intel GPU) or npu.
    device: Literal["cpu", "xpu", "npu"]
    confidence: float = Field(ge=0, le=1)
    tile_width: PositiveInt
    tile_overlap: PositiveInt
    roi_margin: int = Field(ge=0)  # pixels above and below the pitch's marked points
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


class BallSettings(_Strict):
    start_score: float = Field(ge=0, le=1)  # confidence needed to pick up a ball afresh
    gate_widths: PositiveFloat  # how far, in ball widths per frame, the ball may stray
    max_gap: int = Field(ge=0)  # processed frames a lost ball is still searched for and filled


class EventSettings(_Strict):
    control_radius_m: PositiveFloat
    min_hold_frames: PositiveInt
    max_flight_s: PositiveFloat


class TeamSettings(_Strict):
    method: Literal["colour", "embedding"]
    seed: int
    # Shirt area, as fractions of the box: rows from the top, columns from the left.
    shirt_rows: tuple[float, float]
    shirt_columns: tuple[float, float]
    grass_hue: tuple[int, int]  # OpenCV hue runs 0-179; green grass sits around 35-85
    grass_saturation: int = Field(ge=0, le=255)
    min_shirt_pixels: PositiveInt
    embedding_model: str
    embedding_batch: PositiveInt
    learn_frames: PositiveInt  # processed frames of players collected before teams are fixed
    vote_window: PositiveInt  # a track's team is the majority of its last this-many descriptions
    describe_every: PositiveInt  # describe each track every this-many processed frames
    crop_size: tuple[PositiveInt, PositiveInt]  # width, height each player is resized to


class PipelineSettings(_Strict):
    frame_stride: PositiveInt
    pitch_margin_m: NonNegativeFloat
    preview_width: PositiveInt
    preview_quality: int = Field(ge=1, le=100)
    reader: Literal["inline", "process"]
    detect_ahead: bool
    live: bool


class Settings(_Strict):
    data: DataSettings
    pitch: PitchSettings
    detection: DetectionSettings
    tracking: TrackingSettings
    ball: BallSettings
    teams: TeamSettings
    events: EventSettings
    pipeline: PipelineSettings


class TuningGrid(_Strict):
    stride: PositiveInt
    lost_frames: list[PositiveInt]
    match_threshold: list[float]


class BallGrid(_Strict):
    stride: PositiveInt
    start_score: list[float]
    gate_widths: list[PositiveFloat]
    max_gap: list[int]
    max_delay_s: PositiveFloat
    fps: PositiveFloat


class BallEvalSettings(_Strict):
    hit_radius_widths: PositiveFloat
    tune: BallGrid


class TrackingEvalSettings(_Strict):
    """configs/tracking_eval.yaml: how trackers are scored on SoccerNet."""

    image_size: PositiveInt
    batch: PositiveInt
    strides: list[PositiveInt]
    tune: TuningGrid
    ball: BallEvalSettings


class AlignSettings(_Strict):
    sample_every: PositiveInt
    coarse_step: PositiveInt
    cap_m: PositiveFloat
    max_timing_spread_m: PositiveFloat


class TeamEvalSettings(_Strict):
    """configs/team_eval.yaml: how team assignment is scored on SoccerNet."""

    every_n_frames: PositiveInt
    crop_width: PositiveInt
    crop_height: PositiveInt
    learn_frames: PositiveInt
    align: AlignSettings


def load_team_eval(path: Path = Path("configs/team_eval.yaml")) -> TeamEvalSettings:
    return TeamEvalSettings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_tracking_eval(path: Path = Path("configs/tracking_eval.yaml")) -> TrackingEvalSettings:
    return TrackingEvalSettings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


class KeypointLabelSettings(_Strict):
    person_weight: NonNegativeFloat
    robust_scale_m: PositiveFloat
    max_line_error_m: PositiveFloat
    min_line_points: PositiveInt


class KeypointUseSettings(_Strict):
    min_confidence: float = Field(ge=0, le=1)
    min_keypoints: int = Field(ge=4)
    max_hold_frames: int = Field(ge=0)
    ransac_threshold_m: PositiveFloat
    max_centre_outside_m: NonNegativeFloat


class KeypointChoice(_Strict):
    """The settings eval/pitch_tv.py tunes; the rest of KeypointUseSettings stays fixed."""

    min_confidence: float = Field(ge=0, le=1)
    min_keypoints: int = Field(ge=4)
    max_hold_frames: int = Field(ge=0)


class KeypointTuning(_Strict):
    baseline: KeypointChoice
    min_confidence: list[float]
    min_keypoints: list[int]
    max_hold_frames: list[int]
    max_unsolved_share: float = Field(ge=0, le=1)


class CutSettings(_Strict):
    tolerance_frames: int = Field(ge=0)
    thresholds: list[PositiveFloat]


class KeypointSettings(_Strict):
    """configs/keypoints.yaml. ``train`` goes straight to Ultralytics, so it is not checked."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    keep_one_frame_in: dict[str, PositiveInt]
    labels: KeypointLabelSettings
    train: dict[str, object]
    use: KeypointUseSettings
    tuning: KeypointTuning
    cuts: CutSettings


class EventGrid(_Strict):
    control_radius_m: list[PositiveFloat]
    min_hold_frames: list[PositiveInt]
    max_flight_s: list[PositiveFloat]


class EventEvalSettings(_Strict):
    """configs/events_eval.yaml: how passes and interceptions are scored on SoccerTrack."""

    tolerance_s: PositiveFloat
    pass_labels: list[str]
    touch_labels: list[str]
    stoppage_labels: list[str]
    grid: EventGrid


def load_events_eval(path: Path = Path("configs/events_eval.yaml")) -> EventEvalSettings:
    return EventEvalSettings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_keypoints(path: Path = Path("configs/keypoints.yaml")) -> KeypointSettings:
    return KeypointSettings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_settings(path: Path = Path("configs/default.yaml")) -> Settings:
    return Settings.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def offline(settings: Settings) -> Settings:
    """The same settings with live mode off, so no frame is ever dropped: for evaluation."""
    return settings.model_copy(
        update={"pipeline": settings.pipeline.model_copy(update={"live": False})}
    )
