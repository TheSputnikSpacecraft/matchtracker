from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from matchtracker.config import Settings, load_settings

CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def test_default_config_is_valid():
    assert load_settings(CONFIG).pitch.length_m == 105


def test_misspelt_key_is_rejected():
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["pitch"]["lenght_m"] = 100
    with pytest.raises(ValidationError, match="lenght_m"):
        Settings.model_validate(raw)


def test_negative_pitch_is_rejected():
    raw = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw["pitch"]["width_m"] = -1
    with pytest.raises(ValidationError):
        Settings.model_validate(raw)


def test_tuning_and_test_matches_do_not_overlap():
    data = load_settings(CONFIG).data
    assert not set(data.soccertrack_validation) & set(data.soccertrack_test)
