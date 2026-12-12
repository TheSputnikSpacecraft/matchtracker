import pytest

from matchtracker.detection.classes import BALL, CLASS_NAMES, PLAYER, class_map
from matchtracker.engine.messages import ROLES


def test_pretrained_model_classes():
    assert class_map({0: "person", 1: "bicycle", 32: "sports ball"}) == {0: PLAYER, 32: BALL}


def test_fine_tuned_model_classes():
    names = {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}
    assert class_map(names) == {0: 0, 1: 1, 2: 2, 3: 3}


def test_wrong_model_is_rejected():
    with pytest.raises(ValueError):
        class_map({0: "cat", 1: "dog"})


def test_message_roles_line_up_with_detector_classes():
    assert (*ROLES, "ball") == CLASS_NAMES
