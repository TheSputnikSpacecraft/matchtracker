"""Our detector classes, and how other models' class names map to them."""

from collections.abc import Mapping

CLASS_NAMES = ("player", "goalkeeper", "referee", "ball")
PLAYER, GOALKEEPER, REFEREE, BALL = range(4)

# The pretrained COCO model knows only people and balls, so everyone starts as a player.
_COCO_NAMES = {"person": "player", "sports ball": "ball"}


def class_map(model_names: Mapping[int, str]) -> dict[int, int]:
    """Map a model's class ids to ours, leaving out classes we do not use."""
    mapping = {}
    for model_id, name in model_names.items():
        ours = _COCO_NAMES.get(name, name)
        if ours in CLASS_NAMES:
            mapping[model_id] = CLASS_NAMES.index(ours)
    if BALL not in mapping.values() or PLAYER not in mapping.values():
        raise ValueError("this model detects no players or no ball")
    return mapping
