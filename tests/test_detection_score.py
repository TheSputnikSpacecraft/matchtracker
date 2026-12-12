import pytest

from matchtracker.evaluation.detection import average_precision

PLAYER, REFEREE, BALL = 0, 2, 3


def truth(*objects, images=1):
    """``objects`` are (image id, class, box)."""
    return {
        "images": [{"id": i + 1} for i in range(images)],
        "categories": [],
        "annotations": [
            {"id": n, "image_id": i, "category_id": c, "bbox": b, "area": b[2] * b[3], "iscrowd": 0}
            for n, (i, c, b) in enumerate(objects, start=1)
        ],
    }


def guess(image, cls, box, score=0.9):
    return {"image_id": image, "category_id": cls, "bbox": box, "score": score}


BOX, FAR = [10, 10, 20, 40], [200, 200, 20, 40]


def test_perfect_detection():
    result = average_precision(truth((1, PLAYER, BOX)), [guess(1, PLAYER, BOX)], [PLAYER])
    assert result == {"images": 1, "objects": 1, "ap50": 1.0, "ap50_95": 1.0}


def test_missing_half_the_objects():
    both = truth((1, PLAYER, BOX), (1, PLAYER, FAR))
    result = average_precision(both, [guess(1, PLAYER, BOX)], [PLAYER])
    assert result["ap50"] == pytest.approx(0.5, abs=0.01)


def test_confident_false_alarm_costs_more_than_an_unsure_one():
    one = truth((1, PLAYER, BOX))
    sure = average_precision(one, [guess(1, PLAYER, BOX, 0.5), guess(1, PLAYER, FAR, 0.9)], [0])
    unsure = average_precision(one, [guess(1, PLAYER, BOX, 0.5), guess(1, PLAYER, FAR, 0.1)], [0])
    assert sure["ap50"] == pytest.approx(0.5) and unsure["ap50"] == 1.0


def test_loose_box_passes_ap50_but_not_the_stricter_average():
    loose = [10, 10, 20, 28]  # IoU 0.7
    result = average_precision(truth((1, PLAYER, BOX)), [guess(1, PLAYER, loose)], [PLAYER])
    assert result["ap50"] == 1.0
    assert result["ap50_95"] == pytest.approx(0.5, abs=0.11)


def test_roles_can_be_scored_together_as_people():
    one = truth((1, REFEREE, BOX))
    wrong_role = [guess(1, PLAYER, BOX)]
    assert average_precision(one, wrong_role, [REFEREE])["ap50"] == 0
    assert average_precision(one, wrong_role, [PLAYER, REFEREE])["ap50"] == 1


def test_scoring_one_match_ignores_the_others():
    two = truth((1, BALL, BOX), (2, BALL, BOX), images=2)
    assert average_precision(two, [guess(1, BALL, BOX)], [BALL], [1])["ap50"] == 1


def test_nothing_to_find_is_undefined_not_zero():
    assert average_precision(truth(), [guess(1, BALL, BOX)], [BALL])["ap50"] is None
