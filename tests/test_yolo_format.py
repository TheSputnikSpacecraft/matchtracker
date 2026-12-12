import pytest

from matchtracker.data.soccernet import LabelledClip, LabelledFrame, LabelledObject
from matchtracker.data.yolo_format import clip_box, coco_ground_truth, yolo_label


def make_frame(*objects):
    made = tuple(LabelledObject(1, cls, None, xywh, None) for cls, xywh in objects)
    return LabelledFrame("000001.jpg", 200, 100, made, {})


def test_yolo_line_is_scaled_centre_and_size():
    frame = make_frame(("ball", (50, 20, 20, 10)))
    assert yolo_label(frame) == "3 0.300000 0.250000 0.100000 0.100000\n"


def test_frame_without_objects_gives_an_empty_label():
    assert yolo_label(make_frame()) == ""


@pytest.mark.parametrize(
    ("box", "expected"),
    [
        ((10, 10, 20, 20), (10, 10, 20, 20)),
        ((-5, 90, 20, 20), (0, 90, 15, 10)),
        ((300, 10, 20, 20), None),
        ((10, 10, 0, 20), None),
    ],
)
def test_boxes_are_trimmed_to_the_image(box, expected):
    assert clip_box(box, 200, 100) == expected


def test_coco_ground_truth():
    frame = make_frame(("player", (1, 2, 3, 4)), ("referee", (500, 2, 3, 4)))
    clip = LabelledClip("SNGS-001", "8", 25, (frame,))
    truth = coco_ground_truth([(clip, frame)])
    assert truth["images"][0]["file_name"] == "SNGS-001_000001.jpg"
    assert truth["images"][0]["game_id"] == "8"
    (annotation,) = truth["annotations"]  # the box outside the image is gone
    assert annotation["id"] == 1 and annotation["area"] == 12
