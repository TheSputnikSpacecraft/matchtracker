import numpy as np

from matchtracker.data.draw import draw_labels
from matchtracker.data.soccernet import LabelledFrame, LabelledObject


def test_draws_on_a_copy():
    image = np.zeros((100, 200, 3), np.uint8)
    obj = LabelledObject(1, "player", "left", (50, 40, 20, 30), (1.0, 2.0))
    frame = LabelledFrame("000001.jpg", 200, 100, (obj,), {"Middle line": ((0.1, 0.1), (0.1, 0.9))})
    out = draw_labels(image, frame)
    assert not image.any()
    assert tuple(out[40, 60]) == (255, 140, 0)  # top edge of the box
    assert tuple(out[50, 20]) == (80, 220, 80)  # pitch line
