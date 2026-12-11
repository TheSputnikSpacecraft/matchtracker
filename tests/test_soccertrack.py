import pytest

from matchtracker.data.soccertrack import parse_boxes, parse_keypoints


def test_boxes_are_grouped_by_frame():
    frames = parse_boxes(["0,1,10.5,20,5,8,-1,-1,-1,-1", "0,2,1,2,3,4,-1,-1,-1,-1", "7,1,0,0,1,1"])
    assert sorted(frames) == [0, 7]
    assert [o.track_id for o in frames[0]] == [1, 2]
    assert frames[0][0].xywh == (10.5, 20, 5, 8)


def test_keypoint_origin_moves_to_centre_spot():
    raw = {"(52.5,34)": [100, 200], "(0,68)": [1, 2]}
    pairs = parse_keypoints(raw, length_m=105, width_m=68)
    assert pairs == [((100, 200), (0, 0)), ((1, 2), (-52.5, 34))]


def test_bad_keypoint_name_is_rejected():
    with pytest.raises(ValueError, match="corner"):
        parse_keypoints({"corner": [1, 2]}, 105, 68)
