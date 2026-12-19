import numpy as np
import pytest

from matchtracker.detection.tiles import merge_tiles, rows_around, tile_starts


@pytest.mark.parametrize("total", [768, 769, 1920, 4096, 5000])
def test_tiles_cover_everything_with_enough_overlap(total):
    starts = tile_starts(total, 768, 100)
    assert starts[0] == 0 and starts[-1] + 768 == total
    assert all(a + 768 - b >= 100 for a, b in zip(starts, starts[1:], strict=False))


def test_narrow_image_is_one_tile():
    assert tile_starts(500, 768, 100) == [0]


def test_overlap_must_be_smaller_than_tile():
    with pytest.raises(ValueError):
        tile_starts(1000, 100, 100)


def merge(boxes, scores, groups, tiles):
    arrays = (np.array(a, float) for a in (boxes, scores, groups, tiles))
    return merge_tiles(*arrays, max_overlap=0.7).tolist()


def test_player_cut_by_a_seam_is_merged_into_the_full_box():
    full, half = [100, 0, 140, 100], [100, 0, 120, 100]
    assert merge([full, half], [0.9, 0.6], [0, 0], [0, 1]) == [0]


def test_overlapping_players_in_one_tile_are_both_kept():
    a, b = [100, 0, 140, 100], [102, 0, 142, 100]
    assert merge([a, b], [0.9, 0.8], [0, 0], [0, 0]) == [0, 1]


def test_ball_at_a_players_feet_is_kept():
    player, ball = [100, 0, 140, 100], [110, 90, 120, 100]
    assert merge([player, ball], [0.9, 0.5], [0, 1], [0, 1]) == [0, 1]


def test_no_detections():
    assert merge_tiles(np.empty((0, 4)), *(np.empty(0),) * 3, 0.7).tolist() == []


def test_rows_reach_a_margin_past_the_pitch_points():
    assert rows_around([155.0, 719.6, 400.0], margin=120, height=1080) == (35, 840)


def test_rows_stay_inside_the_image():
    assert rows_around([50.0, 1050.0], margin=120, height=1080) == (0, 1080)
