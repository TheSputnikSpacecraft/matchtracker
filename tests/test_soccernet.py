import pytest

from matchtracker.data.remote import clip_of
from matchtracker.data.soccernet import parse_clip, shared_games


def _person(image_id, category, team=None, pitch=True):
    foot = {"x_bottom_middle": -30.0, "y_bottom_middle": 22.0}
    return {
        "image_id": image_id,
        "track_id": 3,
        "category_id": category,
        "attributes": {"team": team},
        "bbox_image": {"x": 10, "y": 20, "w": 30, "h": 40},
        "bbox_pitch": foot if pitch else None,
    }


@pytest.fixture
def raw():
    """Synthetic file in SoccerNet's layout; contains no real data."""
    return {
        "info": {"name": "SNGS-001", "game_id": 8, "frame_rate": 25},
        "images": [
            {"image_id": "a", "file_name": "000001.jpg", "width": 1920, "height": 1080},
            {"image_id": "b", "file_name": "000002.jpg", "width": 1920, "height": 1080},
        ],
        "annotations": [
            _person("a", 1, "left"),
            _person("a", 4, pitch=False),
            _person("a", 7),
            {
                "image_id": "a",
                "category_id": 5,
                "lines": {"Middle line": [{"x": 0.5, "y": 0.1}, {"x": 0.5, "y": 0.9}]},
            },
            {"image_id": "a", "category_id": 6},
        ],
    }


def test_objects_are_parsed(raw):
    player, ball = parse_clip(raw).frames[0].objects
    assert (player.cls, player.team, player.pitch_xy) == ("player", "left", (-30.0, 22.0))
    assert player.xywh == (10, 20, 30, 40)
    assert (ball.cls, ball.pitch_xy) == ("ball", None)


def test_other_people_and_camera_are_not_detector_classes(raw):
    assert parse_clip(raw).class_counts() == {"player": 1, "ball": 1}


def test_frame_without_labels_is_kept(raw):
    # Dropping empty frames would hide false positives from the metrics.
    frame = parse_clip(raw).frames[1]
    assert frame.objects == () and frame.lines == {}


def test_pitch_lines_are_parsed(raw):
    assert parse_clip(raw).frames[0].lines == {"Middle line": ((0.5, 0.1), (0.5, 0.9))}


def test_shared_games_finds_leakage():
    games = {"train": ["1", "2", "2"], "valid": ["3"], "test": ["2"]}
    assert shared_games(games) == {"2": ["test", "train"]}


def test_no_leakage_when_games_are_disjoint():
    assert shared_games({"train": ["1"], "test": ["2"]}) == {}


@pytest.mark.parametrize(
    ("member", "expected"),
    [
        ("SNGS-147/img1/000001.jpg", "SNGS-147"),
        ("SNGS-147/Labels-GameState.json", "SNGS-147"),
        ("SNGS-147/", None),
        ("../../evil.jpg", None),
        ("SNGS-147/img1/../../../evil.jpg", None),
        ("/SNGS-147/img1/000001.jpg", None),
    ],
)
def test_only_expected_zip_members_are_accepted(member, expected):
    assert clip_of(member) == expected
