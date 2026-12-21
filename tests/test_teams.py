import cv2
import numpy as np
import pytest

from matchtracker.config import load_settings
from matchtracker.teams.assign import TeamModel, TeamSides, agreement
from matchtracker.teams.colour import shirt_colours

SETTINGS = load_settings().teams
GRASS = (40, 140, 40)  # blue, green, red


def player(shirt: tuple[int, int, int]) -> np.ndarray:
    """A 64 x 128 crop: grass everywhere, a shirt-coloured body in the middle."""
    crop = np.zeros((128, 64, 3), np.uint8)
    crop[:] = GRASS
    crop[15:70, 20:44] = shirt
    return crop


def lab(bgr: tuple[int, int, int]) -> np.ndarray:
    """In proper Lab units: L 0-100, a and b around 0."""
    l8, a8, b8 = cv2.cvtColor(np.array([[bgr]], np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    return np.array([l8 * 100 / 255, a8 - 128, b8 - 128])


def test_shirt_colour_ignores_the_grass():
    red = (30, 30, 200)
    colour = shirt_colours([player(red)], SETTINGS)[0]
    assert colour == pytest.approx(lab(red), abs=1)


def test_a_green_kit_on_grass_still_gives_a_colour():
    # Everything is "grass", so the whole shirt area is used instead of nothing.
    colour = shirt_colours([player(GRASS)], SETTINGS)[0]
    assert colour == pytest.approx(lab(GRASS), abs=1)


def test_two_kits_become_two_teams():
    red, white = (30, 30, 200), (230, 230, 230)
    crops = [player(red)] * 5 + [player(white)] * 5
    features = shirt_colours(crops, SETTINGS)
    teams = TeamModel.fit(features, seed=0).predict(features)
    assert agreement(teams, [0] * 5 + [1] * 5) == 1


def test_fitting_is_repeatable():
    rng = np.random.default_rng(1)
    features = np.vstack([rng.normal(0, 1, (20, 3)), rng.normal(5, 1, (20, 3))])
    a, b = TeamModel.fit(features, seed=3), TeamModel.fit(features, seed=3)
    assert np.array_equal(a.centres, b.centres)


def test_agreement_does_not_care_which_group_is_called_zero():
    assert agreement([1, 1, 0, 0], [0, 0, 1, 1]) == 1
    assert agreement([0, 1, 0, 1], [0, 0, 1, 1]) == 0.5


def test_keeper_joins_the_team_defending_their_goal() -> None:
    sides = TeamSides()
    assert sides.keeper_team(-50.0) is None  # nothing seen yet
    sides.add([-30.0, -20.0, 10.0, 25.0], [0, 0, 1, 1])  # team 0 defends the left goal
    assert sides.keeper_team(-50.0) == 0
    assert sides.keeper_team(48.0) == 1
    assert sides.keeper_team(float("nan")) is None


def test_one_attacking_frame_does_not_swap_the_sides() -> None:
    sides = TeamSides()
    for _ in range(5):
        sides.add([-30.0, -20.0, 10.0, 25.0], [0, 0, 1, 1])
    # Team 1 attacks the left goal: in this frame both teams are on the left, team 1 deepest.
    sides.add([-35.0, -30.0, -45.0, -40.0], [0, 0, 1, 1])
    assert sides.keeper_team(-50.0) == 0  # the left keeper is still team 0's


def test_two_teams_need_two_players():
    with pytest.raises(ValueError, match="two players"):
        TeamModel.fit(np.zeros((1, 3)), seed=0)


def _scene():
    """Two red players on the left, two white on the right, a keeper and a referee."""
    from matchtracker.detection.classes import GOALKEEPER, PLAYER, REFEREE
    from matchtracker.tracking.tracker import Track

    image = np.zeros((200, 600, 3), np.uint8)
    image[:] = GRASS
    boxes = {1: 50, 2: 120, 3: 380, 4: 450, 5: 10, 6: 300}  # id -> left edge
    kits = {1: (30, 30, 200), 2: (30, 30, 200), 3: (230, 230, 230), 4: (230, 230, 230)}
    roles = {5: GOALKEEPER, 6: REFEREE}
    tracks = []
    for track_id, left in boxes.items():
        image[30:150, left + 10 : left + 30] = kits.get(track_id, (0, 0, 0))
        tracks.append(Track(track_id, roles.get(track_id, PLAYER), (left, 20.0, left + 40, 180.0)))
    pitch_x = [-30.0, -20.0, 20.0, 30.0, -50.0, 0.0]
    return image, tracks, pitch_x


def test_live_teams_learn_then_label_players_keeper_and_referee():
    from matchtracker.teams.live import LiveTeams

    settings = SETTINGS.model_copy(update={"learn_frames": 2})
    teams = LiveTeams(settings, lambda crops: shirt_colours(crops, settings))
    image, tracks, pitch_x = _scene()
    assert teams.update(image, tracks, pitch_x) == [None] * 6  # still learning
    red, _, white, _, keeper, referee = teams.update(image, tracks, pitch_x)
    assert {red, white} == {0, 1}
    assert teams.update(image, tracks, pitch_x)[:4] == [red, red, white, white]
    assert keeper == red  # in the half the red team defends
    assert referee is None


def test_a_track_moved_onto_another_player_changes_team():
    from matchtracker.detection.classes import PLAYER
    from matchtracker.teams.live import LiveTeams
    from matchtracker.tracking.tracker import Track

    settings = SETTINGS.model_copy(update={"learn_frames": 2, "vote_window": 3})
    teams = LiveTeams(settings, lambda crops: shirt_colours(crops, settings))
    image, tracks, pitch_x = _scene()
    for _ in range(5):
        red, _, white, *_ = teams.update(image, tracks, pitch_x)
    # The tracker gives track 1 (red) the box of a white player from now on.
    tracks[0] = Track(1, PLAYER, tracks[2].xyxy)
    after = [teams.update(image, tracks, pitch_x)[0] for _ in range(3)]
    assert after[-1] == white  # the window has forgotten the red votes
