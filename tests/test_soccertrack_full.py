import numpy as np

from matchtracker.data.soccertrack_full import Half, align, label_shift, to_metres

LENGTH, WIDTH = 105.0, 68.0
RNG = np.random.default_rng(0)


def wandering_half(frames: int, players: int, first_frame: int) -> Half:
    """Players drifting smoothly about the pitch, in the file's 0-1 units."""
    steps = RNG.normal(0, 0.002, (frames, players, 2))
    positions = np.clip(RNG.uniform(0.1, 0.9, (1, players, 2)) + steps.cumsum(0), 0, 1)
    ball = positions[:, 0].copy()  # player 0 has it unless a test moves it
    ids = tuple(f"p{i}" for i in range(players))
    return Half(
        "FIRST_HALF", first_frame, ids, positions.astype(np.float32), ball.astype(np.float32)
    )


def test_align_finds_the_offset_the_flip_and_who_is_who() -> None:
    half = wandering_half(3000, 22, first_frame=251)
    offset, flip = 1251, (1, -1)
    samples = list(range(0, 600, 100))
    metres, ids = {}, {}
    for t in samples:
        truth = to_metres(half.positions[t + offset - half.first_frame], flip, LENGTH, WIDTH)
        order = RNG.permutation(22)  # the clip lists people in its own order, with its own ids
        metres[t] = truth[order] + RNG.normal(0, 0.3, (22, 2))
        ids[t] = order + 100
    found = align(metres, ids, {"FIRST_HALF": half}, LENGTH, WIDTH, samples, 25, 10.0)
    assert (found.period, found.offset, found.flip) == ("FIRST_HALF", offset, flip)
    assert found.median_error_m < 1.0
    assert all(found.identity[box] == f"p{box - 100}" for box in found.identity)


def test_label_shift_puts_the_ball_on_the_labelled_player() -> None:
    half = wandering_half(3000, 5, first_frame=251)
    shift = 276  # tracking frame = label frame + shift
    label_frames = np.arange(0, 2500, 37)
    # Each label names a player, who keeps the ball until the next label.
    owner = RNG.integers(0, 5, len(label_frames))
    rows = np.arange(len(half.ball))
    holder = owner[
        np.clip(
            np.searchsorted(label_frames + shift - half.first_frame, rows, "right") - 1, 0, None
        )
    ]
    ball = half.positions[rows, holder]
    moved = Half(half.period, half.first_frame, half.player_ids, half.positions, ball)
    found, spread = label_shift(moved, label_frames, owner, 5)
    assert found == shift and spread == 0.0
