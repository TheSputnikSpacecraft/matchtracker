import numpy as np
import pytest

from matchtracker.pitch.panorama import PanoramaMapper, SphericalLens, on_pitch

SIZE = (4096, 1080)
LENS = SphericalLens(focal=1500, cx=2100, cy=500)
CAMERA_HEIGHT_M, CAMERA_DISTANCE_M = 8.0, 45.0


# LENS.cx is deliberately not the image centre (2048): the fit must cope without knowing it.
def to_pixels(metres):
    """Project pitch points through an ideal spherical camera: the inverse of the mapper."""
    x, y = metres[:, 0], metres[:, 1]
    depth = CAMERA_DISTANCE_M - y
    theta = np.arctan2(x, depth)
    phi = np.arctan2(CAMERA_HEIGHT_M, np.hypot(x, depth))
    return np.column_stack([LENS.cx + LENS.focal * theta, LENS.cy + LENS.focal * phi])


@pytest.fixture(scope="module")
def pitch_points():
    xs, ys = np.meshgrid(np.linspace(-50, 50, 8), np.linspace(-34, 34, 6))
    return np.column_stack([xs.ravel(), ys.ravel()])


@pytest.fixture(scope="module")
def mapper(pitch_points):
    return PanoramaMapper.fit(to_pixels(pitch_points), pitch_points, SIZE)


def test_recovers_points_it_was_not_fitted_to(mapper):
    unseen = np.array([[0, 0], [-41.5, 3], [12.3, -20.7], [33, 18]], float)
    error = np.linalg.norm(mapper.to_pitch(to_pixels(unseen)) - unseen, axis=1)
    assert error.max() < 0.1


def test_recovers_the_lens(mapper):
    assert mapper.lens.focal == pytest.approx(LENS.focal, rel=0.01)
    assert mapper.lens.cy == pytest.approx(LENS.cy, abs=5)


def test_point_outside_the_lens_is_nan_not_nonsense(mapper):
    out = mapper.to_pitch([[1e6, 500], to_pixels(np.array([[0.0, 0.0]]))[0]])
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()


def test_no_points(mapper):
    assert mapper.to_pitch([]).shape == (0, 2)


def test_too_few_points_is_rejected():
    with pytest.raises(ValueError, match="at least"):
        PanoramaMapper.fit([[0, 0]] * 3, [[0, 0]] * 3, SIZE)


def test_on_pitch_margin_and_nan():
    points = np.array([[0, 0], [52.5, 34], [54, 0], [56, 0], [0, -37], [np.nan, np.nan]])
    assert on_pitch(points, 105, 68, 2).tolist() == [True, True, True, False, False, False]
    assert on_pitch(points, 105, 68, 0).tolist() == [True, True, False, False, False, False]
