"""Hand-computed checks for the per-view arithmetic of ``aomma.scoring.score2``.

Every fixture is a tiny array with its expected values computed by hand from
``specs/score.md``; the real scans are never touched here.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from aomma.scoring.score2 import (
    B,
    MIN_VALID,
    SEEN_WITHIN,
    InputShot,
    cloud_valid,
    compare,
    grid_camera,
    laser_grid,
    lidar_at,
    lidar_valid,
    reduce_2x2,
    scale_k,
    seen_mask,
    venue_scores,
    view_rows,
    view_values,
)

EPS = 1e-6
ROWS, COLS = 30, 40


def test_fixture_1_flat_offset():
    """Reference 2.0 everywhere, rendered 2.1: 10 cm error, fully covered."""
    reference = np.full((ROWS, COLS), 2.0)
    rendered = np.full((ROWS, COLS), 2.1)
    valid = np.ones((ROWS, COLS), dtype=bool)
    values = view_values(rendered, reference, valid)
    assert values.scored
    assert values.valid_pixels == ROWS * COLS
    assert values.capped_cm == pytest.approx(10.0, abs=EPS)
    assert values.coverage == pytest.approx(1.0, abs=EPS)
    assert values.covered_median_cm == pytest.approx(10.0, abs=EPS)
    assert not values.seen_scored


def test_fixture_2_inf_render_half_the_grid():
    """Rendered inf in the left 20 columns: those pixels cost the full cap."""
    reference = np.full((ROWS, COLS), 2.0)
    rendered = np.full((ROWS, COLS), 2.1)
    rendered[:, :20] = np.inf
    valid = np.ones((ROWS, COLS), dtype=bool)
    values = view_values(rendered, reference, valid)
    # 600 pixels at 10 cm and 600 at the 50 cm cap: mean 30 cm.
    assert values.capped_cm == pytest.approx(30.0, abs=EPS)
    assert values.coverage == pytest.approx(0.5, abs=EPS)
    # The covered median sees only the finite half, all at 10 cm.
    assert values.covered_median_cm == pytest.approx(10.0, abs=EPS)


def test_fixture_3_error_beyond_the_cap():
    """A 1 m error caps at 0.5 m; the covered median stays uncapped at 1 m."""
    reference = np.full((ROWS, COLS), 3.0)
    rendered = np.full((ROWS, COLS), 4.0)
    valid = np.zeros((ROWS, COLS), dtype=bool)
    valid[:15, :] = True
    values = view_values(rendered, reference, valid)
    assert values.valid_pixels == 600
    assert values.capped_cm == pytest.approx(50.0, abs=EPS)
    assert values.coverage == pytest.approx(1.0, abs=EPS)
    assert values.covered_median_cm == pytest.approx(100.0, abs=EPS)


def test_fixture_4_too_few_valid_pixels():
    """40 valid pixels is under the minimum, so the view is not scored."""
    reference = np.full((ROWS, COLS), 3.0)
    rendered = np.full((ROWS, COLS), 4.0)
    valid = np.zeros((ROWS, COLS), dtype=bool)
    valid[0, :] = True
    values = view_values(rendered, reference, valid)
    assert not values.scored
    assert values.valid_pixels == 40
    assert values.capped_cm is None
    assert values.coverage is None
    assert values.covered_median_cm is None
    assert not values.seen_scored


def test_fixture_6_reduce_2x2():
    """A block keeps its surface when some samples are inf; all-inf stays inf."""
    # A (2, 4) render reduces to one row of two cells: the left block mixes a
    # surface with an inf sample, the right block is all inf.
    render = np.array(
        [
            [2.0, 2.2, np.inf, np.inf],
            [np.inf, 2.4, np.inf, np.inf],
        ]
    )
    out = reduce_2x2(render)
    assert out.shape == (1, 2)
    # Median of 2.0, 2.2, 2.4 with the inf ignored.
    assert out[0, 0] == pytest.approx(2.2, abs=EPS)
    assert np.isinf(out[0, 1])


def test_fixture_7_seen_variant():
    """Seen pixels drive the seen variant; too few seen pixels unscore it alone."""
    reference = np.full((ROWS, COLS), 2.0)
    rendered = np.full((ROWS, COLS), 2.1)
    rendered[:, :20] = np.inf
    valid = np.ones((ROWS, COLS), dtype=bool)

    seen = np.zeros((ROWS, COLS), dtype=bool)
    seen[:15, :] = True
    values = view_values(rendered, reference, valid, seen)
    assert values.scored
    assert values.seen_scored
    # The seen half is the same picture as the whole view: 30 cm, half covered.
    assert values.seen_share == pytest.approx(0.5, abs=EPS)
    assert values.capped_seen_cm == pytest.approx(30.0, abs=EPS)
    assert values.coverage_seen == pytest.approx(0.5, abs=EPS)
    assert values.covered_median_seen_cm == pytest.approx(10.0, abs=EPS)
    # Whole-view values are the same as fixture 2.
    assert values.capped_cm == pytest.approx(30.0, abs=EPS)
    assert values.coverage == pytest.approx(0.5, abs=EPS)
    assert values.covered_median_cm == pytest.approx(10.0, abs=EPS)

    # Only one row seen: 40 seen pixels is under the minimum, so the seen
    # variant is not scored but the whole view still is.
    seen_small = np.zeros((ROWS, COLS), dtype=bool)
    seen_small[0, :] = True
    values_small = view_values(rendered, reference, valid, seen_small)
    assert values_small.scored
    assert not values_small.seen_scored
    # The share is still reported: it says why the seen variant is missing.
    assert values_small.seen_share == pytest.approx(COLS / valid.sum(), abs=EPS)
    assert values_small.capped_seen_cm is None
    assert values_small.coverage_seen is None
    assert values_small.covered_median_seen_cm is None
    assert values_small.capped_cm == pytest.approx(30.0, abs=EPS)
    assert values_small.coverage == pytest.approx(0.5, abs=EPS)
    assert values_small.covered_median_cm == pytest.approx(10.0, abs=EPS)


def test_fixture_8_cloud_reference():
    """Cloud valid only where finite and above zero: the inf half is not scored."""
    cloud = np.full((ROWS, COLS), 2.0)
    cloud[:, :20] = np.inf
    valid = cloud_valid(cloud)
    assert valid.sum() == 600
    rendered = np.full((ROWS, COLS), 2.1)
    values = view_values(rendered, cloud, valid)
    assert values.valid_pixels == 600
    assert values.capped_cm == pytest.approx(10.0, abs=EPS)
    assert values.coverage == pytest.approx(1.0, abs=EPS)
    assert values.covered_median_cm == pytest.approx(10.0, abs=EPS)


def test_fixture_9_unseen_variant():
    """Unseen pixels drive the unseen variant; too few of them unscore it alone."""
    reference = np.full((ROWS, COLS), 2.0)
    rendered = np.full((ROWS, COLS), 2.1)
    rendered[:, :20] = np.inf
    valid = np.ones((ROWS, COLS), dtype=bool)

    # Seen in the left 20 columns only: the seen half is the unbuilt half, so
    # the unseen half is the built one.
    seen = np.zeros((ROWS, COLS), dtype=bool)
    seen[:, :20] = True
    values = view_values(rendered, reference, valid, seen)
    assert values.scored
    # The seen half is all unbuilt: the full cap, nothing covered, no median.
    assert values.seen_scored
    assert values.capped_seen_cm == pytest.approx(50.0, abs=EPS)
    assert values.coverage_seen == pytest.approx(0.0, abs=EPS)
    assert values.covered_median_seen_cm is None
    # The unseen half is all built and 10 cm off: 10 cm, fully covered.
    assert values.unseen_scored
    assert values.capped_unseen_cm == pytest.approx(10.0, abs=EPS)
    assert values.coverage_unseen == pytest.approx(1.0, abs=EPS)
    assert values.covered_median_unseen_cm == pytest.approx(10.0, abs=EPS)
    # Whole-view values are the same as fixture 2.
    assert values.capped_cm == pytest.approx(30.0, abs=EPS)
    assert values.coverage == pytest.approx(0.5, abs=EPS)
    assert values.covered_median_cm == pytest.approx(10.0, abs=EPS)

    # Seen everywhere but row 0: 40 unseen pixels is under the minimum, so the
    # unseen variant is not scored while the seen variant is.
    seen_almost = np.ones((ROWS, COLS), dtype=bool)
    seen_almost[0, :] = False
    values_almost = view_values(rendered, reference, valid, seen_almost)
    assert values_almost.scored
    assert values_almost.seen_scored
    assert not values_almost.unseen_scored
    assert values_almost.capped_unseen_cm is None
    assert values_almost.coverage_unseen is None
    assert values_almost.covered_median_unseen_cm is None

    # With no seen mask: neither variant is scored, and seen_share is null.
    values_none = view_values(rendered, reference, valid)
    assert values_none.scored
    assert not values_none.seen_scored
    assert not values_none.unseen_scored
    assert values_none.seen_share is None
    assert values_none.capped_unseen_cm is None
    assert values_none.coverage_unseen is None
    assert values_none.covered_median_unseen_cm is None


def test_reduce_2x2_shapes():
    """A (2H, 2W) render reduces to (H, W)."""
    render = np.arange(24, dtype=float).reshape(4, 6)
    out = reduce_2x2(render)
    assert out.shape == (2, 3)


def test_lidar_valid():
    """Sure confidence, finite depth above zero; everything else is invalid."""
    depth = np.array([[1.0, np.inf, 0.0, -1.0, 2.0]])
    confidence = np.array([[2, 2, 2, 2, 1]])
    valid = lidar_valid(depth, confidence)
    assert valid.tolist() == [[True, False, False, False, False]]


def test_laser_grid_block_threshold():
    """A cell is valid at 8 of 16 valid pixels, invalid at 7."""
    highres = np.zeros((4, 8))
    # First block (columns 0-3): eight valid values 1..8, median 4.5.
    highres[0, 0:4] = [1.0, 2.0, 3.0, 4.0]
    highres[1, 0:4] = [5.0, 6.0, 7.0, 8.0]
    # Second block (columns 4-7): seven valid values 1..7, median 4.0.
    highres[0, 4:7] = [1.0, 2.0, 3.0]
    highres[1, 4:8] = [4.0, 5.0, 6.0, 7.0]
    depth, valid = laser_grid(highres)
    assert depth.shape == (1, 2)
    assert valid.tolist() == [[True, False]]
    assert depth[0, 0] == pytest.approx(4.5, abs=EPS)
    assert depth[0, 1] == pytest.approx(4.0, abs=EPS)


def test_cloud_valid():
    """Finite and above zero; inf and non-positive are not measurements."""
    cloud = np.array([[1.0, np.inf, 0.0, -2.0, 3.0]])
    valid = cloud_valid(cloud)
    assert valid.tolist() == [[True, False, False, False, True]]


def test_min_valid_constant():
    """The registry constant matches the spec's threshold."""
    assert MIN_VALID == 500


def _shot(lidar, confidence, size, k=None, pose=None):
    """An ``InputShot`` with the same pose for image and LiDAR, handy defaults."""
    pose = np.eye(4) if pose is None else pose
    return InputShot(
        camera_to_world=pose,
        depth_to_world=pose,
        k=np.eye(3) if k is None else k,
        size=size,
        lidar=lidar,
        confidence=confidence,
    )


def test_scale_k_round_trip():
    """Scaling there and back gives the same matrix; each axis scales alone."""
    k = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    small = scale_k(k, (640, 480), (320, 240))
    # Halved along both axes: fx, cx halve with width; fy, cy with height.
    assert small[0, 0] == pytest.approx(300.0, abs=EPS)
    assert small[0, 2] == pytest.approx(160.0, abs=EPS)
    assert small[1, 1] == pytest.approx(300.0, abs=EPS)
    assert small[1, 2] == pytest.approx(120.0, abs=EPS)
    back = scale_k(small, (320, 240), (640, 480))
    assert np.allclose(back, k, atol=EPS)


def test_lidar_at_pixel_centres_and_midpoint():
    """A 2x2 LiDAR map of 1, 2, 3, 4: centres give their pixel, the middle 2.5."""
    lidar = np.array([[1.0, 2.0], [3.0, 4.0]])
    confidence = np.full((2, 2), 2)
    shot = _shot(lidar, confidence, size=(2, 2))
    # At each pixel centre (half-integers) the blend gives that pixel's value.
    for ((px, py), want) in (
        ((0.5, 0.5), 1.0),
        ((1.5, 0.5), 2.0),
        ((0.5, 1.5), 3.0),
        ((1.5, 1.5), 4.0),
    ):
        got = lidar_at(shot, np.array([[px, py]]))
        assert got[0] == pytest.approx(want, abs=EPS)
    # Midway between all four centres: the mean of the four values.
    got = lidar_at(shot, np.array([[1.0, 1.0]]))
    assert got[0] == pytest.approx(2.5, abs=EPS)


def test_lidar_at_not_sure_or_outside_is_nan():
    """One of the four not sure, or the footprint outside the map: NaN."""
    lidar = np.array([[1.0, 2.0], [3.0, 4.0]])
    # The middle point's footprint covers all four, one of which is not sure.
    confidence = np.array([[2, 1], [2, 2]])
    shot = _shot(lidar, confidence, size=(2, 2))
    assert np.isnan(lidar_at(shot, np.array([[1.0, 1.0]]))[0])
    # A point whose footprint leaves the map has no LiDAR either.
    allsure = _shot(lidar, np.full((2, 2), 2), size=(2, 2))
    assert np.isnan(lidar_at(allsure, np.array([[-1.0, 0.5]]))[0])
    assert np.isnan(lidar_at(allsure, np.array([[2.5, 0.5]]))[0])


def test_seen_mask_same_pose_same_lidar():
    """One input at the view's pose with LiDAR equal to the reference: all seen."""
    rows, cols = 4, 6
    reference = np.full((rows, cols), 2.0)
    valid = np.ones((rows, cols), dtype=bool)
    k = np.array([[100.0, 0.0, cols / 2], [0.0, 100.0, rows / 2], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    shot = _shot(reference.copy(), np.full((rows, cols), 2), size=(cols, rows), k=k, pose=pose)
    seen = seen_mask(reference, valid, k, pose, [shot])
    # The round trip through the same intrinsics and pose is exact, and the
    # LiDAR agrees to 0 m, so every valid pixel is seen.
    assert seen.sum() == rows * cols
    # An invalid pixel has no point to test and is never seen.
    valid[0, 0] = False
    seen2 = seen_mask(reference, valid, k, pose, [shot])
    assert not seen2[0, 0]
    assert seen2.sum() == rows * cols - 1


def test_seen_mask_lidar_off():
    """LiDAR 0.06 m off everywhere is beyond SEEN_WITHIN: nothing is seen."""
    assert SEEN_WITHIN == 0.05
    rows, cols = 4, 6
    reference = np.full((rows, cols), 2.0)
    valid = np.ones((rows, cols), dtype=bool)
    k = np.array([[100.0, 0.0, cols / 2], [0.0, 100.0, rows / 2], [0.0, 0.0, 1.0]])
    pose = np.eye(4)
    shot = _shot(
        reference + 0.06, np.full((rows, cols), 2), size=(cols, rows), k=k, pose=pose
    )
    seen = seen_mask(reference, valid, k, pose, [shot])
    assert not seen.any()


def test_seen_mask_point_behind_input():
    """A point behind the input is not seen by it."""
    rows, cols = 4, 6
    reference = np.full((rows, cols), 2.0)
    valid = np.ones((rows, cols), dtype=bool)
    k = np.array([[100.0, 0.0, cols / 2], [0.0, 100.0, rows / 2], [0.0, 0.0, 1.0]])
    # The input looks the opposite way (180 degrees about y), so the view's
    # points at z = -2 land at the input's z = +2: behind it.
    flip = np.eye(4)
    flip[0, 0] = -1.0
    flip[2, 2] = -1.0
    shot = _shot(
        reference.copy(), np.full((rows, cols), 2), size=(cols, rows), k=k, pose=flip
    )
    seen = seen_mask(reference, valid, k, np.eye(4), [shot])
    assert not seen.any()


def test_grid_camera_scales_k_and_composes_pose():
    """The intrinsics scale to the render size; the run transform composes first."""
    view = SimpleNamespace(
        k=np.array([[600.0, 0.0, 960.0], [0.0, 660.0, 720.0], [0.0, 0.0, 1.0]]),
        size=(1920, 1440),
        camera_to_world=np.eye(4),
    )
    # A pure translation of the scan into run space: (1, 2, 3) metres.
    scan_to_run = np.eye(4)
    scan_to_run[0, 3] = 1.0
    scan_to_run[1, 3] = 2.0
    scan_to_run[2, 3] = 3.0
    camera = grid_camera("grid-0", view, scan_to_run, (240, 180))
    assert camera["name"] == "grid-0"
    # Twice the grid each way: the render is 480x360, and fx to cy are pixels
    # at that size -- 600 * 480/1920 = 150 and 660 * 360/1440 = 165, with the
    # centres scaling by the same ratios.
    assert camera["width"] == 480
    assert camera["height"] == 360
    assert camera["fx"] == pytest.approx(150.0, abs=EPS)
    assert camera["fy"] == pytest.approx(165.0, abs=EPS)
    assert camera["cx"] == pytest.approx(240.0, abs=EPS)
    assert camera["cy"] == pytest.approx(180.0, abs=EPS)
    # The identity view pose through the translation is the translation
    # itself, written out as plain nested lists.
    assert camera["camera_to_world"] == [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_grid_camera_composes_the_run_transform_in_front():
    """A rotated view pose pins which order composes: scan_to_run in front."""
    view = SimpleNamespace(
        k=np.eye(3),
        size=(80, 60),
        # A 90-degree rotation about z.
        camera_to_world=np.array(
            [
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
    scan_to_run = np.eye(4)
    scan_to_run[0, 3] = 1.0
    scan_to_run[1, 3] = 2.0
    scan_to_run[2, 3] = 3.0
    camera = grid_camera("grid-1", view, scan_to_run, (40, 30))
    # scan_to_run @ view.camera_to_world: the rotation's columns carry the
    # translation, which stays at (1, 2, 3) in the run's axes. The other order
    # would rotate the translation into (-2, 1, 3) instead, so which order
    # composes is what this pins.
    assert camera["camera_to_world"] == [
        [0.0, -1.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 2.0],
        [0.0, 0.0, 1.0, 3.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def test_view_rows_round_trip_with_one_input_fully_seen():
    """Fixture 1 through the full path: a 10 cm render, every pixel seen."""
    reference = np.full((ROWS, COLS), 2.0)
    valid = np.ones((ROWS, COLS), dtype=bool)
    rendered = np.full((2 * ROWS, 2 * COLS), 2.1)
    # The shot's camera is the view's grid camera: the intrinsics scaled to the
    # grid and the identity pose, so every valid pixel projects back to itself
    # and the LiDAR, equal to the reference, sees it all.
    k_view = np.array([[200.0, 0.0, 40.0], [0.0, 200.0, 30.0], [0.0, 0.0, 1.0]])
    k_grid = scale_k(k_view, (80, 60), (COLS, ROWS))
    shot = _shot(
        reference.copy(),
        np.full((ROWS, COLS), 2),
        size=(COLS, ROWS),
        k=k_grid,
        pose=np.eye(4),
    )
    values = view_rows(rendered, reference, valid, k_grid, np.eye(4), [shot])
    assert values.scored
    assert values.valid_pixels == ROWS * COLS
    assert values.capped_cm == pytest.approx(10.0, abs=EPS)
    assert values.coverage == pytest.approx(1.0, abs=EPS)
    assert values.covered_median_cm == pytest.approx(10.0, abs=EPS)
    assert values.seen_scored
    assert values.seen_share == pytest.approx(1.0, abs=EPS)
    assert values.capped_seen_cm == pytest.approx(10.0, abs=EPS)
    assert values.coverage_seen == pytest.approx(1.0, abs=EPS)
    assert values.covered_median_seen_cm == pytest.approx(10.0, abs=EPS)


def test_view_rows_refuses_a_render_at_the_wrong_size():
    """A render that is not twice the grid is an error, not a silent reduce."""
    reference = np.full((ROWS, COLS), 2.0)
    valid = np.ones((ROWS, COLS), dtype=bool)
    rendered = np.full((ROWS, COLS), 2.1)  # one grid, not two
    with pytest.raises(ValueError, match="twice the grid"):
        view_rows(rendered, reference, valid, np.eye(3), np.eye(4), [])


def test_view_rows_with_no_inputs_reports_the_seen_variant_unscored():
    """No input shot: the whole view is scored, the seen variant is not."""
    reference = np.full((ROWS, COLS), 2.0)
    valid = np.ones((ROWS, COLS), dtype=bool)
    rendered = np.full((2 * ROWS, 2 * COLS), 2.1)
    values = view_rows(rendered, reference, valid, np.eye(3), np.eye(4), [])
    assert values.scored
    assert values.capped_cm == pytest.approx(10.0, abs=EPS)
    assert not values.seen_scored
    assert values.seen_share is None


def _row(venue, view, capped, *, run="scan", reference="lidar", scored=True):
    """One view's row as it comes back from a run's views.

    The other columns are carried through with the same number because these tests
    read only ``capped_cm``; what matters here is the shape a venue score reads.
    """
    return {
        "venue": venue,
        "input": run,
        "view": view,
        "reference": reference,
        "scored": scored,
        "capped_cm": capped if scored else None,
        "coverage": 1.0 if scored else None,
        "covered_median_cm": capped if scored else None,
        "capped_seen_cm": capped if scored else None,
        "coverage_seen": 1.0 if scored else None,
        "covered_median_seen_cm": capped if scored else None,
    }


def _fixture_5():
    """Spec fixture 5: venue A over views of 10 and 30, venue B one view of 40.

    Both arms hold the same views -- a comparison is only ever over the same
    reference views -- so the after arm's two views of A average to its score of
    15, and B's single view is 30.
    """
    before = [
        _row("A", "v1", 10.0),
        _row("A", "v2", 30.0),
        _row("B", "v1", 40.0),
    ]
    after = [
        _row("A", "v1", 15.0),
        _row("A", "v2", 15.0),
        _row("B", "v1", 30.0),
    ]
    return before, after


def test_fixture_5_venue_scores():
    """A venue's score is the mean of its views: A 20 and B 40 before, 15 and 30 after."""
    before, after = _fixture_5()
    assert venue_scores(before, "lidar", "capped_cm") == {"A": 20.0, "B": 40.0}
    assert venue_scores(after, "lidar", "capped_cm") == {"A": 15.0, "B": 30.0}


@pytest.mark.parametrize("seed", [0, 1, 7, 12345])
def test_fixture_5_difference_and_interval(seed):
    """Differences -5 and -10, mean -7.5, and the interval inside [-10, -5] at any seed."""
    before, after = _fixture_5()
    result = compare(before, after, "lidar", "capped_cm", seed)
    assert result.mean_difference == pytest.approx(-7.5, abs=EPS)
    assert result.venues == 2
    assert result.venues_without == []
    # Every resample is a mean of {-5, -10}, so no resampled mean can leave that
    # range, whatever the seed draws.
    assert result.low >= -10.0 - EPS
    assert result.high <= -5.0 + EPS
    assert result.low is not None and result.high is not None


def test_comparison_same_seed_gives_the_same_interval():
    """The bootstrap is seeded: the same seed gives the same numbers twice."""
    before, after = _fixture_5()
    first = compare(before, after, "lidar", "capped_cm", 3)
    second = compare(before, after, "lidar", "capped_cm", 3)
    assert first == second


def test_comparison_one_sided_is_the_80th_percentile():
    """A one-sided comparison reports one bound, the 80th percentile, and no lower end."""
    before, after = _fixture_5()
    result = compare(before, after, "lidar", "capped_cm", 3, one_sided=True)
    assert result.one_sided
    assert result.low is None
    assert result.high >= -10.0 - EPS
    assert result.high <= -5.0 + EPS


def test_venue_with_no_scored_view_is_reported_not_dropped():
    """A venue every view of which is unscored stays visible with no score."""
    before = [_row("A", "v1", 10.0), _row("B", "v1", 40.0, scored=False)]
    after = [_row("A", "v1", 5.0), _row("B", "v1", 40.0, scored=False)]
    result = compare(before, after, "lidar", "capped_cm", 0)
    assert result.venues == 1
    assert result.venues_without == ["B"]
    assert result.mean_difference == pytest.approx(-5.0, abs=EPS)
    assert venue_scores(before, "lidar", "capped_cm")["B"] is None


def test_comparison_refuses_a_venue_in_one_arm_only():
    """A venue missing from one arm is an error, not a smaller comparison."""
    before, after = _fixture_5()
    with pytest.raises(ValueError, match="not the same venues") as caught:
        compare(before, after[:2], "lidar", "capped_cm", 0)
    assert "B" in str(caught.value)


def test_comparison_refuses_a_view_in_one_arm_only():
    """A view missing from one arm is an error: the arms are not the same views."""
    before = [_row("A", "v1", 10.0), _row("A", "v2", 30.0)]
    after = [_row("A", "v1", 15.0)]
    with pytest.raises(ValueError, match="not the same reference views") as caught:
        compare(before, after, "lidar", "capped_cm", 0)
    assert "v2" in str(caught.value)


def test_comparison_refuses_a_view_scored_in_one_arm_only():
    """The same views scored differently are an error, not a view left out."""
    before = [_row("A", "v1", 10.0), _row("A", "v2", 30.0)]
    after = [_row("A", "v1", 15.0), _row("A", "v2", 30.0, scored=False)]
    with pytest.raises(ValueError, match="do not score the same views") as caught:
        compare(before, after, "lidar", "capped_cm", 0)
    assert "v2" in str(caught.value)


def test_comparison_refuses_a_reference_none_of_the_rows_carry():
    """Asking for a reference the rows do not hold is an error, not an empty result."""
    before, after = _fixture_5()
    with pytest.raises(ValueError, match="carries the reference"):
        compare(before, after, "laser", "capped_cm", 0)


def test_comparison_refuses_a_venue_score_built_from_nothing():
    """A column that is not one of the score's cannot be asked for."""
    before, after = _fixture_5()
    with pytest.raises(ValueError, match="unknown value"):
        venue_scores(before, "lidar", "capped_mm")


def test_bootstrap_size():
    """Ten thousand resamples over venues, so the percentiles stop moving with the seed."""
    assert B == 10000


def test_seen_venue_score_skips_views_whose_seen_variant_is_unscored():
    # Two scored views of one venue; the second had too few seen pixels, so its seen values are None. The seen score
    # is the first view's alone, the whole-view score both views' mean.
    rows = [
        {"venue": "a", "reference": "lidar", "scored": True, "seen_scored": True, "capped_cm": 10.0, "capped_seen_cm": 4.0},
        {"venue": "a", "reference": "lidar", "scored": True, "seen_scored": False, "capped_cm": 30.0, "capped_seen_cm": None},
    ]
    assert venue_scores(rows, "lidar", "capped_seen_cm") == {"a": 4.0}
    assert venue_scores(rows, "lidar", "capped_cm") == {"a": 20.0}


def _folder_row(venue: str, view: str, capped: float, seen: float | None) -> dict:
    return {"run": f"run-{venue}", "capture": venue, "venue": venue, "input": "in", "source": "arkitscenes",
            "condition": "depth", "view": view, "reference": "lidar", "note": None, "scored": True,
            "valid_pixels": 1000, "capped_cm": capped, "coverage": 1.0, "covered_median_cm": capped,
            "seen_scored": seen is not None, "seen_share": 0.5 if seen is not None else 0.1,
            "capped_seen_cm": seen, "coverage_seen": 1.0 if seen is not None else None,
            "covered_median_seen_cm": seen}


def _folder(path, rows):
    import json

    path.mkdir()
    (path / "views.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_compare_folders_by_hand(tmp_path):
    import json

    from aomma.scoring.score2 import compare_folders

    # Before: venue a 10 and 30 (20), b 40. After: a 15 and 15 (15), b 30. Differences -5 and -10, mean -7.5.
    # Seen: a's second view unscored in both, so a is 4 -> 2 (-2); b 8 -> 6 (-2); mean -2.
    before = _folder(tmp_path / "before", [_folder_row("a", "v1", 10, 4), _folder_row("a", "v2", 30, None),
                                           _folder_row("b", "v1", 40, 8), _folder_row("b", "v2", 40, 8)])
    after = _folder(tmp_path / "after", [_folder_row("a", "v1", 15, 2), _folder_row("a", "v2", 15, None),
                                         _folder_row("b", "v1", 30, 6), _folder_row("b", "v2", 30, 6)])
    found = {c.value: c for c in compare_folders(before, after, seed=1)}
    assert found["capped_cm"].mean_difference == pytest.approx(-7.5)
    assert -10 <= found["capped_cm"].low <= found["capped_cm"].high <= -5
    assert found["capped_seen_cm"].mean_difference == pytest.approx(-2.0)
    written = json.loads((after / "compare2.json").read_text())
    assert written["seed"] == 1 and len(written["comparisons"]) == 2


def test_compare_folders_refuses_a_view_in_one_folder_only(tmp_path):
    from aomma.scoring.score2 import compare_folders

    before = _folder(tmp_path / "before", [_folder_row("a", "v1", 10, 4), _folder_row("a", "v2", 30, 5)])
    after = _folder(tmp_path / "after", [_folder_row("a", "v1", 15, 2)])
    with pytest.raises(ValueError, match="reference views"):
        compare_folders(before, after, seed=1)


def test_compare_folders_a_folder_with_itself_is_zero(tmp_path):
    from aomma.scoring.score2 import compare_folders, describe_comparisons

    folder = _folder(tmp_path / "f", [_folder_row("a", "v1", 10, 4), _folder_row("b", "v1", 40, None), _folder_row("b", "v2", 20, 3)])
    found = compare_folders(folder, folder, seed=1)
    assert all(c.mean_difference == 0 and c.low == 0 and c.high == 0 for c in found)
    assert "lidar.capped_seen_cm" in describe_comparisons(found)


def test_e2e_compare2_command(tmp_path, monkeypatch, capsys):
    import sys

    from aomma import cli

    folder = _folder(tmp_path / "f", [_folder_row("a", "v1", 10, 4), _folder_row("b", "v1", 40, 8)])
    monkeypatch.setattr(sys, "argv", ["aomma", "e2e-compare2", str(folder), str(folder)])
    cli.main()
    assert (folder / "compare2.json").exists()
    assert "lidar.capped_cm: +0.00" in capsys.readouterr().out


def test_venue_median_skips_a_scored_view_where_nothing_was_drawn():
    rows = [
        {"venue": "a", "reference": "lidar", "scored": True, "seen_scored": False, "covered_median_cm": 6.0},
        {"venue": "a", "reference": "lidar", "scored": True, "seen_scored": False, "covered_median_cm": None},
    ]
    assert venue_scores(rows, "lidar", "covered_median_cm") == {"a": 6.0}
