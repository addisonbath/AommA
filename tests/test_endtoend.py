"""The fixtures of specs/score.md, which every implementation of the score must give exactly."""

import numpy as np
import pytest

from aomma.scoring import endtoend as e

SHAPE = (30, 40)  # 40 across, 30 down


def test_fixture_1_off_by_ten_centimetres():
    s = e.score_view(np.full(SHAPE, 2.1), np.full(SHAPE, 2.0), np.ones(SHAPE, bool))
    assert s.scored and s.capped_cm == pytest.approx(10) and s.coverage == 1 and s.covered_median_cm == pytest.approx(10)


def test_fixture_2_half_missing():
    rendered = np.full(SHAPE, 2.1)
    rendered[:, :20] = np.inf
    s = e.score_view(rendered, np.full(SHAPE, 2.0), np.ones(SHAPE, bool))
    assert s.capped_cm == pytest.approx(30) and s.coverage == 0.5 and s.covered_median_cm == pytest.approx(10)


def test_fixture_3_validity_and_the_cap():
    valid = np.zeros(SHAPE, bool)
    valid[:15] = True
    s = e.score_view(np.full(SHAPE, 4.0), np.full(SHAPE, 3.0), valid)
    assert s.valid_pixels == 600 and s.capped_cm == pytest.approx(50) and s.coverage == 1
    assert s.covered_median_cm == pytest.approx(100)


def test_fixture_4_too_few_valid_pixels():
    valid = np.zeros(SHAPE, bool)
    valid[0] = True
    s = e.score_view(np.full(SHAPE, 4.0), np.full(SHAPE, 3.0), valid)
    assert not s.scored and s.valid_pixels == 40 and s.capped_cm is None


def test_fixture_5_venues_and_the_interval():
    view = lambda cm: e.ViewScore(True, 1000, capped_cm=cm)  # noqa: E731
    before = {"A": e.venue_score([view(10), view(30)]), "B": e.venue_score([view(40)])}
    assert before == {"A": 20, "B": 40}
    assert e.venue_score([e.ViewScore(False, 10)]) is None
    for seed in (0, 1, 2):
        c = e.compare(before, {"A": 15, "B": 30}, seed=seed)
        assert c.venues == 2 and c.mean_difference_cm == pytest.approx(-7.5)
        assert -10 <= c.low_cm <= c.high_cm <= -5
    with pytest.raises(ValueError):
        e.compare(before, {"A": 15}, seed=0)


def test_fixture_7_the_seen_variant():
    rendered = np.full(SHAPE, 2.1)
    rendered[:, :20] = np.inf
    seen = np.zeros(SHAPE, bool)
    seen[:15] = True
    s = e.score_view(rendered, np.full(SHAPE, 2.0), np.ones(SHAPE, bool), seen)
    assert s.capped_seen_cm == pytest.approx(30) and s.coverage_seen == 0.5 and s.seen_share == 0.5
    seen[:] = False
    seen[0] = True
    s = e.score_view(rendered, np.full(SHAPE, 2.0), np.ones(SHAPE, bool), seen)
    assert s.capped_seen_cm is None and s.capped_cm == pytest.approx(30) and s.seen_share == pytest.approx(40 / 1200)
    assert e.venue_score([s], "capped_seen_cm") is None


def test_fixture_8_the_cloud_is_valid_where_a_laser_point_landed():
    cloud = np.full(SHAPE, 2.0)
    cloud[:, :20] = np.inf
    reference, valid = e.cloud_grid(cloud)
    s = e.score_view(np.full(SHAPE, 2.1), reference, valid)
    assert s.valid_pixels == 600 and s.capped_cm == pytest.approx(10) and s.coverage == 1
    assert s.covered_median_cm == pytest.approx(10)


def test_filtered_references_never_match_an_acceptance_score():
    import json

    accept_on = json.load(open("config/protocol.json"))["accept_on"]
    assert not any(score.split(".")[0] in (e.FILTERED_LIDAR, e.FILTERED_CLOUD) for score in accept_on)


def test_fixture_6_the_two_by_two_reduction():
    render = np.array([[2.0, 2.2, np.inf, np.inf], [np.inf, 2.4, np.inf, np.inf]])
    assert np.allclose(e.reduce_render(render), [[2.2, np.inf]])


def test_the_laser_grid_takes_block_medians_where_half_the_block_is_valid():
    highres = np.zeros((8, 8))
    highres[:4, :4] = 2.0
    highres[:2, 4:] = 3.0  # half of the second block: kept
    highres[4, 0] = 1.0  # one of sixteen: not
    depth, valid = e.laser_grid(highres)
    assert valid.tolist() == [[True, True], [False, False]] and depth[0].tolist() == [2.0, 3.0]


def _row(venue, view, cm, seen_cm=None, reference="lidar", inp="1.0", run="r"):
    return {"run": run, "venue": venue, "input": inp, "condition": "photo", "view": view, "reference": reference,
            "source": "arkitscenes", "scored": True, "valid_pixels": 1000, "capped_cm": cm, "capped_seen_cm": seen_cm}


def test_two_arms_pair_by_venue_input_and_view_as_fixture_5():
    before = [_row("A", "v1", 10, run="b1"), _row("A", "v2", 30, run="b1"), _row("B", "v1", 40, run="b2")]
    after = [_row("A", "v1", 15, run="a1"), _row("A", "v2", 15, run="a1"), _row("B", "v1", 30, run="a2")]
    result = e.compare_rows(before, after, seed=0, resamples=500)
    whole = result["arkitscenes/lidar.capped_cm"]
    assert whole["venues"] == 2 and whole["mean_difference_cm"] == pytest.approx(-7.5)
    assert whole["before_cm"] == pytest.approx(30) and whole["after_cm"] == pytest.approx(22.5)
    assert -10 <= whole["low_cm"] <= whole["high_cm"] <= -5
    # Differences of -5 and -10: venue means fall in {-5, -7.5, -10}, a spread of at most 2.5 cm.
    assert 0 < whole["mde_cm"] <= e.MDE_FACTOR * 2.5
    assert result["arkitscenes/lidar.capped_seen_cm"]["venues_without_score"] == ["A", "B"]


def test_two_arms_that_differ_in_views_or_inputs_are_refused():
    before = [_row("A", "v1", 10), _row("B", "v1", 40)]
    with pytest.raises(ValueError, match="differ"):
        e.compare_rows(before, [_row("A", "v1", 10)], seed=0)
    with pytest.raises(ValueError, match="differ"):
        e.compare_rows(before, [_row("A", "v1", 10, inp="2.0"), _row("B", "v1", 40)], seed=0)
    with pytest.raises(ValueError, match="seen-scored"):
        e.compare_rows(before, [_row("A", "v1", 10, seen_cm=5), _row("B", "v1", 40)], seed=0)
    with pytest.raises(ValueError, match="score it again"):
        e.compare_rows([{"run": "old", "venue": "A"}], [], seed=0)


def test_two_ladder_columns_pair_across_conditions_by_input_and_view():
    # Input 1.0 has two views: photo 10 and 30 cm, depth 6 and 20; seen only on v1 in both (8 and 4). Input 2.0 one view.
    photo = [_row("A", "v1", 10, seen_cm=8), _row("A", "v2", 30), _row("A", "v1", 50, inp="2.0")]
    depth = [{**r, "condition": "depth"} for r in
             (_row("A", "v1", 6, seen_cm=4), _row("A", "v2", 20), _row("A", "v1", 40, inp="2.0"))]
    with pytest.raises(ValueError, match="differ"):  # e2e-compare's pairing keeps the condition
        e.compare_rows(photo, depth, seed=0)
    # Asked for, the comparison pairs them by input and view alone and says which conditions it crossed.
    crossed = e.compare_rows(photo, depth, seed=0, resamples=200, conditions_differ=True)
    assert crossed["rows"] == 3 and crossed["conditions"] == {"before": ["photo"], "after": ["depth"]}
    assert crossed["arkitscenes/lidar.capped_cm"]["mean_difference_cm"] == pytest.approx((6 + 20 + 40) / 3 - (10 + 30 + 50) / 3)
    first, second = e.pair_rows(photo, depth)
    assert (first.input, first.rows, first.a_cm, first.b_cm) == ("1.0", 2, 20, 13)
    assert (first.seen_rows, first.a_seen_cm, first.b_seen_cm) == (1, 8, 4)
    assert (second.input, second.a_cm, second.b_cm, second.seen_rows, second.a_seen_cm) == ("2.0", 50, 40, 0, None)
    by_view = e.pair_rows(photo, depth, by_view=True)
    assert [(g.input, g.view, g.a_cm, g.b_cm) for g in by_view] == [("1.0", "v1", 10, 6), ("1.0", "v2", 30, 20),
                                                                     ("2.0", "v1", 50, 40)]
    assert "1.0" in e.describe_pairs("photo", "depth", by_view)


def test_ladder_columns_that_do_not_pair_are_refused():
    photo = [_row("A", "v1", 10), _row("B", "v1", 40)]
    with pytest.raises(ValueError, match="differ"):
        e.pair_rows(photo, [_row("A", "v1", 10)])
    with pytest.raises(ValueError, match="seen-scored"):
        e.pair_rows(photo, [_row("A", "v1", 10, seen_cm=5), _row("B", "v1", 40)])


def test_score_folders_are_read_back_for_compare_and_pair(tmp_path):
    import json
    for name, rows in (("a", [_row("A", "v1", 10, seen_cm=8)]), ("b", [_row("A", "v1", 6, seen_cm=4)])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "views.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert e.compare_scores(tmp_path / "a", tmp_path / "b", seed=0)["rows"] == 1
    assert e.pair_rows(e.read_rows(tmp_path / "a"), e.read_rows(tmp_path / "b"))[0].b_seen_cm == 4


def test_a_dropped_input_leaves_both_arms_and_the_rest_still_pair(tmp_path):
    import json
    before = [_row("A", "v1", 10, inp="1.0"), _row("A", "v1", 20, inp="2.0"), _row("B", "v1", 40)]
    after = [_row("A", "v1", 12, inp="1.0"), _row("A", "v1", 50, inp="2.0")]  # input 2.0 of A broke; B not built
    for name, rows in (("a", before), ("b", after + [_row("B", "v1", 30)])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "views.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    full = e.compare_scores(tmp_path / "a", tmp_path / "b", seed=0)
    without = e.compare_scores(tmp_path / "a", tmp_path / "b", seed=0, drop=["A:2.0"])
    assert full["rows"] == 3 and "dropped" not in full
    assert without["rows"] == 2 and without["dropped"] == ["A:2.0"]
    # A: 10 -> 12 alone (+2); B: 40 -> 30 (-10); mean -4.
    assert without["arkitscenes/lidar.capped_cm"]["mean_difference_cm"] == pytest.approx(-4)
    assert "without 1 inputs" in e.describe_comparison(without)
    with pytest.raises(ValueError, match="no rows for"):
        e.compare_scores(tmp_path / "a", tmp_path / "b", seed=0, drop=["A:9.9"])


def test_fixture_9_the_unseen_variant():
    rendered = np.full(SHAPE, 2.1)
    rendered[:, :20] = np.inf
    seen = np.zeros(SHAPE, bool)
    seen[:, :20] = True
    s = e.score_view(rendered, np.full(SHAPE, 2.0), np.ones(SHAPE, bool), seen)
    assert s.capped_seen_cm == pytest.approx(50) and s.coverage_seen == 0 and s.covered_median_seen_cm is None
    assert s.capped_unseen_cm == pytest.approx(10) and s.coverage_unseen == 1
    assert s.covered_median_unseen_cm == pytest.approx(10)
    seen[:] = True
    seen[0] = False
    s = e.score_view(rendered, np.full(SHAPE, 2.0), np.ones(SHAPE, bool), seen)
    assert s.capped_unseen_cm is None and s.capped_seen_cm is not None
    assert e.venue_score([s], "capped_unseen_cm") is None
    s = e.score_view(rendered, np.full(SHAPE, 2.0), np.ones(SHAPE, bool))
    assert s.capped_seen_cm is None and s.capped_unseen_cm is None


def test_fixture_10_built_at_the_cap():
    reference = np.full(SHAPE, 2.0)
    for off in (2.6, 2.5):  # 60 cm off, and exactly the cap
        rendered = np.full(SHAPE, 2.1)
        rendered[:, :20] = np.inf
        rendered[:6, 20:] = off
        s = e.score_view(rendered, reference, np.ones(SHAPE, bool))
        assert s.capped_cm == pytest.approx(34) and s.coverage == 0.5 and s.built_at_cap == pytest.approx(0.1)
        rest = 480 * 10 / 1200
        assert 50 * (1 - s.coverage) + 50 * s.built_at_cap + rest == pytest.approx(s.capped_cm)
    valid = np.zeros(SHAPE, bool)
    valid[:15] = True
    assert e.score_view(np.full(SHAPE, 4.0), np.full(SHAPE, 3.0), valid).built_at_cap == 1
    assert e.score_view(np.full(SHAPE, 2.1), reference, np.ones(SHAPE, bool)).built_at_cap == 0
    seen = np.zeros(SHAPE, bool)
    seen[:15] = True  # 600 pixels: the 120 at the cap among them
    s = e.score_view(rendered, reference, np.ones(SHAPE, bool), seen)
    assert s.built_at_cap_seen == pytest.approx(0.2) and s.built_at_cap_unseen == pytest.approx(0)


def _dense_folder(tmp_path, name, run_dir=None, condition="dense"):
    """A score folder of one per-venue (dense) run named as the baseline's, scored from `run_dir` (None: an old
    folder whose rows do not name it)."""
    import json
    row = {**_row("A", "v1", 10), "input": None, "condition": condition, "run": "20261214-venue-A-dense"}
    if run_dir is not None:
        row["run_dir"] = str(run_dir)
    (tmp_path / name).mkdir()
    (tmp_path / name / "views.jsonl").write_text(json.dumps(row) + "\n")
    return tmp_path / name


def test_twin_form_and_objects_read_each_arms_runs_where_they_were_scored(tmp_path, monkeypatch):
    from aomma.scoring import form, objects

    # Both arms are copies outside runs/ that keep the baseline's run name; the baseline is in runs/ too.
    control, assoc = (tmp_path / "arms" / arm / "20261214-venue-A-dense" for arm in ("control", "assoc"))
    for run in (control, assoc, tmp_path / "runs" / "20261214-venue-A-dense"):
        run.mkdir(parents=True)
    read: dict[str, list] = {"form": [], "objects": []}
    monkeypatch.setattr(form, "check_run", lambda run: read["form"].append(run) or form.Form(True))
    monkeypatch.setattr(objects, "score_run", lambda run: read["objects"].append(run) or None)
    monkeypatch.chdir(tmp_path)
    before = _dense_folder(tmp_path, "a", control.relative_to(tmp_path))
    after = _dense_folder(tmp_path, "b", assoc.relative_to(tmp_path), condition="dense+assoc")
    result = e.compare_scores(before, after, seed=0, conditions_differ=True)
    assert [p.parent.name for p in read["form"]] == ["control", "assoc"]
    assert [p.parent.name for p in read["objects"]] == ["control", "assoc"]
    assert "runs_unread" not in result and result["form"]["after"]["checked"] == 1
    assert "conditions: dense -> dense+assoc" in e.describe_comparison(result)


def test_runs_that_cannot_be_found_as_scored_are_not_guessed_from_runs(tmp_path, monkeypatch):
    from aomma.scoring import form

    monkeypatch.setattr(form, "check_run", lambda run: pytest.fail(f"read {run}"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs" / "20261214-venue-A-dense").mkdir(parents=True)
    old = e.compare_scores(_dense_folder(tmp_path, "a"), _dense_folder(tmp_path, "b"), seed=0)
    assert "form" not in old and "score it again" in old["runs_unread"]
    assert "twin form and objects not compared" in e.describe_comparison(old)
    gone = e.compare_scores(_dense_folder(tmp_path, "c", "lab/elsewhere/run"), _dense_folder(tmp_path, "d", "x"), seed=0)
    assert "not on this machine" in gone["runs_unread"]
