"""`aomma judge-scene` (PLAN-multi-shot.md step 4): scene boxes judged by gate 4's matching, beside the shots' own."""

from aomma.judges.judgescene import judge


def box(x, size=(1.0, 0.8, 0.5), heading=0.0):
    return {"centre": [x, size[1] / 2, 0.0], "size": list(size), "heading_deg": heading}


def ref(item_id, x=0.0, kind="large", **extra):
    return {"id": item_id, "class": kind, "description": item_id, **box(x)} | extra


def sighting(shot, item, alone, run_box):
    return {"shot": shot, "item": item, "class": "large", "points": 100, "on": "floor", "alone": alone, "run_box": run_box}


def scene_item(item_id, sightings, scene_box):
    shots = {s["shot"] for s in sightings}
    return {"id": item_id, "shots": len(shots), "one_view": len(shots) == 1, "points": 200, "sightings": sightings,
            "box": scene_box, "reports": []}


def shot_row(run_item, pixels=100, share=1.0, **extra):
    return {"class": "large", "pixels": pixels, "run_item": run_item, "share": share, **extra}


def run(scene_items, shot_results, refs, by_eye=None):
    scene = {"scan": "S", "shots": {s: f"runs/{s}" for s in shot_results}, "left_out": {}, "items": scene_items}
    return judge(scene, {s: {"items": rows} for s, rows in shot_results.items()}, refs, by_eye or {})


def test_an_item_two_shots_see_is_judged_on_the_scene_box_beside_each_alone_and_gate4_box():
    item = scene_item("desk", [sighting("A", "desk", box(0.20), box(0.40)), sighting("B", "table", box(-0.10), box(0.05))], box(0.02))
    r = run([item], {"A": {"desk": shot_row("desk")}, "B": {"desk": shot_row("table")}}, [ref("desk")])
    row = r["items"]["desk"]
    assert row["status"] == "compared" and row["scene_item"] == "desk" and row["shots"] == 2
    assert row["scene"]["plan_m"] == 0.02
    assert row["alone_summary"]["plan_m"] == {"best": 0.1, "median": 0.15}
    assert row["vs_alone"]["plan_m"] == {"best": -0.08, "median": -0.13}
    assert row["gate4_summary"]["plan_m"] == {"best": 0.05, "median": 0.225}
    assert r["counts"]["large"]["several"]["judged"] == 1


def test_a_scene_item_with_no_box_is_not_judged_and_is_counted():
    item = scene_item("shell", [sighting("A", "shell", None, box(0.0)), sighting("B", "shell", None, box(0.0))], None)
    r = run([item], {"A": {"shell": shot_row("shell")}, "B": {"shell": shot_row("shell")}}, [ref("shell")])
    assert r["items"]["shell"]["status"] == "no_box" and "scene" not in r["items"]["shell"]
    assert r["counts"]["large"]["status"] == {"no_box_several": 1}
    assert r["counts"]["large"]["several"]["judged"] == 0


def test_two_reference_items_reaching_one_scene_item_the_one_with_more_pixels_takes_it():
    item = scene_item("sofa", [sighting("A", "sofa", box(0.0), box(0.0))], box(0.0))
    r = run([item], {"A": {"sofa": shot_row("sofa", pixels=300), "cushion": shot_row("sofa", pixels=50)}},
            [ref("sofa"), ref("cushion")])
    assert r["items"]["sofa"]["scene_item"] == "sofa"
    assert r["items"]["cushion"]["status"] == "claimed"


def test_a_reference_item_only_ever_the_other_references_twin_is_left_out():
    item = scene_item("guitar", [sighting("A", "guitar", box(0.0), box(0.0))], box(0.0))
    r = run([item], {"A": {"guitar": shot_row("guitar"), "acoustic_guitar": shot_row(None, twin_of="guitar")}},
            [ref("guitar"), ref("acoustic_guitar", kind="small")])
    assert "acoustic_guitar" not in r["items"]


def test_a_one_view_item_whose_scene_box_is_not_its_alone_box_is_reported_as_a_bug():
    same = scene_item("chair", [sighting("A", "chair", box(0.1), box(0.3))], box(0.1))
    other = scene_item("lamp", [sighting("A", "lamp", box(0.1), box(0.3))], box(0.2))
    r = run([same, other], {"A": {"chair": shot_row("chair"), "lamp": shot_row("lamp")}}, [ref("chair"), ref("lamp", x=0.1)])
    assert "one_view_differs" not in r["items"]["chair"]
    assert r["counts"]["large"]["one_view_differs"] == ["lamp"]


def test_a_reference_left_out_by_eye_or_partial_is_matched_but_not_compared():
    a = scene_item("bed", [sighting("A", "bed", box(0.0), box(0.0))], box(0.0))
    b = scene_item("door", [sighting("A", "door", box(0.0), box(0.0))], box(0.0))
    r = run([a, b], {"A": {"bed": shot_row("bed"), "door": shot_row("door")}}, [ref("bed"), ref("door", partial=True)],
            by_eye={"bed": "pillows in the mask"})
    assert r["items"]["bed"]["status"] == "left_out" and r["items"]["door"]["status"] == "partial"


def test_a_reference_item_whose_shots_reach_two_scene_items_is_marked_spread_and_judged_on_the_larger():
    quilt = scene_item("quilt", [sighting("A", "quilt", box(0.0), box(0.0)), sighting("B", "bed", box(0.0), box(0.0))], box(0.0))
    bed = scene_item("bed", [sighting("A", "bed", box(0.3), box(0.3))], box(0.3))
    r = run([quilt, bed], {"A": {"bed": shot_row("bed", pixels=100)}, "B": {"bed": shot_row("bed", pixels=400)}}, [ref("bed")])
    assert r["items"]["bed"]["scene_item"] == "quilt"
    assert r["items"]["bed"]["spread"] == {"A": "bed", "B": "quilt"}
    assert r["counts"]["large"]["spread"] == ["bed"]
