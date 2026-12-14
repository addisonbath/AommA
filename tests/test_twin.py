

def test_room_drops_only_flat_instances_when_switched():
    import numpy as np

    from aomma.stages import twin as T

    rng = np.random.default_rng(5)
    wall_bit = np.c_[rng.uniform(0, 1, 300), np.full(300, 2.0) + rng.normal(0, 0.005, 300), rng.uniform(0, 1, 300)]
    stand = rng.uniform([0, 0, 0], [0.2, 0.2, 0.6], (300, 3))
    points = np.r_[wall_bit, stand]
    labels = np.r_[np.zeros(300, int), np.ones(300, int)]
    thick = T.thickness(points, labels)
    assert thick[0] < T.FLAT_M <= thick[1]

    class Box:
        def __init__(self, instance):
            self.instance = instance

    boxes = [Box(0), Box(1), Box(2)]
    kinds = {0: "room", 1: "room", 2: "chair"}
    kept, left, room_kept = T.choose(boxes, kinds)
    assert [b.instance for b in kept] == [2] and left == {"called part of the room": [0, 1]} and room_kept == []
    kept, left, room_kept = T.choose(boxes, kinds, thick)
    assert [b.instance for b in kept] == [1, 2] and left == {"called part of the room": [0]} and room_kept == [1]
