"""The kept masks: asked from the frame alone, every mask of each prompt kept, and read back as they were written."""

import numpy as np
from PIL import Image

from aomma.stages import samcache


def _ask(points):
    """A SAM stand-in: each point's chosen mask is the 20 x 20 square round it, then three candidates (a part, the
    whole frame, and nothing)."""
    out = []
    for x, y in points:
        square = np.zeros((60, 80), bool)
        square[max(y - 10, 0):y + 10, max(x - 10, 0):x + 10] = True
        part = np.zeros_like(square)
        part[y, x] = True
        out.append([square, part, np.ones_like(square), None])
    return out


def test_every_measured_pixel_is_prompted_and_every_mask_of_a_prompt_kept():
    measured = np.zeros((60, 80), bool)
    measured[5:55, 5:75] = True
    found = samcache.ask_frame(measured, _ask)
    covered = found.kept.any(0)
    assert found.masks.shape[1:] == (4, 60, 80)
    # Covered but for regions under the smallest asked (`masks.MIN_REGION_PX`), or the prompts ran out.
    assert (measured & ~covered).sum() < 150 * len(found.points) or found.prompts >= 60
    first = found.masks[0]
    x, y = found.points[0]
    assert first[0][y, x] and first[1].sum() == 1 and first[2].all() and not first[3].any()
    assert (found.followed == 0).all()


def test_a_chosen_mask_that_misses_its_point_gives_way_to_one_that_holds_it():
    def missing(points):
        out = []
        for x, y in points:
            elsewhere = np.zeros((60, 80), bool)
            elsewhere[0:3, 0:3] = True
            out.append([elsewhere, None, np.ones((60, 80), bool), None])
        return out

    measured = np.ones((60, 80), bool)
    found = samcache.ask_frame(measured, missing)
    assert len(found.points) == 1 and found.followed[0] == 2 and found.kept.all()


def test_an_unanswered_point_gives_up_only_its_disk():
    from aomma.stages import masks as MK

    measured = np.zeros((60, 200), bool)
    measured[5:55, 5:195] = True
    # SAM answers nothing left of x = 120 (a plain wall), where the first, deepest point falls, and the square round
    # the point to its right.
    def ask(points):
        out = []
        for x, y in points:
            if x < 120:
                out.append(None)
            else:
                square = np.zeros((60, 200), bool)
                square[max(y - 10, 0):y + 10, max(x - 10, 0):x + 10] = True
                out.append(square)
        return out

    by_disk = MK.prompt_frame(measured, ask, miss="disk")
    by_region = MK.prompt_frame(measured, ask)
    # The whole frame is one region: given up at the first miss by region, asked on round it by disk.
    assert len(by_region.masks) == 0
    assert len(by_disk.masks) > 0 and by_disk.masks.any(0)[5:55, 120:195].mean() > 0.5


def test_kept_masks_read_back_as_written(tmp_path):
    measured = np.zeros((60, 80), bool)
    measured[10:50, 10:70] = True
    found = samcache.ask_frame(measured, _ask)
    found.key = "abc"
    found.write(tmp_path / "f.npz")
    back = samcache.CachedMasks.read(tmp_path / "f.npz")
    assert back.key == "abc" and (back.masks == found.masks).all() and (back.points == found.points).all()
    assert (back.followed == found.followed).all()


def test_the_key_follows_the_picture_and_the_pixels_prompted_at():
    photo = Image.fromarray((np.arange(64 * 48 * 3) % 251).astype(np.uint8).reshape(48, 64, 3))
    picture = samcache.segment_photo(photo, 32)
    assert Image.open(__import__("io").BytesIO(picture)).size == (32, 24)
    assert samcache.segment_photo(photo, 32) == picture
    measured = np.ones((24, 32), bool)
    key = samcache.key_of(measured, samcache.shown_to_sam(picture))
    assert key == samcache.key_of(measured.copy(), samcache.shown_to_sam(picture))
    measured[0, 0] = False
    assert key != samcache.key_of(measured, samcache.shown_to_sam(picture))
    assert key != samcache.key_of(np.ones((24, 32), bool), samcache.shown_to_sam(samcache.segment_photo(photo, 16)))


class _Server:
    """A light server stand-in: takes uploads and answers through `_ask` (patched in for the point node)."""

    def __init__(self, url):
        self.url = url

    def upload_image(self, data, name):
        return name


class _Frames:
    """A capture stand-in: frames of a plain grey picture, measured everywhere but a border."""

    name = "toy"

    def photo(self, view):
        return Image.new("RGB", (80, 60), (120, 120, 120))

    def upsampled_depth(self, view, size):
        depth = np.full((size[1], size[0]), np.nan)
        depth[5:-5, 5:-5] = 1.0
        return depth


def test_frames_spread_over_several_servers_are_each_asked_once_and_kept(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(samcache, "candidates_asker", lambda client, name, size: _ask)
    from aomma import provenance

    monkeypatch.setattr(provenance, "code_version", lambda folder: {"commit": None, "diff": None})
    views = [SimpleNamespace(name=f"f{i}") for i in range(6)]
    servers = [_Server("a"), _Server("b")]
    found = samcache.fill(_Frames(), views, servers, 80, folder=tmp_path, log=lambda *a, **k: None)
    assert found["made"] == 6 and found["kept"] == 0 and sum(found["servers"].values()) == 6
    assert sorted(p.stem for p in tmp_path.glob("*.npz")) == [v.name for v in views]
    again = samcache.fill(_Frames(), views, servers, 80, folder=tmp_path, log=lambda *a, **k: None)
    assert again["made"] == 0 and again["kept"] == 6
