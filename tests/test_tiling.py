import numpy as np

from pcbdet.data.tiling import collage, tile_image, tile_starts


def test_tile_starts_cover_everything():
    for L in [100, 640, 641, 1000, 1500, 3034]:
        s = tile_starts(L, 640, 0.2)
        assert s[0] == 0
        assert s[-1] + 640 >= L
        # consecutive windows overlap by at least 20 % (except the clamped last one which overlaps more)
        for a, b in zip(s, s[1:]):
            assert b - a <= 512


def test_box_fully_inside_one_tile_is_kept_once_whole():
    img = np.zeros((1500, 1500, 3), np.uint8)
    box = np.array([[700, 700, 740, 740]], float)
    tiles = tile_image(img, box, ["spur"], tile=640, overlap=0.2)
    whole = [t for t in tiles if len(t.boxes) and np.allclose(t.boxes[0][2] - t.boxes[0][0], 40)]
    assert len(whole) >= 1


def test_small_fragment_is_grayed_not_labelled():
    img = np.full((1280, 640, 3), 255, np.uint8)
    # box crosses the border at y=640 with only 10 % of its height in the first tile (overlap=0 here)
    box = np.array([[100, 630, 200, 730]], float)
    tiles = tile_image(img, box, ["open"], tile=640, overlap=0.0)
    first = [t for t in tiles if t.meta["y0"] == 0][0]
    assert len(first.boxes) == 0
    assert (first.image[631:640, 100:200] == 114).all()


def test_collage_offsets():
    a = np.zeros((320, 320, 3), np.uint8)
    t = collage([(a, np.array([[10, 10, 20, 20]]), ["spur"], {"image_id": "a"})] * 4, cell=320, grid=2)
    assert t.image.shape == (640, 640, 3)
    assert len(t.boxes) == 4
    assert np.allclose(t.boxes[3], [330, 330, 340, 340])
