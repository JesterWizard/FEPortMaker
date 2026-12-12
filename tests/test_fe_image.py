"""Image loading, palette export and background detection tests."""
from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fe_image as E  # noqa: E402


BG = (40, 60, 160)        # blue backdrop
BODY = (60, 170, 70)      # green body
SHADE = (30, 100, 40)     # dark green shading
OUTLINE = (20, 20, 25)    # near-black outline
BELLY = (220, 220, 150)   # pale belly
ACCENT = (255, 40, 200)   # tiny vivid magenta highlight (~0.5%)


def _lab_dist(a, b) -> float:
    la = E._to_lab(np.array(a, np.uint8))
    lb = E._to_lab(np.array(b, np.uint8))
    return float(np.sqrt(((la - lb) ** 2).sum()))


def synthetic(h: int = 200, w: int = 200, noise: int = 0, seed: int = 0) -> np.ndarray:
    """Solid bg + outlined blob with shading, belly and a tiny bright accent."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = BG
    yy, xx = np.mgrid[:h, :w]
    cy, cx, r = h / 2, w / 2, min(h, w) * 0.33
    d = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    img[d < r + 3] = OUTLINE
    img[d < r] = BODY
    img[(d < r) & (yy > cy + r * 0.3)] = SHADE
    img[np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2 * 2.5) < r * 0.45] = BELLY
    s = max(2, int(round(np.sqrt(0.005 * h * w))))  # ~0.5% of the image
    y0, x0 = int(cy - r * 0.6), int(cx + r * 0.2)
    img[y0:y0 + s, x0:x0 + s] = ACCENT
    if noise:
        rng = np.random.default_rng(seed)
        img = np.clip(img.astype(int) + rng.integers(-noise, noise + 1, img.shape), 0, 255).astype(np.uint8)
    return img


def with_alpha(rgb: np.ndarray) -> np.ndarray:
    """Make the backdrop transparent."""
    a = np.full(rgb.shape[:2], 255, np.uint8)
    a[np.all(rgb == np.array(BG, np.uint8), axis=-1)] = 0
    return np.dstack([rgb, a])


# --------------------------------------------------------------------------

def _tmpdir() -> str:
    """Temp dir under _scratch, removed at exit."""
    import atexit
    import shutil
    base = os.path.join(ROOT, "_scratch")
    os.makedirs(base, exist_ok=True)
    d = tempfile.mkdtemp(dir=base)
    atexit.register(shutil.rmtree, d, True)
    return d


def test_load_image_modes():
    tmp = _tmpdir()
    rgb = synthetic(40, 50)
    # RGB png
    p = os.path.join(tmp, "a.png"); Image.fromarray(rgb).save(p)
    a = E.load_image(p)
    assert a.shape == (40, 50, 4) and a.dtype == np.uint8 and (a[..., 3] == 255).all()
    assert (a[..., :3] == rgb).all()
    # palette mode with transparency
    pim = Image.fromarray(rgb).convert("P", palette=Image.ADAPTIVE, colors=8)
    pim.info["transparency"] = 0
    p = os.path.join(tmp, "p.png"); pim.save(p, transparency=0)
    a = E.load_image(p)
    assert a.shape == (40, 50, 4) and (a[..., 3] == 0).any()
    # LA
    p = os.path.join(tmp, "la.png"); Image.fromarray(rgb).convert("LA").save(p)
    a = E.load_image(p); assert a.shape == (40, 50, 4)
    # jpg / bmp / webp / gif (first frame)
    for ext in ("jpg", "bmp", "webp"):
        p = os.path.join(tmp, "x." + ext); Image.fromarray(rgb).save(p)
        assert E.load_image(p).shape == (40, 50, 4), ext
    frames = [Image.fromarray(rgb), Image.fromarray(255 - rgb)]
    p = os.path.join(tmp, "g.gif"); frames[0].save(p, save_all=True, append_images=frames[1:])
    g = E.load_image(p)
    assert g.shape == (40, 50, 4) and _lab_dist(g[20, 25, :3], rgb[20, 25]) < 0.08
    # EXIF orientation (6 = rotate 90 CW) -> transposed shape
    im = Image.fromarray(rgb); exif = im.getexif(); exif[0x0112] = 6
    p = os.path.join(tmp, "o.jpg"); im.save(p, exif=exif)
    assert E.load_image(p).shape == (50, 40, 4)


def test_detect_background_opaque_and_rgb():
    rgb = synthetic()
    bg = E.detect_background(rgb)  # RGB input accepted
    assert bg["transparent"] is False and bg["color"] == BG, bg
    assert 0.5 < bg["coverage"] < 0.85, bg
    # noisy backdrop -> still a real pixel colour close to BG
    noisy = synthetic(noise=6, seed=1)
    bgn = E.detect_background(noisy)
    assert _lab_dist(bgn["color"], BG) < 0.03, bgn
    present = set(map(tuple, noisy.reshape(-1, 3).tolist()))
    assert tuple(bgn["color"]) in present


def test_detect_background_transparent():
    rgba = with_alpha(synthetic())
    bg = E.detect_background(rgba)
    assert bg["transparent"] is True, bg
    assert len(bg["color"]) == 3 and all(0 <= v <= 255 for v in bg["color"])
    assert bg["coverage"] > 0.3


def test_save_palette():
    tmp = _tmpdir()
    pal = [(255, 0, 16), (1, 2, 3)]
    p = os.path.join(tmp, "p.hex"); E.save_palette(p, pal)
    assert open(p).read().split() == ["ff0010", "010203"]
    p = os.path.join(tmp, "p.gpl"); E.save_palette(p, pal)
    txt = open(p).read()
    assert txt.startswith("GIMP Palette") and "255   0  16" in txt and "  1   2   3" in txt
    try:
        E.save_palette(os.path.join(tmp, "p.xyz"), pal)
        raise AssertionError("unknown extension accepted")
    except ValueError:
        pass


def test_transparent_standin_never_collides():
    # transparent pixels store white RGB and the sprite has a white highlight
    a = np.zeros((60, 60, 4), np.uint8)
    a[..., :3] = 255
    a[15:45, 15:45] = (20, 20, 20, 255)
    a[20:40, 20:40] = (200, 40, 40, 255)
    a[25:28, 25:28] = (255, 255, 255, 255)
    bg = E.detect_background(a)
    assert bg["transparent"] and bg["color"] not in ((255, 255, 255), (20, 20, 20), (200, 40, 40))


def main() -> int:
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        t0 = time.time()
        try:
            fn()
            print(f"PASS {name} ({time.time() - t0:.2f}s)")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
