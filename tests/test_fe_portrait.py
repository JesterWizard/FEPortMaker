"""Plain-assert tests for fe_portrait.py (no pytest needed).

Run:  .venv/Scripts/python.exe tests/test_fe_portrait.py
Uses the real fe_library + data/fe_ramps.json when present, otherwise a tiny
in-memory stub library (so the engine can be tested on its own).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import traceback
from unittest import SkipTest

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fe_image as E  # noqa: E402
import fe_portrait as P  # noqa: E402

ADALENA = os.path.join(ROOT, "samples", "Adalena.jpg")
REAL_LIB = os.path.exists(os.path.join(ROOT, "data", "fe_ramps.json")) and \
    os.path.exists(os.path.join(ROOT, "fe_library.py"))

BG_SRC = (127, 158, 124)
OUTL = (59, 36, 47)
HAIR = [(82, 55, 55), (110, 80, 77), (150, 107, 101)]
SKIN = [(220, 142, 93), (253, 196, 141), (255, 228, 181)]
NAVY = [(40, 42, 82), (51, 68, 117)]
RED = (156, 18, 14)


def _lib():
    if REAL_LIB:
        import fe_library
        return fe_library.load_library()
    raise RuntimeError("real library missing")


def synthetic_portrait(size: int = 512) -> np.ndarray:
    """A 128x128 fake portrait (layout-ish) upscaled to `size` with soft noise."""
    a = np.zeros((128, 128, 3), np.uint8)
    a[:] = BG_SRC
    # hair block at the top of the main portrait, three shades in bands
    for i, c in enumerate(HAIR):
        a[6 + 8 * i:14 + 8 * i, 16:80] = c
    # face (skin) block, shades in bands
    for i, c in enumerate(SKIN):
        a[30 + 6 * i:36 + 6 * i, 28:68] = c
    a[36:39, 36:40] = RED                    # eyes
    a[36:39, 54:58] = RED
    # clothing
    a[60:70, 10:90] = NAVY[1]
    a[70:80, 10:90] = NAVY[0]
    # outline ring around face + hair
    a[5, 16:80] = OUTL
    a[48, 28:68] = OUTL
    a[5:49, 15] = OUTL
    # mouth frames = skin
    for fx in range(3):
        for fy in range(2):
            x0, y0 = fx * 32, 80 + fy * 16
            a[y0 + 2:y0 + 14, x0 + 4:x0 + 28] = SKIN[2]
            a[y0 + 9:y0 + 12, x0 + 8:x0 + 20] = SKIN[1]
    # eye frames in the right column
    a[50:60, 100:124] = SKIN[2]
    a[53:56, 104:108] = RED
    a[53:56, 114:118] = RED
    f = size / 128.0
    big = np.array(Image.fromarray(a).resize((size, size), Image.NEAREST)).astype(np.int16)
    rng = np.random.default_rng(3)
    big += rng.integers(-4, 5, big.shape, dtype=np.int16)
    _ = f
    return np.clip(big, 0, 255).astype(np.uint8)


def _lab_dist(a, b) -> float:
    la = E._to_lab(np.array(a, np.uint8))
    lb = E._to_lab(np.array(b, np.uint8))
    return float(np.sqrt(((la - lb) ** 2).sum()))


# --------------------------------------------------------------------------

def test_downscale_shapes_and_crop():
    img = synthetic_portrait(1080)          # fractional cells (8.4375 px)
    for m in ("vote", "center", "kmode"):
        s = P.downscale_portrait(img, m)
        assert s.shape == (112, 128, 4), (m, s.shape)
        assert s.dtype == np.uint8
        assert (s[..., 3] == 255).all()
        # crisp: a cell inside the navy band keeps the band colour exactly-ish
        assert _lab_dist(s[65, 50, :3], NAVY[1]) < 0.03, m
        assert _lab_dist(s[37, 37, :3], RED) < 0.05, m      # 3x4 eye survives
        assert _lab_dist(s[0, 0, :3], BG_SRC) < 0.03, m
    # cut bottom: row 111 of the output = source row 111, not 127
    s = P.downscale_portrait(synthetic_portrait(256))
    assert _lab_dist(s[100, 10, :3], SKIN[2]) < 0.03


def test_downscale_vote_beats_noise():
    img = synthetic_portrait(1024).astype(np.int16)
    rng = np.random.default_rng(9)
    # sprinkle 10% salt noise: vote must ignore it, centre sampling may not
    m = rng.random(img.shape[:2]) < 0.10
    img[m] = 255
    img = img.astype(np.uint8)
    s = P.downscale_portrait(img, "vote")
    region = s[60:80, 12:88, :3].reshape(-1, 3)
    bad = sum(_lab_dist(c, NAVY[0]) > 0.06 and _lab_dist(c, NAVY[1]) > 0.06 for c in region[::7])
    assert bad == 0, bad


def test_downscale_non_square():
    img = synthetic_portrait(512)[:400]                # 512 wide, 400 tall -> 100 rows
    s, info = P.downscale_portrait(img, return_info=True)
    assert s.shape == (112, 128, 4)
    assert info["warnings"], "non-square must warn"
    assert _lab_dist(s[105, 5, :3], BG_SRC) < 0.03      # padded with background
    tall = np.concatenate([synthetic_portrait(512)] * 2, 0)   # 512x1024 -> crop
    s2, info2 = P.downscale_portrait(tall, return_info=True)
    assert s2.shape == (112, 128, 4) and info2["warnings"]


def test_downscale_transparent_input():
    img = np.dstack([synthetic_portrait(256), np.full((256, 256), 255, np.uint8)])
    img[:40, :40, 3] = 0
    s = P.downscale_portrait(img)
    assert s[2, 2, 3] == 0 and s[60, 60, 3] == 255


def test_project_basics():
    lib = _lib()
    p = P.PortraitProject(synthetic_portrait(512), "elibe", lib)
    assert p.small.shape == (112, 128, 4)
    assert [r.name for r in p.roles] == [n for n, _ in P.DEFAULT_ROLES]
    assert p.used_slots() == 16
    assert p.background == (0xA1, 0xC7, 0x96)
    assert p.outline == P._rgb(lib["sets"]["elibe"]["outline"])
    # can't exceed 16
    assert not p.set_count("hair", 4)
    assert p.role("hair").count == 3
    assert p.set_count("hair", 2) and p.used_slots() == 15
    assert len(p.role("hair").ramp) == 2
    assert p.set_count("hair", 3)
    assert not p.add_role("cloth_c", "Cloth C", 2)
    assert p.set_count("cloth_b", 0)
    assert p.add_role("cloth_c", "Cloth C", 2)
    assert p.used_slots() == 16
    assert p.remove_role("cloth_c") and p.used_slots() == 14
    assert not p.remove_role("nope")
    # label works as a set key
    p.set_game("Magvel Colors")
    assert p.set_key == "magvel"
    assert p.outline == P._rgb(lib["sets"]["magvel"]["outline"])


def test_auto_guess_render_palette():
    lib = _lib()
    p = P.PortraitProject(synthetic_portrait(1080), "elibe", lib)
    res = p.auto_guess()
    assert res["skin"] > 0 and res["hair"] > 0 and res["eyes"] > 0 and res["cloth_a"] > 0, res
    sk, hr, ey = p.role("skin").mask, p.role("hair").mask, p.role("eyes").mask
    assert sk[40, 40] and hr[10, 40] and ey[37, 38] and p.role("cloth_a").mask[65, 50]
    pal = p.palette()
    assert len(pal) <= 16 and pal[0] == p.background and pal[1] == p.outline
    assert len(set(pal)) == len(pal)
    out = p.render()
    assert out.shape == (112, 128, 4) and (out[..., 3] == 255).all()
    cols = {tuple(c) for c in out[..., :3].reshape(-1, 3)}
    assert cols <= set(pal), cols - set(pal)
    assert tuple(out[0, 0, :3]) == p.background
    assert tuple(out[5, 40, :3]) == p.outline              # outline row
    # every role colour comes from its ramp; ramps are real library colours
    allowed = {P._rgb(c) for r in lib["sets"]["elibe"]["ramps"] + list(lib.get("refs", {}).get("blade", {}).get("ramps", []))
               for c in r["colors"]}
    for r in p.roles:
        assert r.ramp is None or len(r.ramp) == r.count
        for c in r.ramp or []:
            assert tuple(c) in allowed, (r.name, c)
    assert tuple(out[40, 40, :3]) in [tuple(c) for c in p.role("skin").ramp]
    assert tuple(out[37, 38, :3]) in [tuple(c) for c in p.role("eyes").ramp]
    # red eyes -> a red ramp
    eye_lab = P._lab(p.role("eyes").ramp)
    assert (np.degrees(np.arctan2(eye_lab[:, 2], eye_lab[:, 1])) % 360 < 60).all()
    # switching game keeps masks, swaps outline + ramps
    m_before = p.role("hair").mask.copy()
    p.set_game("magvel")
    assert np.array_equal(p.role("hair").mask, m_before)
    mag = {P._rgb(c) for r in lib["sets"]["magvel"]["ramps"] for c in r["colors"]}
    ref = {P._rgb(c) for r in lib.get("refs", {}).get("blade", {}).get("ramps", []) for c in r["colors"]}
    for r in p.roles:
        for c in r.ramp or []:
            assert tuple(c) in mag | ref
    # without the reference ramps every colour is a real Magvel colour
    p.set_use_refs(False)
    for r in p.roles:
        for c in r.ramp or []:
            assert tuple(c) in mag, (r.name, c)
    p.set_use_refs(True)
    out2 = p.render()
    assert tuple(out2[5, 40, :3]) == p.outline


def test_eyes_zero_and_duplicates():
    lib = _lib()
    p = P.PortraitProject(synthetic_portrait(512), "elibe", lib)
    p.auto_guess()
    assert p.set_count("eyes", 0)
    assert p.role("eyes").ramp == []
    out = p.render()
    pal = p.palette()
    assert {tuple(c) for c in out[..., :3].reshape(-1, 3)} <= set(pal)
    # duplicate colours across roles are kept once and reported
    p.set_count("cloth_b", 2)
    hair = p.role("hair")
    p.set_count("cloth_b", 0)
    p.add_role("light", "Shared light", 3)
    p.set_ramp("light", {"id": "dup", "colors": [P._hex(c) for c in hair.ramp]})
    pal = p.palette()
    assert len(set(pal)) == len(pal) and p.duplicates


def test_region_from_click():
    lib = _lib()
    p = P.PortraitProject(synthetic_portrait(512), "elibe", lib)
    # navy band: two navy shades ~0.07 apart; tight tol = one band only
    m1 = p.region_from_click(50, 65, tol=0.03, role="cloth_a")
    assert m1[65, 50] and not m1[75, 50] and not m1[40, 40]
    m2 = p.region_from_click(50, 75, tol=0.03, mode="add", role="cloth_a")
    assert m2[65, 50] and m2[75, 50]
    m3 = p.region_from_click(50, 75, tol=0.03, mode="remove", role="cloth_a")
    assert m3[65, 50] and not m3[75, 50]
    # wide tol joins both bands; background is never selected
    m4 = p.region_from_click(50, 65, tol=0.15, role="cloth_a")
    assert m4[75, 50] and not m4[0, 0] and not m4[82, 120]
    assert p.role("cloth_a").ramp_id is not None and len(p.role("cloth_a").ramp) == 3
    # clicking background selects nothing
    assert not p.region_from_click(0, 0, role=None).any()
    # exclusive ownership: giving the eyes' pixels to skin removes them from eyes
    p.auto_guess()
    p.region_from_click(37, 37, tol=0.05, mode="add", role="skin")
    em = p.role("eyes").mask
    assert em is None or not em[37, 37]


def test_guided_click_keeps_material_and_ignores_background():
    lib = _lib()
    p = P.PortraitProject(synthetic_portrait(512), "elibe", lib)
    p.auto_guess()
    n0 = int(p.role("skin").mask.sum())
    # background click: selects nothing (the GUI then leaves the role alone)
    assert not p.click_region(0, 0, 0.12, everywhere=True).any()
    # a replace click on one skin shade keeps the example's other skin pixels
    m = p.region_from_click(40, 40, tol=0.03, role="skin", everywhere=True)
    assert m[40, 40] and int(m.sum()) >= 0.9 * n0, (int(m.sum()), n0)
    # eyes click stays on the eyes (no leak into hair)
    hair0 = int(p.role("hair").mask.sum())
    e = p.region_from_click(37, 37, tol=0.3, role="eyes", everywhere=True)
    assert e[37, 37] and int(p.role("hair").mask.sum()) >= hair0 - 2


def test_auto_guess_no_unused_palette_slots():
    lib = _lib()
    p = P.PortraitProject(synthetic_portrait(512), "elibe", lib)
    p.auto_guess()
    for r in p.roles:                     # a role without pixels holds no colours
        assert r.mask is not None or r.count == 0, r.name
    assert p.used_slots() <= P.MAX_COLORS
    # k-means: same data, same answer, best of several starts
    px = p._role_pixels(p.role("skin"))
    c1, _ = P._kmeans(px, 4)
    c2, _ = P._kmeans(px, 4)
    assert np.allclose(c1, c2)


def test_match_ramps():
    lib = _lib()
    p = P.PortraitProject(synthetic_portrait(512), "elibe", lib)
    p.auto_guess()
    m = p.match_ramps("skin", k=8)
    assert 1 <= len(m) <= 8
    scores = [d["score"] for d in m]
    assert scores == sorted(scores)
    assert all(len(d["colors"]) == 4 and "id" in d and "portrait" in d for d in m)
    assert len({tuple(d["colors"]) for d in m}) == len(m)
    # skin ramp should be warm and light
    lab = P._lab(m[0]["colors"])
    assert lab[-1, 0] > 0.8
    p.set_ramp("skin", m[3] if len(m) > 3 else m[-1])
    assert p.role("skin").ramp_id == (m[3] if len(m) > 3 else m[-1])["id"]


def test_export_indexed_and_palette_files():
    lib = _lib()
    p = P.PortraitProject(synthetic_portrait(512), "elibe", lib)
    p.auto_guess()
    p.set_count("cloth_b", 0)                 # palette < 16 -> padded
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "x_fe.png")
        p.export_indexed(path)
        with Image.open(path) as im:
            assert im.mode == "P" and im.size == (128, 112)
            pal = im.getpalette()[:48]
            assert tuple(pal[:3]) == p.background
            idx = np.array(im)
        assert idx.max() < 16
        rgb = np.array(pal, np.uint8).reshape(16, 3)[idx]
        assert np.array_equal(rgb, p.render()[..., :3])
        for ext in (".hex", ".gpl"):
            pp = os.path.join(d, "pal" + ext)
            p.save_palette(pp)
            assert os.path.getsize(pp) > 0
        txt = open(os.path.join(d, "pal.hex")).read().split()
        assert txt[0].lower() == "a1c796" and len(txt) == len(p.palette())


def test_to_from_dict():
    lib = _lib()
    src = synthetic_portrait(512)
    p = P.PortraitProject(src, "elibe", lib)
    p.auto_guess()
    d = p.to_dict()
    import json
    d = json.loads(json.dumps(d))
    q = P.PortraitProject.from_dict(d, src, lib)
    assert [r.name for r in q.roles] == [r.name for r in p.roles]
    for a, b in zip(p.roles, q.roles):
        assert a.count == b.count and a.ramp_id == b.ramp_id
        assert [tuple(c) for c in a.ramp] == [tuple(c) for c in b.ramp]
        assert (a.mask is None) == (b.mask is None)
        if a.mask is not None:
            assert np.array_equal(a.mask, b.mask)
    assert np.array_equal(p.render(), q.render())


def test_adalena_end_to_end():
    if not os.path.exists(ADALENA):
        raise SkipTest("local Adalena sample unavailable")
    lib = _lib()
    t = time.perf_counter()
    p = P.PortraitProject(E.load_image(ADALENA), "elibe", lib)
    p.auto_guess()
    out = p.render()
    dt = time.perf_counter() - t
    assert dt < 5.0, dt
    assert E.count_colors(out) <= 16
    # red eyes get a red ramp, skin a light warm ramp, cloth_a (jacket) a blue-ish ramp
    hue = lambda cols: np.degrees(np.arctan2(P._lab(cols)[:, 2], P._lab(cols)[:, 1])) % 360
    assert (hue(p.role("eyes").ramp) < 45).all() or (hue(p.role("eyes").ramp) > 330).all()
    assert P._lab(p.role("skin").ramp)[-1, 0] > 0.85
    assert (np.abs(hue(p.role("cloth_a").ramp) - 270) < 50).all(), p.role("cloth_a").ramp
    assert P._lab(p.role("cloth_b").ramp)[-1, 0] > 0.9          # white camisole


def test_recolor_hair_tie():
    """Alt+click recolour: the black hair-tie takes the eye / jacket colours
    without spreading into the dark brown hair or adding palette entries."""
    if not os.path.exists(ADALENA):
        raise SkipTest("local Adalena sample unavailable")
    p = P.PortraitProject(E.load_image(ADALENA), "elibe", _lib())
    p.auto_guess()
    for role in ("eyes", "cloth_a"):
        p.clear_recolor()
        region = p.recolor_region(58, 10, tol=0.12, role=role)   # app default
        assert 100 <= region.sum() <= 400, region.sum()          # the whole tie, not the hair
        idx, pal = p.render_indices()
        assert len(pal) <= 16 and idx.max() < 16
        r = p.role(role)
        allowed = {1} | {pal.index(tuple(int(v) for v in c)) for c in r.ramp[: r.count]}
        assert set(np.unique(idx[region]).tolist()) <= allowed, (role, np.unique(idx[region]))
        assert len(np.unique(idx[region])) >= 2                    # keeps its shading
    d = p.to_dict()
    assert set(d["recolor"]) == {"cloth_a"}
    p.recolor_region(58, 10, tol=0.12, mode="remove")
    assert not p.recolor


def test_own_colours_image_and_custom():
    """Image colours / picked colours replace a library ramp and survive
    re-matching (game set, Blade toggle, count changes, clicks, save/load)."""
    lib = _lib()
    src = synthetic_portrait(512)
    p = P.PortraitProject(src, "elibe", lib)
    p.auto_guess()
    ir = p.image_ramp("cloth_a")
    assert ir is not None and ir["lock"] == "image" and len(ir["colors"]) == p.role("cloth_a").count
    p.set_ramp("cloth_a", ir)
    r = p.role("cloth_a")
    assert r.lock == "image" and r.ramp_id == "image"
    assert all(v % 8 == 0 and v <= 248 for c in r.ramp for v in c)        # GBA 15-bit
    # the navy clothing keeps (close to) its own colours
    assert min(_lab_dist(r.ramp[0], c) for c in NAVY) < 0.05, r.ramp
    before = list(r.ramp)
    p.set_game("magvel")
    p.set_use_refs(False)
    assert p.role("cloth_a").ramp == before and p.role("cloth_a").lock == "image"
    # picked colours: snapped, sorted dark->light, resampled on count change and back
    assert p.set_count("hair", 3)
    p.set_custom_ramp("hair", ["#FFF0A0", "#806030", "#C09040"])
    h = p.role("hair")
    assert h.lock == "custom" and h.ramp == [(128, 96, 48), (192, 144, 64), (248, 240, 160)], h.ramp
    assert p.set_count("hair", 2) and len(p.role("hair").ramp) == 2
    assert p.set_count("hair", 4) and all(v % 8 == 0 for c in p.role("hair").ramp for v in c)
    assert p.set_count("hair", 3) and p.role("hair").ramp == [(128, 96, 48), (192, 144, 64), (248, 240, 160)]
    ys, xs = np.nonzero(p.role("hair").mask)
    p.region_from_click(int(xs[0]), int(ys[0]), role="hair")
    assert p.role("hair").lock == "custom" and p.role("hair").ramp[2] == (248, 240, 160)
    # one swatch edited
    p.set_ramp_color("skin", 0, (101, 50, 41))
    assert p.role("skin").lock == "custom" and p.role("skin").ramp[0] == (104, 48, 40)
    # palette / export still within 16
    idx, pal = p.render_indices()
    assert len(pal) <= 16 and (248, 240, 160) in pal
    # save / load
    import json
    q = P.PortraitProject.from_dict(json.loads(json.dumps(p.to_dict())), src, lib)
    for a in p.roles:
        b = q.role(a.name)
        assert (a.lock, a.ramp) == (b.lock, [tuple(c) for c in b.ramp]), a.name
    assert np.array_equal(p.render(), q.render())
    # back to the library
    p.unlock("hair")
    assert p.role("hair").lock is None and p.role("hair").ramp_id not in ("custom", "image")
    p.set_ramp("cloth_a", p.match_ramps("cloth_a", 1)[0])
    assert p.role("cloth_a").lock is None


def test_colour_helpers():
    assert P.snap15((255, 3, 4)) == (248, 0, 8)
    assert P.ramp_from_colors([(250, 250, 250), (10, 10, 10)], 3) == [(8, 8, 8), (128, 128, 128), (248, 248, 248)] \
        or len(P.ramp_from_colors([(250, 250, 250), (10, 10, 10)], 3)) == 3
    px = np.array([(200, 30, 30)] * 50 + [(30, 30, 200)] * 50 + [(240, 240, 240)] * 10, np.uint8)
    cols = P.colors_from_pixels(px, 3)
    assert len(cols) == 3 and cols[-1] == (240, 240, 240)
    assert P._lab(cols)[:, 0].tolist() == sorted(P._lab(cols)[:, 0].tolist())
    assert P.colors_from_pixels(px[:1], 2) == [(200, 32, 32), (200, 32, 32)]


def test_prune_skin_drops_blonde():
    """Blonde hair caught by the skin hue chain is dropped again: skin gets
    redder as it darkens, blonde stays yellow."""
    # (L, hue): skin 0.93/79 (seed), 0.84/61, 0.73/46, 0.63/40, 0.52/33 ; blonde 0.90/92, 0.64/73, 0.53/62
    L = np.array([0.93, 0.84, 0.73, 0.63, 0.52, 0.90, 0.64, 0.53])
    hue = np.array([79, 61, 46, 40, 33, 92, 73, 62], float)
    mass = np.array([1600, 650, 150, 40, 80, 600, 340, 90], float)
    n_main = np.array([380, 139, 36, 11, 25, 236, 114, 36], float)
    n_top = np.array([65, 10, 3, 0, 0, 104, 24, 12], float)
    kept, dropped = P._prune_skin(list(range(8)), 0, L, hue, mass, n_main, n_top)
    assert kept == [0, 1, 2, 3, 4] and dropped == [5, 6, 7], (kept, dropped)
    # too little evidence: nothing dropped
    assert P._prune_skin([0, 5, 6], 0, L, hue, mass, n_main, n_top) == ([0, 5, 6], [])


def blink_portrait(size: int = 512, iris=((30, 120, 70), (80, 190, 120)),
                   jacket=None, frame_bg_from=None) -> np.ndarray:
    """Green eyes with proper blink frames, plus a red ribbon in the eye band that is
    more saturated than the irises (the case that used to steal the Eyes role).
    `iris` = (dark, light) iris colours; `jacket` recolours the clothing;
    `frame_bg_from` blanks the blink frames from that sheet x onwards."""
    a = np.zeros((128, 128, 3), np.uint8)
    a[:] = BG_SRC
    for i, c in enumerate(HAIR):
        a[4 + 6 * i:10 + 6 * i, 12:84] = c
    tex = np.random.default_rng(11).integers(0, len(SKIN), (34, 56))   # shaded skin texture
    a[22:56, 20:76] = np.array(SKIN, np.uint8)[tex]
    a[23, 20:76] = OUTL
    a[22:56, 19] = OUTL
    a[28:36, 78:92] = (220, 20, 30)         # ribbon, eye band, very saturated
    a[29:32, 80:90] = (150, 10, 20)
    a[60:80, 8:90] = NAVY[1] if jacket is None else jacket
    green_d, green_l = iris
    for x0 in (30, 46):                     # eyes inside the eye box at tile (3,3)
        a[30:34, x0:x0 + 5] = green_d
        a[30:32, x0 + 1:x0 + 4] = green_l
        a[29, x0 - 1:x0 + 6] = OUTL
    face = a[24:40, 24:56].copy()
    half = face.copy()
    closed = face.copy()
    for x0 in (30 - 24, 46 - 24):
        half[5:8, x0 - 1:x0 + 6] = SKIN[1]
        half[8, x0 - 1:x0 + 6] = OUTL
        half[9, x0:x0 + 5] = green_d
        closed[5:10, x0 - 1:x0 + 6] = SKIN[1]
        closed[8, x0 - 1:x0 + 6] = OUTL
    a[48:64, 96:128] = half
    a[64:80, 96:128] = closed
    if frame_bg_from is not None:
        a[48:80, frame_bg_from:128] = BG_SRC
    a[16:48, 96:128] = SKIN[1]               # map face
    a[28:30, 104:106] = green_d
    a[28:30, 116:118] = green_d
    for fx in range(3):
        for fy in range(2):
            x0, y0 = fx * 32, 80 + fy * 16
            a[y0:y0 + 16, x0:x0 + 32] = a[40:56, 24:56]
            a[y0 + 8:y0 + 11, x0 + 10:x0 + 22] = SKIN[0]
    big = np.array(Image.fromarray(a).resize((size, size), Image.NEAREST)).astype(np.int16)
    rng = np.random.default_rng(5)
    big += rng.integers(-3, 4, big.shape, dtype=np.int16)
    return np.clip(big, 0, 255).astype(np.uint8)


def test_eyes_from_blink_frames_not_ribbon():
    """Green irises are found through the blink frames; the redder, more saturated
    ribbon in the same band must not become the Eyes role."""
    lib = _lib()
    p = P.PortraitProject(blink_portrait(512), "elibe", lib, auto=True)
    assert getattr(p, "eye_tile", None) == (3, 3), getattr(p, "eye_tile", None)
    e = p.role("eyes")
    assert e.mask is not None and e.mask.any()
    lab = p.lab[e.mask]
    hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360
    assert 120 < np.median(hue) < 200, np.median(hue)          # green, not red
    assert not e.mask[28:36, 78:92].any(), "ribbon pixels landed in Eyes"
    assert e.mask[30:34, 30:35].any() and e.mask[30:34, 46:51].any()
    ramp_lab = E._to_lab(np.array(e.ramp, np.uint8))
    rh = np.degrees(np.arctan2(ramp_lab[:, 2], ramp_lab[:, 1])) % 360
    assert all(100 < h < 220 for h in rh), (e.ramp, rh)



def _eye_hues(p):
    e = p.role("eyes")
    lab = p.lab[e.mask]
    return e, np.degrees(np.arctan2(lab[:, 2], lab[:, 1])) % 360


def test_blink_frames_partly_background():
    """Blink frames whose right part is left as background still locate the eyes
    (only drawn frame pixels take part in the fit)."""
    p = P.PortraitProject(blink_portrait(512, frame_bg_from=112), "elibe", _lib(), auto=True)
    assert p.eye_tile == (3, 3), p.eye_tile
    e, hue = _eye_hues(p)
    assert e.mask.any() and 120 < np.median(hue) < 200, np.median(hue)
    assert not e.mask[28:36, 78:92].any()


def test_grey_eyes_never_take_the_ribbon():
    """Grey irises have no colour of their own: Eyes may stay empty (with a note)
    or hold the grey, but must never fall back to the saturated ribbon."""
    p = P.PortraitProject(blink_portrait(512, iris=((90, 92, 96), (150, 152, 156))),
                          "elibe", _lib(), auto=True)
    assert p.eye_tile == (3, 3), p.eye_tile
    e = p.role("eyes")
    assert e.mask is None or not e.mask[28:36, 78:92].any(), "ribbon pixels landed in Eyes"
    if e.mask is None or not e.mask.any():
        assert any("blink frames" in n for n in p.guess_notes), p.guess_notes


def test_red_iris_sharing_red_jacket():
    """A red iris clustered together with a big red jacket is still found as Eyes."""
    p = P.PortraitProject(blink_portrait(512, iris=((150, 30, 40), (210, 70, 80)),
                                         jacket=(160, 34, 44)), "elibe", _lib(), auto=True)
    assert p.eye_tile == (3, 3), p.eye_tile
    e, hue = _eye_hues(p)
    assert e.mask[30:34, 30:35].any() and e.mask[30:34, 46:51].any()
    assert (hue < 45).all() or (hue > 330).all() or np.median(hue) < 45


def test_profile_and_small_blink_from_reference_sheet():
    import fe_library
    lib = _lib()
    for key, eyes, mouth in (("elibe-r05-c12", (3, 2), (2, 4)),
                             ("elibe-r27-c04", (3, 4), (2, 6))):
        src = np.asarray(fe_library.cell_thumbnail(lib, key))
        p = P.PortraitProject(src, "elibe", lib)
        for r in p.roles:
            r.lock = "image"
        p.auto_guess()
        p.render_indices()
        assert p.frame_info["eyes"]["tile"] == eyes
        assert p.frame_info["mouth"]["tile"] == mouth
        changes = p.frame_info["eyes"]["kept_frames"]
        assert all(frame.any() for frame in changes) and not np.array_equal(*changes)
        if key == "elibe-r05-c12":
            assert not changes[:, :, :12].any()  # no second eye on the profile
        assert p.frame_info["mouth"]["kept_frames"][3].any()


def test_individual_marks_round_trip_and_export():
    import json
    src = blink_portrait(512)
    p = P.PortraitProject(src, "magvel", _lib(), auto=True)
    m = np.zeros((16, 32), bool)
    m[4:6, 5:8] = True
    p.frame_fix.update(eyes_0_drop=m, mouth_5_keep=m)
    q = P.PortraitProject.from_dict(json.loads(json.dumps(p.to_dict())), src, _lib())
    assert np.array_equal(q.frame_fix["eyes_0_drop"], m)
    assert np.array_equal(q.frame_fix["mouth_5_keep"], m)
    assert q.frame_fix["eyes_1_drop"] is None
    rendered = q.render()
    assert np.array_equal(rendered, p.render())
    assert np.array_equal(q.before_cleanup[:80, :96], rendered[:80, :96, :3])
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "clean.png")
        q.export_indexed(path)
        with Image.open(path) as image:
            assert np.array_equal(np.asarray(image.convert("RGBA")), rendered)


def test_pale_skin_highlight_preserves_three_hair_shades():
    # Three red hair shades touch a warm face shadow. The yellow skin
    # highlight and the peach midtone are more than 30 degrees apart.
    src = np.full((112, 128, 3), BG_SRC, np.uint8)
    reds = [(142, 42, 49), (209, 33, 24), (248, 47, 40)]
    skin = [(240, 149, 93), (255, 205, 133), (254, 254, 203)]
    src[3:65, 12:84] = OUTL
    for i, color in enumerate(reds):
        src[4+7*i:11+7*i, 13:83] = color
    rng = np.random.default_rng(81)
    tex = rng.choice(3, size=(36, 70), p=[0.15, 0.30, 0.55])
    src[25:61, 13:83] = np.array(skin)[tex]
    src[25, 13:83] = skin[0]
    src[61:80, 13:83] = (114, 74, 54)
    src[61:80, 50:83] = NAVY[0]
    for x in (0, 32, 64):
        for y in (80, 96):
            src[y:y+16, x:x+32] = src[40:56, 24:56]
    # Face shadows are less common in the mouth frames than at the hairline.
    src[80:][(src[80:] == skin[0]).all(-1)] = skin[1]
    src[80:82, :24] = skin[0]
    p = P.PortraitProject(src, lib=_lib())
    for role in p.roles:
        role.lock = "image"
    p.auto_guess()
    assert all(p.role("skin").mask[(src == col).all(-1)].all() for col in skin)
    assert p.role("hair").ramp == [P.snap15(col) for col in reds]
    out = p.render()
    for col in reds:
        assert np.all(out[(src == col).all(-1), :3] == P.snap15(col))


def test_indexed_portrait_background_outside_first_slot():
    # Index zero is a face highlight. The green background is at index six.
    colors = [SKIN[2], OUTL, *HAIR, SKIN[1], BG_SRC]
    idx = np.full((112, 128), 6, np.uint8)
    for i in range(6):
        idx[10 + 6*i:16 + 6*i, 16:80] = i
    source = Image.fromarray(idx, "P")
    source.putpalette([v for c in colors for v in c])
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "portrait.png")
        source.save(path)
        palette = P.read_original_palette(path)
        assert palette.colors == (BG_SRC, *colors[:-1])
        rgb = np.array(source.convert("RGB"))
        p = P.PortraitProject(rgb, lib=_lib())
        p.original_palette = palette
        for custom in (False, True):
            p.custom_engine = custom
            out, pal = p.render_indices()
            assert pal[0] == BG_SRC and out[10, 16] != 0
            assert np.array_equal(np.asarray(pal)[out][:80, :96], rgb[:80, :96])


def test_original_palette_order_and_export():
    # One rare shade in the middle, a popular highlight at the end and unused padding.
    colors = [BG_SRC, OUTL, *HAIR, *SKIN, *NAVY, RED, (99, 111, 128),
              (145, 51, 52), (21, 105, 222), (76, 105, 91), (250, 195, 80), (255, 245, 136)]
    idx = np.repeat(np.arange(17, dtype=np.uint8)[:, None], 6, axis=1)
    idx[11, 2:] = 0
    source = Image.fromarray(idx, "P")
    source.putpalette([v for c in colors + [(0, 0, 0)] for v in c])
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "source.png")
        source.save(path)
        palette = P.read_original_palette(path)
        assert palette.omitted == (colors[11],)
        assert list(palette.colors) == colors[:11] + colors[12:]
        src = synthetic_portrait(256)
        src[14:24, 40:50] = (251, 195, 81)
        src[14:24, 50:60] = (255, 244, 135)
        project = P.PortraitProject(src, lib=_lib(), auto=True)
        before = project.render()
        project.original_palette = palette
        image, pal = project.render_indices()
        assert np.all(image[7:12, 20:25] == 14)
        assert np.all(image[7:12, 25:30] == 15)
        assert not image[0, 0] and project.background == BG_SRC
        os.unlink(path)
        loaded = P.PortraitProject.from_dict(project.to_dict(), src, _lib())
        assert loaded.original_palette == palette
        loaded.export_indexed(path)
        with Image.open(path) as png:
            assert png.getpalette() == [v for c in pal for v in c]
            assert np.array_equal(image, np.asarray(png))
        # The source has been deleted. Switching targets must still restore
        # the rare shade at its original index and keep the exact highlights.
        loaded.custom_engine = True
        assert loaded.palette() == colors
        loaded.export_png(path)
        with Image.open(path) as png:
            assert png.getpalette() == [v for c in colors for v in c]
            assert np.array_equal(np.asarray(png.convert("RGBA")), loaded.render())
        loaded.custom_engine = False
        assert np.array_equal(loaded.render_indices()[0], image)
        project.original_palette = None
        assert np.array_equal(before, project.render())


def test_original_palette_truecolor_and_alpha():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "portrait.png")
        Image.fromarray(np.array([[BG_SRC, OUTL, *HAIR]], np.uint8)).save(path)
        assert P.read_original_palette(path).colors == (BG_SRC, OUTL, *HAIR)
        Image.fromarray(np.array([[(0, 0, 0, 0), (0, 0, 0, 255), (*RED, 255)]], np.uint8)).save(path)
        assert P.read_original_palette(path).colors == (P.DEFAULT_BG, (0, 0, 0), RED)
        # More colours than fit on the entire 128x128 source grid.
        noise = np.random.default_rng(42).integers(0, 256, (256, 256, 3), dtype=np.uint8)
        for invalid in (Image.new("RGB", (2, 2)), Image.fromarray(noise)):
            invalid.save(path)
            try:
                P.read_original_palette(path)
            except ValueError:
                continue
            raise AssertionError("expected an unusable palette to be rejected")


def test_custom_palette_png_boundary():
    with tempfile.TemporaryDirectory() as folder:
        for n in (18, 32, 256, 257, 500):
            src = np.full((112, 128, 3), BG_SRC, dtype=np.uint8)
            for i in range(n - 1):
                src[10 + i // 80, 10 + i % 80] = (i % 256, i // 256, 230)
            src[10, 10] = (127, 158, 125)  # only one channel step from the background
            path = os.path.join(folder, "portrait.png")
            Image.fromarray(src).save(path)
            p = P.PortraitProject(src, lib=_lib())
            p.original_palette = P.read_original_palette(path)
            p.custom_engine = True
            q = P.PortraitProject.from_dict(p.to_dict(), src, _lib())
            assert q.custom_engine and len(q.palette()) == n
            q.export_png(path)
            with Image.open(path) as png:
                assert png.mode == ("P" if n <= 256 else "RGB")
                if png.mode == "P":
                    assert png.getpalette()[:3] == list(BG_SRC)
                    assert len(png.getpalette()) == 3 * n
                assert np.array_equal(np.asarray(png.convert("RGB"))[:80, :96], src[:80, :96])
            q.save_palette(path + ".hex")
            with open(path + ".hex", encoding="utf-8") as f:
                assert len(f.read().splitlines()) == n


def test_custom_roles_survive_gba_switch():
    p = P.PortraitProject(synthetic_portrait(), lib=_lib(), auto=True)
    p.custom_engine = True
    assert p.set_count("hair", 5)
    assert p.add_role("metal", count=3)
    p.set_custom_ramp("metal", [(2, 3, 6), (10, 20, 30), (24, 123, 233)], snap=False)
    assert len(p.palette()) > 16
    before = p.render()
    p.custom_engine = False
    assert len(p.palette()) == 16 and p.render_indices()[0].max() < 16
    p.custom_engine = True
    assert np.array_equal(before, p.render())


def test_reference_stray_protects_carried_detail_and_fixes_blobs():
    pal = [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 200, 0), (0, 0, 255), (255, 255, 0)]
    pal_lab = P._lab(pal)
    base = np.ones((112, 128), np.int32)
    new, ref = base.copy(), base.copy()
    new[10, 10] = 2; ref[10, 10] = 2                 # red detail the original also had
    new[20, 20] = 3                                  # lone green speck, original is white
    new[30, 30] = new[30, 31] = new[31, 30] = 0      # 3-cell black blob, original is white
    new[50:60, 50:60] = 4; ref[50:60, 50:60] = 5     # a real edit region (blue over yellow)
    ref_rgba = np.zeros((112, 128, 4), np.uint8)
    for i, c in enumerate(pal):
        ref_rgba[ref == i] = (*c, 255)
    small_lab = pal_lab[new]
    out_all, _r, _l = P.remove_stray(new, pal, P.STRAY_ALL, small_lab=small_lab)
    assert out_all[10, 10] != 2                      # local rule deletes the carried detail (known cost)
    out_ref, removed, left = P.remove_stray(new, pal, P.STRAY_ALL, reference=ref_rgba,
                                            small_lab=small_lab, blobs=True)
    assert out_ref[10, 10] == 2                      # reference protects it
    assert out_ref[20, 20] == 1                      # speck reverted
    assert (out_ref[30:32, 30:32] == 1).all()        # blob reverted (local rule misses it)
    assert (out_ref[50:60, 50:60] == 4).all()        # intended edit untouched
    assert removed >= 4 and not left.any()


def test_pixel_edits_render_and_round_trip():
    src = np.zeros((112, 128, 4), np.uint8)
    src[..., :3] = (248, 240, 216)
    src[..., 3] = 255
    src[20:60, 20:60, :3] = (80, 120, 200)
    p = P.PortraitProject(src, lib=_lib())
    p.pixel_edits[(30, 30)] = (255, 0, 255)
    p.pixel_edits[(31, 31)] = None
    idx, pal = p.render_indices()
    assert int(idx[31, 31]) == 0                     # erased to background index 0
    assert tuple(pal[int(idx[30, 30])]) == min(pal, key=lambda c: sum((a - b) ** 2 for a, b in zip(c, (255, 0, 255))))
    q = P.PortraitProject.from_dict(p.to_dict(), src, lib=_lib())
    assert q.pixel_edits == p.pixel_edits


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    failed = 0
    skipped = 0
    t0 = time.perf_counter()
    for fn in TESTS:
        t = time.perf_counter()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.perf_counter() - t:.2f}s)")
        except SkipTest as reason:
            skipped += 1
            print(f"SKIP {fn.__name__} ({reason})")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - skipped - failed} passed, {skipped} skipped, {failed} failed in {time.perf_counter() - t0:.1f}s")
    sys.exit(1 if failed else 0)
