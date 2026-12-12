"""Tests for fe_frames (eye / mouth frame cleanup).  Run: python tests/test_fe_frames.py"""
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fe_frames as F  # noqa: E402

# palette: 0 bg, 1 outline, 2-4 skin (light..dark), 5-6 hair, 7 iris, 8 mouth dark, 9 lip
PAL = [(160, 200, 150), (40, 32, 48), (248, 224, 192), (232, 192, 160), (208, 160, 128),
       (120, 80, 48), (96, 64, 40), (40, 140, 90), (120, 40, 48), (200, 96, 96)]
EYE_T, MOUTH_T = (3, 3), (3, 6)


def face_sheet(rng_seed=1):
    """A 112x128 index sheet whose frames are exact copies of the face windows."""
    rng = np.random.default_rng(rng_seed)
    s = np.zeros((112, 128), np.int32)
    s[:80, 8:90] = rng.choice([2, 3, 4], size=(80, 82), p=[0.6, 0.3, 0.1])   # textured skin
    s[:80, 8:20] = rng.choice([5, 6], size=(80, 12))                          # hair at the left
    for x0 in (30, 46):                                                       # eyes
        s[28:32, x0:x0 + 6] = 7
        s[27, x0 - 1:x0 + 7] = 1
    s[54:56, 36:48] = 8                                                       # mouth line
    ex, ey = EYE_T[0] * 8, EYE_T[1] * 8
    mx, my = MOUTH_T[0] * 8, MOUTH_T[1] * 8
    for x, y in F.EYE_SLOTS:
        s[y:y + 16, x:x + 32] = s[ey:ey + 16, ex:ex + 32]
    for n in range(6):
        x, y = F.mouth_slot(n)
        s[y:y + 16, x:x + 32] = s[my:my + 16, mx:mx + 32]
    return s


def add_animation(s):
    """Half / closed eyes and open mouths, drawn into the frames (box coordinates)."""
    for k, (x, y) in enumerate(F.EYE_SLOTS):
        for x0 in (6, 22):                       # eyes at face x 30 / 46 -> box x 6 / 22
            s[y + 3:y + 4 + 2 * k, x + x0 - 1:x + x0 + 7] = 1          # lid comes down
            s[y + 4 + 2 * k:y + 8, x + x0:x + x0 + 6] = 3 if k else 7
    for n in range(6):
        x, y = F.mouth_slot(n)
        h = (3, 2, 0, 3, 2, 0)[n]
        s[y + 6:y + 8, x + 12:x + 24] = 8
        if h:
            s[y + 8:y + 8 + h, x + 13:x + 23] = 9
    return s


def frames_of(s, kind):
    return [s[y:y + 16, x:x + 32] for x, y in F.slots(kind)]


def window(s, tile):
    tx, ty = tile
    return s[ty * 8:ty * 8 + 16, tx * 8:tx * 8 + 32]


def test_clean_frames_are_untouched():
    s = add_animation(face_sheet())
    out, info = F.clean_sheet(s, PAL)
    assert info["eyes"]["tile"] == EYE_T and info["mouth"]["tile"] == MOUTH_T, info
    assert info["eyes"]["shift"] == (0, 0) and info["mouth"]["shift"] == (0, 0)
    assert np.array_equal(out, s)                     # nothing stray: nothing removed
    assert info["eyes"]["dropped"] == 0 and info["mouth"]["dropped"] == 0


def test_edge_flicker_removed_animation_kept():
    s = add_animation(face_sheet())
    clean, _ = F.clean_sheet(s, PAL)
    rng = np.random.default_rng(7)
    noisy = s.copy()
    for kind in F.KINDS:                         # one-shade flicker along the frame edges
        for x, y in F.slots(kind):
            for _ in range(10):
                yy = int(rng.choice([0, 1, 14, 15]))
                xx = int(rng.integers(0, 32))
                v = noisy[y + yy, x + xx]
                noisy[y + yy, x + xx] = {2: 3, 3: 4, 4: 3, 5: 6, 6: 5}.get(int(v), v)
            noisy[y + 8, x + 30] = 6             # a dark hair-coloured speck far right
    out, info = F.clean_sheet(noisy, PAL)
    assert np.array_equal(out, clean), "flicker survived or animation lost"
    assert info["mouth"]["dropped"] > 0 and info["eyes"]["dropped"] > 0


def test_constant_junk_strip_removed():
    """Background strip in every mouth frame (the generator forgot the hair)."""
    s = add_animation(face_sheet())
    clean, _ = F.clean_sheet(s, PAL)
    junk = s.copy()
    for n in range(6):
        x, y = F.mouth_slot(n)
        junk[y:y + 16, x:x + 5] = 0
    out, info = F.clean_sheet(junk, PAL)
    assert np.array_equal(out, clean)


def test_offset_frames_realigned():
    s = add_animation(face_sheet())
    clean, _ = F.clean_sheet(s, PAL)
    shifted = s.copy()
    for kind in F.KINDS:                          # frames drawn 2 px right, 1 px down
        for x, y in F.slots(kind):
            f = s[y:y + 16, x:x + 32].copy()
            g = np.zeros_like(f)
            g[1:, 2:] = f[:-1, :-2]
            g[0, :] = f[0, :]
            g[:, :2] = f[:, :2]
            shifted[y:y + 16, x:x + 32] = g
    out, info = F.clean_sheet(shifted, PAL)
    for kind, t in (("eyes", EYE_T), ("mouth", MOUTH_T)):
        assert info[kind]["tile"] == t and info[kind]["shift"] == (-2, -1), (kind, info[kind])
    # the result must match the unshifted clean sheet inside the moving parts
    for kind in F.KINDS:
        for a, b in zip(frames_of(out, kind), frames_of(clean, kind)):
            assert (a != b).sum() <= 4, (kind, (a != b).sum())
    assert "2 px left, 1 px up" in F.describe(info, "mouth"), F.describe(info, "mouth")


def test_off_and_paint_masks():
    s = add_animation(face_sheet())
    out, info = F.clean_sheet(s, PAL, {"eyes": False, "mouth": False})
    assert np.array_equal(out, s) and info["eyes"]["status"] == "off"
    assert "as drawn" in F.describe(info, "eyes")
    drop = np.zeros((16, 32), bool)
    drop[:, :] = True
    out, _ = F.clean_sheet(s, PAL, {"mouth_drop": drop})
    win = window(out, MOUTH_T)
    for f in frames_of(out, "mouth"):
        assert np.array_equal(f, win)              # never keep anything -> mouth = face
    # 'keep' brings back a far-off change the auto pass drops
    t = s.copy()
    for x, y in F.slots("mouth"):
        t[y + 1, x + 1] = 6
    keep = np.zeros((16, 32), bool)
    keep[1, 1] = True
    out, _ = F.clean_sheet(t, PAL, {"mouth_keep": keep})
    assert all(f[1, 1] == 6 for f in frames_of(out, "mouth"))
    out, _ = F.clean_sheet(t, PAL)
    assert not any(f[1, 1] == 6 for f in frames_of(out, "mouth"))


def test_user_tile_and_palette_unchanged():
    s = add_animation(face_sheet())
    out, info = F.clean_sheet(s, PAL, {"mouth_xy": (3, 6), "eye_xy": (3, 3)})
    assert info["mouth"]["tile"] == (3, 6)
    assert set(np.unique(out)) <= set(np.unique(s))       # no new colours ever


def test_unrelated_frames_left_as_drawn():
    s = add_animation(face_sheet())
    rng = np.random.default_rng(3)
    for n in range(6):                          # frames from another picture entirely
        x, y = F.mouth_slot(n)
        s[y:y + 16, x:x + 32] = rng.choice([1, 5, 6, 9], size=(16, 32))
    out, info = F.clean_sheet(s, PAL)
    assert "left as drawn" in info["mouth"]["status"], info["mouth"]["status"]
    assert np.array_equal(frames_of(out, "mouth")[0], frames_of(s, "mouth")[0])


def test_blank_frames_ignored():
    s = add_animation(face_sheet())
    x, y = F.EYE_SLOTS[0]
    s[y:y + 16, x:x + 32] = 0                   # half-closed frame not drawn
    out, info = F.clean_sheet(s, PAL)
    assert np.array_equal(out[y:y + 16, x:x + 32], s[y:y + 16, x:x + 32])
    assert info["eyes"]["status"] == "cleaned"
    for xx, yy in F.slots("mouth"):
        s[yy:yy + 16, xx:xx + 32] = 0
    out, info = F.clean_sheet(s, PAL)
    assert info["mouth"]["status"] == "no frames drawn"


def _shift_frames(s, dx, dy):
    """Every frame's content drawn dx px right / dy px down (edges keep the old pixels)."""
    out = s.copy()
    for kind in F.KINDS:
        for x, y in F.slots(kind):
            f = s[y:y + 16, x:x + 32]
            g = f.copy()
            ys, xs = np.mgrid[0:16, 0:32]
            sy, sx = ys - dy, xs - dx
            ok = (sy >= 0) & (sy < 16) & (sx >= 0) & (sx < 32)
            g[ok] = f[sy[ok], sx[ok]]
            out[y:y + 16, x:x + 32] = g
    return out


def test_every_small_shift_found_without_a_tile():
    s = add_animation(face_sheet())
    for dx in range(-3, 4):
        for dy in range(-3, 4):
            _, info = F.clean_sheet(_shift_frames(s, dx, dy), PAL)
            for kind, t in (("eyes", EYE_T), ("mouth", MOUTH_T)):
                d = info[kind]
                assert d["tile"] == t and d["shift"] == (-dx, -dy), (dx, dy, kind, d.get("tile"), d.get("shift"))


def test_far_hair_strand_not_kept_with_mouth():
    s = add_animation(face_sheet())
    clean, _ = F.clean_sheet(s, PAL)
    t = s.copy()
    for n, (x, y) in enumerate(F.slots("mouth")):     # a dark strand that wiggles per frame
        col = 2 + n % 2                               # weaker than the mouth, but
        t[y + 3:y + 9, x + col] = 5                   # over a third of it: old rule kept it
    out, _ = F.clean_sheet(t, PAL)
    assert np.array_equal(out, clean)


def test_small_mouth_frames_rebuilt():
    """Mouth frames that are just the mouth on background get the face put back."""
    s = add_animation(face_sheet())
    clean, _ = F.clean_sheet(s, PAL)
    t = s.copy()
    for n, (x, y) in enumerate(F.slots("mouth")):
        f = t[y:y + 16, x:x + 32]
        keep = np.zeros_like(f, bool)
        keep[6:11, 12:24] = True
        f[~keep] = 0
    out, info = F.clean_sheet(t, PAL)
    assert info["mouth"]["status"] == "cleaned", info["mouth"]
    assert np.array_equal(frames_of(out, "mouth"), frames_of(clean, "mouth"))


def test_lash_line_not_left_above_lowered_lid():
    s = face_sheet()
    for k, (x, y) in enumerate(F.EYE_SLOTS):
        for x0 in (6, 22):
            s[y + 3:y + 6 + k, x + x0 - 1:x + x0 + 7] = 2     # old lashes + iris become skin
            s[y + 6 + k, x + x0 - 1:x + x0 + 7] = 1           # lid line
            if not k:
                s[y + 7, x + x0:x + x0 + 6] = 7
    out, info = F.clean_sheet(s, PAL)
    assert info["eyes"]["status"] == "cleaned"
    for f in frames_of(out, "eyes"):
        assert (f[3, 5:13] == 2).all() and (f[3, 21:29] == 2).all(), f[3]


def test_wink_keeps_no_junk():
    s = face_sheet()
    for k, (x, y) in enumerate(F.EYE_SLOTS):          # only the left eye closes
        s[y + 3:y + 4 + 2 * k, x + 5:x + 13] = 1
        s[y + 4 + 2 * k:y + 8, x + 6:x + 12] = 3 if k else 7
    clean, _ = F.clean_sheet(s, PAL)
    t = s.copy()
    for k, (x, y) in enumerate(F.EYE_SLOTS):          # a 2-px speck that differs per frame
        t[y + 12, x + 27:x + 29] = (1, 5)[k]
    out, _ = F.clean_sheet(t, PAL)
    assert np.array_equal(out, clean)
    for f in frames_of(out, "eyes"):
        assert (f[3, 5:13] == 1).all()                # the closing eye is still there


def test_trimmed_frames_dont_make_junk_look_animated():
    """Some mouth frames trimmed to the mouth on background, constant junk in all."""
    s = add_animation(face_sheet())
    clean, _ = F.clean_sheet(s, PAL)
    for nh in (1, 3, 5):
        t = s.copy()
        for x, y in F.slots("mouth"):
            t[y + 9:y + 11, x + 8:x + 11] = 1
        for n in range(nh):
            x, y = F.mouth_slot(n)
            f = t[y:y + 16, x:x + 32]
            keep = np.zeros_like(f, bool)
            keep[5:12, 11:25] = True
            f[~keep] = 0
        out, _ = F.clean_sheet(t, PAL)
        assert np.array_equal(frames_of(out, "mouth"), frames_of(clean, "mouth")), nh


def test_lips_only_frames_judged_on_all_frames():
    """Frames holding only the lips: the small closed ones count toward the match too."""
    s = add_animation(face_sheet())
    for x, y in F.slots("mouth"):
        f = s[y:y + 16, x:x + 32]
        f[~((f == 8) | (f == 9))] = 0
    out, info = F.clean_sheet(s, PAL)
    assert info["mouth"]["status"] == "cleaned", info["mouth"]["status"]
    assert not any((f == 0).any() for f in frames_of(out, "mouth"))


def test_mouth_beats_heavier_dark_line():
    """A dark line below the lips outweighs them per pixel; the lips still win."""
    s = face_sheet()
    t = s.copy()
    for n in range(6):
        x, y = F.mouth_slot(n)
        h = (3, 2, 0, 3, 2, 0)[n]
        for a in (s, t):
            a[y + 6:y + 8, x + 12:x + 24] = 8
            if h:
                a[y + 8:y + 8 + h, x + 13:x + 23] = 9
        if h:
            s[y + 12 + h, x + 14:x + 22] = 1 if y + 12 + h < y + 16 else s[y + 12 + h, x + 14:x + 22]
    out, info = F.clean_sheet(s, PAL)
    want, _ = F.clean_sheet(t, PAL)
    assert np.array_equal(frames_of(out, "mouth"), frames_of(want, "mouth")), F.describe(info, "mouth")


def test_strip_only_frames_need_a_box():
    """Eye frames holding only the lowered lid lines can't be placed by matching."""
    s = add_animation(face_sheet())
    for k, (x, y) in enumerate(F.EYE_SLOTS):
        f = s[y:y + 16, x:x + 32]
        f[:] = 0
        for x0 in (6, 22):
            f[4 + 2 * k, x0 - 1:x0 + 7] = 1
    out, info = F.clean_sheet(s, PAL)
    assert "left as drawn" in info["eyes"]["status"] and info["eyes"]["tile"] == F.DEFAULT_TILE["eyes"]
    assert np.array_equal(frames_of(out, "eyes"), frames_of(s, "eyes"))
    out, info = F.clean_sheet(s, PAL, {"eye_xy": EYE_T})
    assert info["eyes"]["status"] == "cleaned" and info["eyes"]["shift"] == (0, 0)
    for k, f in enumerate(frames_of(out, "eyes")):
        assert not (f == 0).any() and (f[4 + 2 * k, 5:13] == 1).all()


def test_eye_growth_stays_off_a_strip():
    """A dark strip touching the eye corner, the same in both frames, is not followed."""
    s = add_animation(face_sheet())
    clean, _ = F.clean_sheet(s, PAL)
    t = s.copy()
    for x, y in F.EYE_SLOTS:
        t[y + 3:y + 16, x + 4] = 1
    out, _ = F.clean_sheet(t, PAL)
    diff = sum(int((a != b).sum()) for a, b in zip(frames_of(out, "eyes"), frames_of(clean, "eyes")))
    assert diff <= 14, diff            # only the strip px within ZONE of the lid (rows 3-9)


def lash_sheet(half_lid=None, brow=False):
    """Eyes with a dark upper lash (face rows 27) over a 4-row iris; the closed frame
    covers lash + iris with skin and draws a lid line at row 31.  half_lid = the row of
    a properly drawn half-closed lid (None: the half frame is a copy of the open eyes)."""
    s = face_sheet()
    for x0 in (30, 46):
        s[26, x0 - 1:x0 + 7] = 9 if brow else 2           # a light reddish brow on the lash
        s[27, x0 - 1:x0 + 7] = 1
        s[28:32, x0:x0 + 6] = 7
        s[28:32, x0 - 1] = s[28:32, x0 + 6] = 2
        s[32, x0 - 1:x0 + 7] = 2
    ex, ey = EYE_T[0] * 8, EYE_T[1] * 8
    for x, y in F.EYE_SLOTS:
        s[y:y + 16, x:x + 32] = s[ey:ey + 16, ex:ex + 32]
    hx, hy = F.EYE_SLOTS[0]
    cx, cy = F.EYE_SLOTS[1]
    for x0 in (6, 22):                               # box x of the eyes
        s[cy + 3:cy + 7, cx + x0 - 1:cx + x0 + 7] = 2
        s[cy + 7, cx + x0 - 1:cx + x0 + 7] = 1
        if brow:
            s[cy + 2, cx + x0 - 1:cx + x0 + 7] = 2    # lid skin painted over the brow
        if half_lid is not None:
            s[hy + 3:hy + half_lid, hx + x0 - 1:hx + x0 + 7] = 2
            s[hy + half_lid, hx + x0 - 1:hx + x0 + 7] = 1
    return s


def test_weak_half_blink_rebuilt():
    s = lash_sheet()
    out, info = F.clean_sheet(s, PAL)
    assert info["eyes"]["status"] == "cleaned" and info["eyes"]["half_rebuilt"], info["eyes"]
    assert "half-blink rebuilt" in F.describe(info, "eyes")
    half, closed = frames_of(out, "eyes")
    win = window(out, EYE_T)
    for x0 in (6, 22):
        assert (half[3:5, x0:x0 + 6] == 2).all(), half[2:9, x0 - 1:x0 + 7]   # lid skin on top
        assert (half[5, x0:x0 + 6] == 1).all(), half[5]                     # lash moved down
        assert (half[6:8, x0:x0 + 6] == 7).all(), half[6:8]                 # iris below
    used = set(np.unique(win)) | set(np.unique(closed))
    assert set(np.unique(half)) <= used                   # no new colours
    assert (half[:, :4] == win[:, :4]).all() and (half[9:] == win[9:]).all()
    off, info2 = F.clean_sheet(s, PAL, {"blink": False})
    assert np.array_equal(frames_of(off, "eyes")[0], win) and "half_rebuilt" not in info2["eyes"]


def test_good_half_blink_kept():
    s = lash_sheet(half_lid=5)
    out, info = F.clean_sheet(s, PAL)
    assert not info["eyes"]["half_rebuilt"], info["eyes"]
    assert np.array_equal(frames_of(out, "eyes")[0], frames_of(s, "eyes")[0])


def test_one_pixel_lid_kept_with_surrounding_cleanup():
    # A one-row drop hides less iris than the synthetic two-row drop. It
    # already reads as a blink, and still needs stray pixels removed.
    s = lash_sheet(half_lid=4, brow=True)
    half, _ = frames_of(s, "eyes")
    drawn = half.copy()
    half[14, 1:5] = 6
    out, info = F.clean_sheet(s, PAL, skin_ids=(2, 3, 4))
    actual, closed = frames_of(out, "eyes")
    assert not info["eyes"]["half_rebuilt"] and "kept drawn" in F.describe(info, "eyes")
    assert np.array_equal(actual, drawn)
    assert info["eyes"]["closed_fixed"] > 0 and closed[2, 8] == 9
    assert np.array_equal(info["eyes"]["kept_frames"][0], drawn != window(s, EYE_T))


def test_one_eye_movement_survives_shared_iris_colours():
    # The iris and upper lid share the outline colour. The fraction of
    # interior pixels changing to a new colour is zero even as a lid moves.
    s = lash_sheet()
    win = window(s, EYE_T)
    half, _ = frames_of(s, "eyes")
    win[6, 8:10] = half[6, 8:10] = 1
    half[3, 6:12] = 2
    half[4, 6:12] = 1
    out, info = F.clean_sheet(s, PAL)
    assert not info["eyes"]["half_rebuilt"]
    assert np.array_equal(frames_of(out, "eyes")[0], half)


def test_isolated_eye_noise_does_not_block_repair():
    s = lash_sheet()
    half, _ = frames_of(s, "eyes")
    half[4, [6, 9, 11, 23, 26]] = 1
    out, info = F.clean_sheet(s, PAL)
    assert info["eyes"]["half_rebuilt"]
    assert (frames_of(out, "eyes")[0][5, 6:12] == 1).all()


def test_missing_half_frame_made():
    s = lash_sheet()
    hx, hy = F.EYE_SLOTS[0]
    s[hy:hy + 16, hx:hx + 32] = 0
    out, info = F.clean_sheet(s, PAL)
    assert info["eyes"]["half_rebuilt"], info["eyes"]
    half = frames_of(out, "eyes")[0]
    assert (half != 0).all() and (half[5, 6:12] == 1).all()


def test_lid_over_brow_reverted():
    s = lash_sheet(brow=True)              # paint next to the moving lid: the cleaner keeps it
    out, info = F.clean_sheet(s, PAL)
    closed = frames_of(out, "eyes")[1]
    win = window(out, EYE_T)
    assert info["eyes"]["closed_fixed"] > 0, info["eyes"]
    for x0 in (6, 22):
        assert (closed[2, x0 - 1:x0 + 7] == 9).all(), closed[2]     # brow is back
        assert (closed[7, x0:x0 + 6] == 1).all()                    # lid line kept
        assert (closed[3:7, x0:x0 + 6] == 2).all()                  # lid skin kept
    off, _ = F.clean_sheet(s, PAL, {"blink": False})
    assert (frames_of(off, "eyes")[1][2, 6:12] == 2).all()          # the cleaner alone keeps it
    assert int((closed != win).sum()) > 0


def test_overpaint_fix_needs_lash():
    """A closed frame with no lash covered (nothing that looks like an eye) is left alone."""
    s = add_animation(face_sheet())
    out, info = F.clean_sheet(s, PAL)
    assert info["eyes"]["closed_fixed"] == 0 and not info["eyes"]["half_rebuilt"]
    assert np.array_equal(out, s)


def test_blink_fix_obeys_painted_marks():
    s = lash_sheet(brow=True)
    keep = np.zeros((16, 32), bool)
    keep[2, :] = True                               # 'always keep' the painted brow row
    out, info = F.clean_sheet(s, PAL, {"eyes_keep": keep})
    assert info["eyes"]["closed_fixed"] == 0
    assert (frames_of(out, "eyes")[1][2, 6:12] == 2).all()
    out, info = F.clean_sheet(s, PAL)              # overlay: no 'kept' dot on undone pixels
    assert not info["eyes"]["kept_any"][2, 6:12].any()
    s = lash_sheet()
    drop = np.zeros((16, 32), bool)
    drop[3:6, 6:14] = True                          # 'never keep' over the left eye
    out, info = F.clean_sheet(s, PAL, {"eyes_drop": drop})
    half = frames_of(out, "eyes")[0]
    win = window(out, EYE_T)
    assert info["eyes"]["half_rebuilt"] and (half[drop] == win[drop]).all()
    assert (half[5, 22:28] == 1).all()             # the other eye is still rebuilt


def test_half_rebuilt_with_pupil_darker_than_lash():
    pal = list(PAL) + [(120, 72, 56), (16, 16, 24)]            # 10 brown lash, 11 black pupil
    s = lash_sheet()
    for x0 in (30, 46):
        s[27, x0 - 1:x0 + 7] = 10
        s[29:32, x0 + 2:x0 + 4] = 11
    ex, ey = EYE_T[0] * 8, EYE_T[1] * 8
    for k, (x, y) in enumerate(F.EYE_SLOTS):
        if k == 0:
            s[y:y + 16, x:x + 32] = s[ey:ey + 16, ex:ex + 32]
        else:
            s[y + 7, x + 5:x + 13] = 10
            s[y + 7, x + 21:x + 29] = 10
    out, info = F.clean_sheet(s, pal)
    assert info["eyes"]["half_rebuilt"], info["eyes"]
    half = frames_of(out, "eyes")[0]
    assert (half[3, 6:12] == 2).all() and (half[5, 6:12] == 10).all(), half[2:9, 4:14]


def test_tilted_blink_and_single_visible_eye():
    # Slide one eye six pixels down, then hide either one under hair. A
    # shifting hair highlight next to the visible eye must stay put.
    for hidden in (None, 6, 22):
        s = lash_sheet(half_lid=5)
        for f in [window(s, EYE_T), *frames_of(s, "eyes")]:
            f[8:15, 4:14] = f[2:9, 4:14].copy()
            f[2:8, 4:14] = 2
            if hidden:
                f[:, hidden - 2:hidden + 8] = 5
        expected = s.copy()
        for i, frame in enumerate(frames_of(s, "eyes")):
            frame[1:13, 15 + i] = 6
        out, info = F.clean_sheet(s, PAL, skin_ids=(2, 3, 4))
        assert info["eyes"]["tile"] == EYE_T
        for actual, want in zip(frames_of(out, "eyes"), frames_of(expected, "eyes")):
            assert np.array_equal(actual, want), (hidden, np.argwhere(actual != want))


def test_moving_hair_boundary_does_not_beat_lips():
    s = add_animation(face_sheet())
    for f in [window(s, MOUTH_T), *frames_of(s, "mouth")]:
        f[:, :9] = 5
    expected = s.copy()
    for i, frame in enumerate(frames_of(s, "mouth")):
        frame[:, 1:7] = 6 if i % 2 else 1
        frame[8, 11] = 6 if i == 1 else frame[8, 11]
    out, _ = F.clean_sheet(s, PAL, skin_ids=(2, 3, 4))
    assert np.array_equal(frames_of(out, "mouth"), frames_of(expected, "mouth"))


def test_small_low_contrast_blink_survives():
    s = face_sheet()
    pal = list(PAL) + [(88, 64, 96), (112, 88, 88)]
    win = window(s, EYE_T)
    half, closed = frames_of(s, "eyes")
    for f in (win, half, closed):
        f[8:10, 7:11] = 10
    half[9, 7:11] = 11
    closed[8:10, 7:11] = 11
    out, _ = F.clean_sheet(s, pal)
    assert np.array_equal(frames_of(out, "eyes"), [half, closed])


def test_per_frame_marks_and_final_overlay():
    s = lash_sheet()
    mark = np.zeros((16, 32), bool)
    mark[5, 7] = True
    out, info = F.clean_sheet(s, PAL, {"eyes_0_drop": mark})
    half, closed = frames_of(out, "eyes")
    win = window(out, EYE_T)
    assert info["eyes"]["half_rebuilt"]
    assert half[5, 7] == win[5, 7] and closed[5, 7] != win[5, 7]
    changed = np.stack([half, closed]) != win
    assert np.array_equal(info["eyes"]["kept_frames"], changed)
    assert np.array_equal(info["eyes"]["kept_any"], changed.any(0))
    assert info["eyes"]["kept"] == changed.sum()
    for f in frames_of(s, "mouth"):
        f[5, 7] = 6
    out, _ = F.clean_sheet(s, PAL, {"mouth_drop": mark, "mouth_3_keep": mark})
    for i, f in enumerate(frames_of(out, "mouth")):
        assert (f[5, 7] == 6) == (i == 3)


TESTS = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]

if __name__ == "__main__":
    failed = 0
    t0 = time.perf_counter()
    for fn in TESTS:
        t = time.perf_counter()
        try:
            fn()
            print(f"PASS {fn.__name__} ({time.perf_counter() - t:.2f}s)")
        except Exception:
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"{len(TESTS) - failed}/{len(TESTS)} passed in {time.perf_counter() - t0:.1f}s")
    sys.exit(1 if failed else 0)
