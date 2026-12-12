"""Plain-assert tests for fe_preview.py (portrait blink / talk animation).

Run:  .venv/Scripts/python.exe tests/test_fe_preview.py
"""

from __future__ import annotations

import os
import sys
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fe_preview as P  # noqa: E402

BG = (80, 112, 96)


def make_sheet(eye=(4, 3), mouth=(4, 6), seed=1):
    """A random-ish face with eye / mouth frames cut from it at the given tiles, each
    frame changed in its middle (the drawn eyes / mouth) so frames are distinguishable."""
    rng = np.random.default_rng(seed)
    s = np.zeros((112, 128, 4), np.uint8)
    s[..., :3] = BG
    s[..., 3] = 255
    pal = rng.integers(0, 256, (15, 3), dtype=np.uint8)
    face = pal[rng.integers(0, 15, (80, 96))]
    s[:80, :96, :3] = face

    def frame_from(tx, ty, mark):
        f = s[ty * 8:ty * 8 + 16, tx * 8:tx * 8 + 32].copy()
        f[5:11, 10:22, :3] = mark
        return f

    for i, (x, y) in enumerate(P.EYE_SLOTS):
        s[y:y + 16, x:x + 32] = frame_from(*eye, (10 + i, 0, 0))
    for n in range(6):
        x, y = P.mouth_slot(n)
        s[y:y + 16, x:x + 32] = frame_from(*mouth, (0, 20 + n, 0))
    s[16:48, 96:128, :3] = (1, 2, 3)
    return s


def test_layout_and_split():
    s = make_sheet()
    p = P.split_sheet(s)
    assert p.face.shape == (80, 96, 4)
    assert len(p.eyes) == 2 and len(p.mouths) == 6
    assert p.mini.shape == (32, 32, 4) and (p.mini[..., :3] == (1, 2, 3)).all()
    assert [P.mouth_slot(n) for n in range(6)] == [(0, 80), (32, 80), (64, 80), (0, 96), (32, 96), (64, 96)]
    try:
        P.split_sheet(np.zeros((80, 96, 4), np.uint8))
    except ValueError:
        pass
    else:
        raise AssertionError("wrong size accepted")
    # RGB input works too
    assert P.split_sheet(s[..., :3]).face.shape == (80, 96, 4)


def test_mouth_mapping_matches_creation_kit():
    # engine frames 3..8 are sheet mouths 0..5; preview MOUTH_FRAME = [[0,7,6],[5,4,3]]
    kit = ((0, 7, 6), (5, 4, 3))
    for s in range(2):
        for m in range(3):
            f = kit[s][m]
            want = None if f == 0 else f - 3
            assert P.MOUTH_SLOT[s][m] == want, (s, m)


def test_detect_boxes():
    for eye, mouth in (((4, 3), (4, 6)), ((2, 1), (5, 7)), ((0, 0), (8, 8))):
        p = P.split_sheet(make_sheet(eye, mouth))
        d = P.detect_boxes(p)
        assert d["eyes"][:2] == eye and d["eyes"][3], (eye, d)
        assert d["mouth"][:2] == mouth and d["mouth"][3], (mouth, d)
        assert d["eyes"][2] > 0.8 and d["mouth"][2] > 0.8


def test_detect_blank_frames_fall_back():
    s = make_sheet()
    s[48:80, 96:128, :3] = BG          # no eye frames
    s[80:112, :96, :3] = BG            # no mouth frames
    p = P.split_sheet(s)
    assert all(P.is_blank(f) for f in p.eyes) and all(P.is_blank(f) for f in p.mouths)
    d = P.detect_boxes(p)
    assert d["eyes"] == (*P.DEFAULT_EYE, 0.0, False)
    assert d["mouth"] == (*P.DEFAULT_MOUTH, 0.0, False)
    assert P.match_score(p.face, p.eyes, 4, 3) == 0.0


def test_detect_not_fooled_by_nearly_empty_frames():
    """Review repro: background-heavy frames must not 'match' an empty corner of the face."""
    a = make_sheet(eye=(3, 3), mouth=(3, 5))
    a[:80, :12, :3] = a[:80, 64:96, :3] = BG
    a[:8, :96, :3] = a[72:80, :96, :3] = BG
    bg = tuple(int(v) for v in a[0, 0, :3])
    good = P.detect_boxes(P.split_sheet(a), bg)
    assert good["eyes"][:2] == (3, 3) and good["mouth"][:2] == (3, 5), good
    b = a.copy()
    b[48:64, 96:128, :3] = bg                 # half-eye slot: background + one stray pixel
    b[56, 112, :3] = 0
    for n in range(3):                        # three mouth slots likewise
        x, y = P.mouth_slot(n)
        b[y:y + 16, x:x + 32, :3] = bg
        b[y + 8, x + 16, :3] = 0
    for use_bg in (bg, None):                 # None -> guessed from the face edges
        d = P.detect_boxes(P.split_sheet(b), use_bg)
        assert d["eyes"][:2] == (3, 3) and d["mouth"][:2] == (3, 5), (use_bg, d)
    p = P.split_sheet(b)
    assert P.is_blank(p.eyes[0], bg) and not P.is_blank(p.eyes[1], bg)
    # frames holding only the changed pixels: never confidently at the empty corner
    c = a.copy()
    pa = P.split_sheet(a)
    for (x, y), f in zip(P.EYE_SLOTS, pa.eyes):
        w = pa.face[24:40, 24:56]
        keep = (f != w).any(-1)
        c[y:y + 16, x:x + 32][~keep, :3] = bg
    d = P.detect_boxes(P.split_sheet(c), bg)
    assert d["eyes"][:2] != (8, 0) or not d["eyes"][3], d
    assert P.guess_background(pa) == bg


def test_composite():
    s = make_sheet()
    p = P.split_sheet(s)
    eye, mouth = (4, 3), (4, 6)
    base = P.composite(p, eye, mouth, 0, 0, 0)
    assert np.array_equal(base, p.face)          # plain, closed mouth, open eyes = the face
    assert base is not p.face
    # closed eyes + smile open mouth
    c = P.composite(p, eye, mouth, 2, 1, 2)
    assert np.array_equal(c[24:40, 32:64], p.eyes[1])
    assert np.array_equal(c[48:64, 32:64], p.mouths[0])
    outside = np.ones((80, 96), bool)
    outside[24:40, 32:64] = False
    outside[48:64, 32:64] = False
    assert np.array_equal(c[outside], p.face[outside])
    # half eyes + plain half mouth uses mouth 4; smile closed uses mouth 2
    c = P.composite(p, eye, mouth, 1, 0, 1)
    assert np.array_equal(c[24:40, 32:64], p.eyes[0]) and np.array_equal(c[48:64, 32:64], p.mouths[4])
    c = P.composite(p, eye, mouth, 0, 1, 0)
    assert np.array_equal(c[48:64, 32:64], p.mouths[2]) and np.array_equal(c[24:40, 32:64], p.face[24:40, 32:64])
    # eyes go over the mouth when boxes overlap
    c = P.composite(p, (4, 5), (4, 6), 2, 0, 2)
    assert np.array_equal(c[40:56, 32:64], p.eyes[1])


def test_tick_sequences():
    assert len(P.BLINK) == 162 and len(P.TALK) == 24
    seq = P.tick_sequence("open", "closed", False, False)
    assert seq == [(0, 0, 0)]
    seq = P.tick_sequence("blink", "closed", True, False)
    assert len(seq) == 162 and seq[150] == (1, 1, 0) and seq[155] == (2, 1, 0) and seq[0] == (0, 1, 0)
    seq = P.tick_sequence("half", "talk", False, False)
    assert len(seq) == 24 and [st[2] for st in seq[::6]] == [0, 1, 2, 1] and all(st[0] == 1 for st in seq)
    seq = P.tick_sequence("blink", "talk", False, False)
    assert len(seq) == 162 * 24 // 6          # lcm(162, 24) = 648
    assert seq[150] == (1, 0, P.TALK[150 % 24])
    dyn = P.tick_sequence("closed", "open", True, True)   # dynamic ignores the other settings
    assert len(dyn) == 6 * 240
    assert dyn[0] == (0, 0, 0) and dyn[30 + 12] == (0, 0, 2)
    assert dyn[200] == (1, 0, 0) and dyn[205] == (2, 0, 0)       # open eyes blink at t=200
    assert dyn[240] == (0, 1, 0)                                 # scene 2 smiles
    assert dyn[480 + 100][0] == 1 and dyn[480 + 202] == (2, 1, 0) and dyn[480 + 206] == (1, 1, 0)
    assert all(st[0] == 2 for st in dyn[960:1440])               # closed scenes stay closed
    assert {st[1] for st in dyn[960:1200]} == {0} and {st[1] for st in dyn[1200:]} == {1}
    assert all(st[2] == 0 for st in dyn[150:240])                # rests after talking
    assert dyn[211] == (1, 0, 0) and dyn[212] == (0, 0, 0) and dyn[239] == (0, 0, 0)  # eyes reopen
    assert dyn[240 + 230] == (0, 1, 0)


def test_runs_and_describe():
    r = P.runs([(0, 0, 0)] * 3 + [(1, 0, 0)] + [(0, 0, 0)] * 2)
    assert r == [((0, 0, 0), 3), ((1, 0, 0), 1), ((0, 0, 0), 2)]
    assert sum(t for _, t in P.runs(P.tick_sequence("blink", "talk", False, False))) == 648
    assert "smiling" in P.describe((2, 1, 2)) and "eyes closed" in P.describe((2, 1, 2))


def test_see_through():
    img = np.zeros((2, 2, 4), np.uint8)
    img[..., :3] = BG
    img[..., 3] = 255
    img[0, 0] = (9, 9, 9, 255)
    img[1, 1] = (5, 5, 5, 0)
    out = P.see_through(img, BG, (1, 2, 3))
    assert tuple(out[0, 0]) == (9, 9, 9, 255)
    assert tuple(out[0, 1]) == (1, 2, 3, 255) and tuple(out[1, 1]) == (1, 2, 3, 255)
    assert tuple(img[0, 1, :3]) == BG          # input untouched


def test_step_across_distinct_poses():
    seq = P.tick_sequence("blink", "closed", False, False)
    assert P.step_tick(seq, 7, 1) == 150
    assert P.step_tick(seq, 150, -1) == 149
    assert P.step_tick(seq, 0, -1) == len(seq) - 1
    assert P.step_tick(seq, len(seq) - 1, 1) == 0
    assert P.step_tick([seq[0]], 720, 1) == 0


def test_highlight_is_display_only():
    face = np.full((80, 96, 4), 255, np.uint8)
    frame = face.copy()
    frame[7, 8, :3] = 0
    marked = P.highlight_changes(frame, face)
    assert np.any(marked != frame, axis=2).sum() == 1
    assert marked[7, 8, 0] > 0 and frame[7, 8, 0] == 0


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}")
            traceback.print_exc()
    print(f"{len(tests) - failed}/{len(tests)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
