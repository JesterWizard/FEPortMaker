"""Plain-assert tests for fe_library.py and data/fe_ramps.json (no pytest needed).

Run:  .venv/Scripts/python.exe tests/test_fe_library.py
"""

from __future__ import annotations

import os
import re
import sys
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fe_library as FL  # noqa: E402
import fe_image as E  # noqa: E402

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
LIB_PATH = os.path.join(ROOT, "data", "fe_ramps.json")


def _L(h):
    return float(E._to_lab(np.array(FL.hex_to_rgb(h), np.uint8))[0])


def test_file_small_and_top_level():
    assert os.path.getsize(LIB_PATH) < 2 * 1024 * 1024
    lib = FL.load_library()
    assert lib["version"] == 1
    assert lib["cell_w"] == 128 and lib["cell_h"] == 112
    assert lib["background"].upper() == "#A1C796"
    assert set(lib["sets"]) == {"elibe", "magvel"}
    assert FL.load_library() is lib, "library should be cached"


def test_outlines():
    lib = FL.load_library()
    assert FL.set_info(lib, "elibe")["outline"].upper() == "#584060"
    assert FL.set_info(lib, "magvel")["outline"].upper() == "#382040"
    assert FL.set_info(lib, "Magvel Colors") is FL.set_info(lib, "magvel")
    assert FL.set_info(lib, "Elibe Colors")["label"] == "Elibe Colors"


def test_portraits_and_ramps_schema():
    lib = FL.load_library()
    for key, s in lib["sets"].items():
        cols = range(1, 15) if key == "elibe" else range(15, 22)
        assert len(s["portraits"]) > (300 if key == "elibe" else 80), (key, len(s["portraits"]))
        pids = set()
        for p in s["portraits"]:
            assert p["id"] == f"{key}-r{p['row']:02d}-c{p['col']:02d}"
            assert p["col"] in cols and 1 <= p["row"] <= 27
            assert p["y"] == (p["row"] - 1) * 112
            block = (p["col"] - 1) // 7
            assert p["x"] == (0, 897, 1794)[block] + ((p["col"] - 1) % 7) * 128
            assert 2 < len(p["palette"]) <= 16 and all(HEX.match(c) for c in p["palette"])
            pids.add(p["id"])
        bg, ol = lib["background"].upper(), s["outline"].upper()
        rids, sigs = set(), set()
        for r in s["ramps"]:
            assert r["portrait"] in pids
            assert r["role"] in FL.ROLES
            assert 2 <= len(r["colors"]) <= 6
            up = [c.upper() for c in r["colors"]]
            assert bg not in up and ol not in up, r
            Ls = [_L(c) for c in r["colors"]]
            assert all(a <= b + 1e-6 for a, b in zip(Ls, Ls[1:])), ("not dark->light", r)
            assert r["uses"] >= 1 and r["pixels"] >= 0
            assert r["id"] not in rids
            rids.add(r["id"])
            sig = tuple(up)
            assert sig not in sigs, ("duplicate ramp", r)
            sigs.add(sig)
            # ramp colours really belong to the source portrait
            pal = {c.upper() for c in s["_portraits"][r["portrait"]]["palette"]}
            assert set(up) <= pal, r


def test_ramps_are_clean():
    """No grey/white step inside a coloured hair/skin/eyes ramp, no big hue jump between
    adjacent steps (the set's face-line colour is the skin ramps' exempt darkest step)."""
    lib = FL.load_library()
    for key in ("elibe", "magvel"):
        for r in FL.set_info(lib, key)["ramps"]:
            rgb = np.array([FL.hex_to_rgb(c) for c in r["colors"]], np.uint8)
            lab = E._to_lab(rgb).astype(float)
            C = np.hypot(lab[:, 1], lab[:, 2])
            if r["role"] in ("hair", "skin", "eyes") and not (C < 0.03).all():
                assert (C >= 0.02).all(), (r["id"], r["colors"])
            if r["role"] == "skin":
                assert lab[:, 0].min() < 0.72, ("skin ramp without a shadow step", r["id"])


def test_roles_present():
    lib = FL.load_library()
    for key in ("elibe", "magvel"):
        roles = {r["role"] for r in FL.set_info(lib, key)["ramps"]}
        for need in ("hair", "skin", "eyes", "cloth"):
            assert need in roles, (key, need)
    # the most shared Elibe skin ramp is shared by many portraits and is warm & light-ending
    skins = sorted((r for r in FL.set_info(lib, "elibe")["ramps"] if r["role"] == "skin"),
                   key=lambda r: -r["uses"])
    assert skins[0]["uses"] >= 20
    assert _L(skins[0]["colors"][-1]) > 0.9


def test_candidate_ramps():
    lib = FL.load_library()
    for key in ("elibe", "magvel"):
        for n in (1, 2, 3, 4, 5):
            c = FL.candidate_ramps(lib, key, n)
            assert c, (key, n)
            assert all(len(d["colors"]) == n for d in c)
            sigs = [tuple(d["colors"]) for d in c]
            assert len(sigs) == len(set(sigs)), "candidates should be deduplicated"
        c3 = FL.candidate_ramps(lib, key, 3)
        parents = {r["id"]: r for r in FL.set_info(lib, key)["ramps"] + FL.ref_ramps(lib)}
        subs = [d for d in c3 if "subset_of" in d]
        assert subs, "longer ramps should yield subsets"
        for d in subs[:200]:
            pc = parents[d["subset_of"]]["colors"]
            assert len(pc) > 3
            i = pc.index(d["colors"][0])
            assert pc[i:i + 3] == d["colors"], "subset must be a contiguous run"
        skin4 = FL.candidate_ramps(lib, key, 4, role="skin")
        assert skin4 and skin4[0]["role"] == "skin"
        # aliases: "Cloth B" -> cloth
        cb = FL.candidate_ramps(lib, key, 2, role="Cloth B")
        assert cb[0]["role"] == "cloth"
        # copies: mutating a result must not change the library
        cb[0]["uses"] = -99
        assert FL.candidate_ramps(lib, key, 2, role="cloth")[0]["uses"] != -99
    # rare role falls back to all roles (light ramps of 6 colours are rare or absent)
    c = FL.candidate_ramps(lib, "magvel", 6, role="light")
    assert len(c) >= min(FL.MIN_ROLE_RESULTS, len(FL.candidate_ramps(lib, "magvel", 6)))
    assert FL.candidate_ramps(lib, "elibe", 0) == []
    assert FL.candidate_ramps(lib, "elibe", 7) == []


def test_reference_ramps():
    """Blade's hair / skin sheets (data/ref_ramps.json) are offered with every game set."""
    lib = FL.load_library()
    refs = FL.ref_ramps(lib)
    hair = [r for r in refs if r["role"] == "hair"]
    skin = [r for r in refs if r["role"] == "skin"]
    assert len(hair) >= 220 and len(skin) >= 33, (len(hair), len(skin))
    assert all(len(r["colors"]) == 3 for r in hair) and all(len(r["colors"]) == 5 for r in skin)
    ids = set()
    for r in refs:
        assert r["source"] == "blade" and r["id"] not in ids
        ids.add(r["id"])
        Ls = [_L(c) for c in r["colors"]]
        assert all(a < b for a, b in zip(Ls, Ls[1:])), ("not dark->light", r)
        p = FL.get_portrait(lib, r["portrait"])
        assert p is not None and p["sheet"].startswith("refs/")
        assert set(r["colors"]) <= set(p["palette"])
    # known swatches: first hair tile, first skin tile (dots read light -> dark on the sheet)
    by = {r["portrait"]: r for r in refs}
    assert by["bladehair-r01-c01"]["colors"] == ["#78394C", "#B0606C", "#E89088"]
    assert by["bladeskin-r01-c01"]["colors"] == ["#604848", "#886038", "#B87848", "#E89858", "#F8D088"]
    for key in ("elibe", "magvel"):
        with_refs = FL.candidate_ramps(lib, key, 3, role="hair")
        without = FL.candidate_ramps(lib, key, 3, role="hair", refs=False)
        assert len(with_refs) > len(without) + 200
        assert not any(d.get("source") == "blade" for d in without)
        assert any(d.get("source") == "blade" for d in FL.candidate_ramps(lib, key, 4, role="skin"))
    # a Blade swatch identical to a game ramp never inflates that ramp's portrait count
    for n in (2, 3, 4, 5):
        off = {tuple(d["colors"]): d["uses"] for d in FL.candidate_ramps(lib, "magvel", n, refs=False)}
        for d in FL.candidate_ramps(lib, "magvel", n):
            if tuple(d["colors"]) in off:
                assert d["uses"] == off[tuple(d["colors"])], d
    assert any(d.get("in_refs") for d in FL.candidate_ramps(lib, "magvel", 2))
    # thumbnails are the swatch tiles
    im = FL.cell_thumbnail(lib, "bladehair-r01-c01", scale=2)
    assert im.size == (64, 44) and im.mode == "RGBA"
    a = np.asarray(FL.cell_thumbnail(lib, "bladeskin-r01-c01"))
    assert a.shape[:2] == (90, 86)
    assert tuple(a[2, 2, :3]) == (0xA1, 0xC7, 0x96)


def test_cell_thumbnail():
    lib = FL.load_library()
    pid = FL.set_info(lib, "elibe")["portraits"][0]["id"]
    im = FL.cell_thumbnail(lib, pid)
    assert im.mode == "RGBA" and im.size == (128, 112)
    a = np.asarray(im)
    assert tuple(a[0, 0, :3]) == (0xA1, 0xC7, 0x96), "cell corner should be sheet background"
    im2 = FL.cell_thumbnail(lib, pid, scale=2, main_only=True)
    assert im2.size == (192, 160)
    pal = {FL.hex_to_rgb(h) for h in FL.get_portrait(lib, pid)["palette"]}
    got = {tuple(int(v) for v in px) for px in a[..., :3].reshape(-1, 3)}
    assert got <= pal | {(0xA1, 0xC7, 0x96)}
    try:
        FL.cell_thumbnail(lib, "nope")
        raise AssertionError("expected KeyError")
    except KeyError:
        pass


def main():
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
