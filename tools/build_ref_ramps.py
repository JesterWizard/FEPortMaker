"""Build data/ref_ramps.json from the community reference sheets in data/refs/.

Sources (by Blade, "For Spriters"):
  data/refs/blade_hair.png  "Blade's Hair Color Reference" - 225 hair swatches, each the
      same 32x22 hair drawing in 3 hair shades + outline #382040 on a teal backdrop.
      Top block: 5 rows x 37 columns (x = 6 + 33*c, y = 3 + 23*r);
      bottom block (whites, greys, browns): 5 rows x 8 columns (x = 11 + 33*c, y = 133 + 23*r).
      Labelled bladehair-rRR-cCC with the bottom block as rows 6-10.
  data/refs/blade_skin.png  "Dark & Tan Skin Tone Examples" - 35 86x90 body tiles, each with a
      white strip of 5 swatch dots (light -> dark) at tile y+76..y+90.
      Tiles at x = 20 + 98*c, y = 70 + 108*r (4 rows x 9 columns, the last row has 8).
      Labelled bladeskin-rRR-cCC.

Every hair tile follows the same line art, so the three shades are read with a template
taken from the first tile (pixel classes dark / mid / light): each shade is the most common
colour of its class in that tile, which is robust against the slightly noisy (resampled)
tiles of the sheet. Skin ramps are read from the swatch dots.

Colours are kept exactly as drawn on the sheets (some are not multiples of 8, as GBA colours
are; the game rounds them down to 5 bits per channel).

Run:  .venv/Scripts/python.exe tools/build_ref_ramps.py
"""

from __future__ import annotations

import json
import os
import sys
from collections import Counter

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fe_image as E  # noqa: E402

HAIR_SHEET = "refs/blade_hair.png"
SKIN_SHEET = "refs/blade_skin.png"
OUT = os.path.join(ROOT, "data", "ref_ramps.json")

OUTLINE = (56, 32, 64)            # #382040, the outline on both sheets
HAIR_TILE = (32, 22)
SKIN_TILE = (86, 90)


def hx(c) -> str:
    return "#%02X%02X%02X" % tuple(int(v) for v in c)


def L(c) -> float:
    return float(E._to_lab(np.array(c, np.uint8))[0])


def hair_tiles():
    for r in range(5):
        for c in range(37):
            yield r + 1, c + 1, 6 + 33 * c, 3 + 23 * r
    for r in range(5):
        for c in range(8):
            yield r + 6, c + 1, 11 + 33 * c, 133 + 23 * r


def skin_tiles():
    for r in range(4):
        for c in range(9 if r < 3 else 8):
            yield r + 1, c + 1, 20 + 98 * c, 70 + 108 * r


def build_hair(path: str):
    a = np.asarray(Image.open(path).convert("RGBA")).astype(int)
    tw, th = HAIR_TILE
    x0, y0 = 6, 3                                   # first tile: clean 8-colour reference
    t0 = a[y0:y0 + th, x0:x0 + tw, :3]
    counts = Counter(map(tuple, t0.reshape(-1, 3).tolist()))
    # the three hair shades are the three most common colours that are not backdrop/outline
    backdrop = tuple(int(v) for v in t0[0, 0])
    shades = [c for c, _ in counts.most_common() if c not in (backdrop, OUTLINE)][:3]
    assert len(shades) == 3 and all(counts[c] >= 100 for c in shades), counts
    shades.sort(key=L)                              # dark -> light
    tmpl = np.full((th, tw), -1)
    for k, c in enumerate(shades):
        tmpl[(t0 == c).all(-1)] = k
    portraits, ramps, problems = [], [], []
    for row, col, x, y in hair_tiles():
        t = a[y:y + th, x:x + tw]
        assert (t[..., 3] > 0).all(), ("hair tile not opaque", row, col)
        t = t[..., :3]
        cols, pixels = [], 0
        for k in range(3):
            px = t[tmpl == k]
            c, n = Counter(map(tuple, px.tolist())).most_common(1)[0]
            if n < 0.3 * len(px):                   # very noisy class -> median
                c = tuple(int(round(v)) for v in np.median(px, 0))
            spread = np.abs(px - np.array(c)).max(1)
            if (spread > 24).mean() > 0.05:
                problems.append((row, col, k, float((spread > 24).mean())))
            cols.append(c)
            pixels += len(px)
        cols.sort(key=L)
        pid = f"bladehair-r{row:02d}-c{col:02d}"
        portraits.append({"id": pid, "row": row, "col": col, "x": x, "y": y, "w": tw, "h": th,
                          "sheet": HAIR_SHEET, "source": "blade", "kind": "hair",
                          "palette": [hx(OUTLINE)] + [hx(c) for c in cols]})
        ramps.append({"id": f"{pid}-hair", "portrait": pid, "role": "hair", "source": "blade",
                      "colors": [hx(c) for c in cols], "pixels": int(pixels), "uses": 1})
    return portraits, ramps, problems


def build_skin(path: str):
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    tw, th = SKIN_TILE
    portraits, ramps, problems = [], [], []
    for row, col, x, y in skin_tiles():
        line = a[y + 83, x:x + tw]                  # centre row of the swatch strip
        runs, i = [], 0
        while i < tw:
            s = i
            while i < tw and (line[i] == line[s]).all():
                i += 1
            c = tuple(int(v) for v in line[s])
            if c != (255, 255, 255):
                runs.append((c, i - s))
        dots = [c for c, n in runs if n >= 6]
        if len(dots) != 5 or len(set(dots)) != 5:
            problems.append((row, col, runs))
            continue
        cols = sorted(dots, key=L)                  # dark -> light
        pid = f"bladeskin-r{row:02d}-c{col:02d}"
        body = a[y:y + 76, x:x + tw]
        pixels = int(sum(((body == c).all(-1)).sum() for c in cols))
        portraits.append({"id": pid, "row": row, "col": col, "x": x, "y": y, "w": tw, "h": th,
                          "sheet": SKIN_SHEET, "source": "blade", "kind": "skin",
                          "palette": [hx(OUTLINE)] + [hx(c) for c in cols]})
        ramps.append({"id": f"{pid}-skin", "portrait": pid, "role": "skin", "source": "blade",
                      "colors": [hx(c) for c in cols], "pixels": pixels, "uses": 1})
    return portraits, ramps, problems


def dedupe(ramps):
    """Identical swatches (the sheets repeat a few) become one ramp with uses = count."""
    out, seen = [], {}
    for r in ramps:
        sig = tuple(r["colors"])
        if sig in seen:
            first = out[seen[sig]]
            first["uses"] += 1
            first.setdefault("also", []).append(r["portrait"])
            continue
        seen[sig] = len(out)
        out.append(r)
    return out


def main() -> int:
    data = os.path.join(ROOT, "data")
    hp, hr, hprob = build_hair(os.path.join(data, HAIR_SHEET))
    sp, sr, sprob = build_skin(os.path.join(data, SKIN_SHEET))
    for p in hprob:
        print("hair: noisy shade", p)
    for p in sprob:
        print("skin: unreadable swatch strip", p)
    hr2, sr2 = dedupe(hr), dedupe(sr)
    out = {
        "version": 1,
        "refs": {
            "blade": {
                "label": "Blade's references",
                "credit": "Hair Color Reference and Dark & Tan Skin Tone Examples compiled by Blade "
                          "(skin body by AK), shared 'For Spriters'",
                "outline": hx(OUTLINE),
                "portraits": hp + sp,
                "ramps": hr2 + sr2,
            }
        },
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"hair: {len(hp)} swatches -> {len(hr2)} ramps; skin: {len(sp)} swatches -> {len(sr2)} ramps")
    print("wrote", OUT, os.path.getsize(OUT), "bytes")
    return 1 if sprob else 0


if __name__ == "__main__":
    sys.exit(main())
