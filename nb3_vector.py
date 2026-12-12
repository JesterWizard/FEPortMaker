"""Minimal vector-style expression previews for the Expression tab.

Draws a schematic face with PIL's vector primitives (polygons, lines, ellipses) from a
preset's drawing spec (nb3_expressions.mock_spec) plus the chosen head turn/tilt/chin
transform. No reference/portrait image is used: the same schematic comes out for every
character, showing only what will change - brow/lid/mouth shape and head direction -
before a paid generation is spent. Typed expressions without a preset show the head
move on a neutral face.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from nb3_expressions import mock_spec

INK = (43, 52, 64)
SKIN = (246, 223, 189)
SKIN_SHADE = (232, 199, 160)
HAIR = (127, 150, 173)
SHIRT = (154, 167, 180)
IRIS = (58, 110, 165)
MOUTH_DARK = (122, 59, 59)
TEETH = (255, 255, 255)
BLUSH = (239, 154, 154)
WATER = (127, 182, 217)

SS = 3          # supersampling for smooth edges


def _transform(turn: str, tilt: str, pitch: str):
    """Local face coords (x right, y down, head roughly -50..50 x -55..60) -> transformed."""
    sy, pshift = 1.0, 0.0
    if pitch == "Chin slightly up":
        sy, pshift = 0.93, -1.5
    elif pitch == "Chin slightly down":
        sy, pshift = 1.05, 1.5
    side = 0            # -1 turn viewer-left, +1 turn viewer-right, 0 none
    near_s, far_s, shift = 1.0, 1.0, 0.0
    if "viewer's left" in turn:
        side = -1
        near_s, far_s, shift = (0.82, 0.64, 4.0) if "Clearer" in turn else (0.90, 0.76, 2.0)
    elif "viewer's right" in turn:
        side = 1
        near_s, far_s, shift = (0.82, 0.64, 4.0) if "Clearer" in turn else (0.90, 0.76, 2.0)
    ang = 0.0
    if "viewer's left" in tilt:
        ang = math.radians(-6)
    elif "viewer's right" in tilt:
        ang = math.radians(6)
    ca, sa = math.cos(ang), math.sin(ang)

    def xf(x, y):
        y = y * sy + pshift
        if side:
            # the far cheek (the side toward which the head turns) narrows; features
            # shift across toward the turn direction
            far = x * side > 0
            x = x * (far_s if far else near_s) + side * shift
        if ang:
            x, y = x * ca - y * sa, x * sa + y * ca
        return x, y

    return xf, side


def render(expression: str = "", turn: str = "As original", tilt: str = "As original",
           pitch: str = "As original", size: int = 510) -> Image.Image:
    """The schematic face for an expression + head position, as an RGBA PIL image."""
    spec = mock_spec(expression) or {"brow": 0, "brow_inner": 0, "lid": 0, "mouth": ("flat", 1), "extra": "none"}
    xf, side = _transform(turn, tilt, pitch)
    scale = (size * SS) / 150.0
    cx = cy = size * SS / 2

    def P(x, y):
        tx, ty = xf(x, y)
        return (cx + tx * scale, cy + ty * scale)

    def poly(pts, **kw):
        return [P(x, y) for x, y in pts]

    im = Image.new("RGBA", (size * SS, size * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    lw = max(2, int(2.2 * scale / SS * 2))

    # shoulders + neck
    d.polygon(poly([(-54, 78), (-34, 60), (-12, 54), (12, 54), (34, 60), (54, 78)]), fill=SHIRT)
    d.polygon(poly([(-10, 38), (10, 38), (10, 62), (-10, 62)]), fill=SKIN_SHADE)
    # head outline: parametric oval tapered at the chin
    pts = []
    for i in range(28):
        t = 2 * math.pi * i / 28
        x, y = 46 * math.cos(t), 56 * math.sin(t) + 3
        if y > 0:
            x *= 1 - 0.28 * (y / 59) ** 2
        pts.append((x, y))
    d.polygon(poly(pts), fill=SKIN)
    d.line(poly(pts + [pts[0]]), fill=INK, width=lw)
    # hair cap with a fringe edge
    hair = [(-47, 14), (-48, -12), (-38, -34), (-18, -48), (6, -52), (28, -46), (42, -32),
            (47, -10), (47, 14)]
    fringe = [(38, -14), (28, -20), (18, -12), (7, -21), (-4, -13), (-15, -22), (-26, -13), (-36, -20)]
    d.polygon(poly(hair + fringe), fill=HAIR)
    d.line(poly(hair + fringe + [hair[0]]), fill=INK, width=lw)

    far_factor = 0.68 if (side and "Clearer" in turn) else (0.82 if side else 1.0)
    gaze_x = -2.0 * side if side else 0.0
    gaze_y = -1.5 if pitch == "Chin slightly up" else (1.5 if pitch == "Chin slightly down" else 0.0)
    lid, lid_asym = spec.get("lid", 0), spec.get("lid_asym", 0)
    brow, brow_inner, brow_asym = spec.get("brow", 0), spec.get("brow_inner", 0), spec.get("brow_asym", 0)

    for sgn, label in ((-1, "viewer-left"), (1, "viewer-right")):
        ex, ey = 19 * sgn, 2
        is_far = side and (sgn == side)
        ew = 15 * (far_factor if is_far else 1.0)
        eye_lid = lid + (lid_asym if sgn < 0 else 0)
        # brow: inner end (near nose) gets brow+brow_inner, outer end gets brow
        by = -11
        p_in = P(ex - sgn * ew * 0.55, by + brow + brow_inner + (brow_asym if sgn < 0 else 0))
        p_mid = P(ex - sgn * ew * 0.1, by + brow + brow_inner * 0.4 + (brow_asym if sgn < 0 else 0) - 0.8)
        p_out = P(ex + sgn * ew * 0.62, by + brow)
        d.line([p_in, p_mid, p_out], fill=INK, width=int(lw * 1.4), joint="curve")
        if eye_lid >= 2:
            # closed happy arc
            arc = [(ex - ew * 0.5 + ew * i / 8, ey + 2.2 * (1 - (i / 4 - 1) ** 2) - 1) for i in range(9)]
            d.line(poly(arc), fill=INK, width=lw, joint="curve")
            continue
        almond = [(ex - ew * 0.5, ey), (ex - ew * 0.2, ey - 3.4), (ex + ew * 0.2, ey - 3.4),
                  (ex + ew * 0.5, ey), (ex + ew * 0.2, ey + 3.2), (ex - ew * 0.2, ey + 3.2)]
        d.polygon(poly(almond), fill=TEETH)
        d.line(poly(almond + [almond[0]]), fill=INK, width=lw)
        ix, iy = P(ex + gaze_x, ey + gaze_y)
        r = 3.0 * scale * (far_factor if is_far else 1.0)
        d.ellipse([ix - r, iy - r * 1.15, ix + r, iy + r * 1.15], fill=IRIS)
        hr = max(1.5, r * 0.38)
        d.ellipse([ix - hr, iy - r * 0.7, ix + hr, iy - r * 0.7 + hr * 2], fill=TEETH)
        if eye_lid:
            # lowered upper lid: skin band + lash line across the top of the eye
            ly = ey - 3.4 + eye_lid * 1.7
            band = [(ex - ew * 0.52, ly - 3), (ex + ew * 0.52, ly - 3), (ex + ew * 0.52, ly), (ex - ew * 0.52, ly)]
            d.polygon(poly(band), fill=SKIN)
            d.line(poly([(ex - ew * 0.52, ly), (ex, ly - 1), (ex + ew * 0.52, ly)]), fill=INK, width=lw)

    # nose: a small angle, following the turn
    nx = -2 if side < 0 else (2 if side > 0 else 0)
    d.line(poly([(nx, 12), (nx - 1, 19), (nx + 2.5, 20)]), fill=INK, width=max(2, lw - 1))

    # mouth
    shape, amt = spec.get("mouth", ("flat", 1))
    mx, my = nx, 34

    def mline(cl, cr, colour=MOUTH_DARK, half=10.0, thick=None):
        pts_m = []
        for i in range(13):
            t = -1 + i / 6
            yo = (cl if t < 0 else cr) * t * t
            pts_m.append((mx + half * t, my + yo))
        d.line(poly(pts_m), fill=colour, width=thick or lw, joint="curve")

    if shape == "flat":
        mline(0, 0)
    elif shape == "tight":
        mline(amt * 1.5, amt * 1.5, half=6.5)
    elif shape == "smile":
        mline(-2.2 * amt, -2.2 * amt)
    elif shape == "frown":
        mline(2.0 * amt, 2.0 * amt)
    elif shape == "smirk":
        mline(0, -2.0 * amt)
    elif shape == "crooked":
        mline(-2.0 * amt, 2.0 * amt)
    elif shape == "wobbly":
        pts_m = [(mx - 10 + i * (20 / 12), my + 1.4 * math.sin(i * 1.05)) for i in range(13)]
        d.line(poly(pts_m), fill=MOUTH_DARK, width=lw, joint="curve")
    elif shape == "grimace":
        mline(1.5, 1.5, INK, half=12, thick=int(lw * 1.5))
        d.line(poly([(mx - 12, my + 1.5), (mx - 12, my + 4)]), fill=INK, width=lw)
        d.line(poly([(mx + 12, my + 1.5), (mx + 12, my + 4)]), fill=INK, width=lw)
    elif shape == "grin":
        band = [(mx - 11, my - 2.2 * amt), (mx + 11, my - 2.2 * amt),
                (mx + 8, my + 2.5), (mx, my + 3.5), (mx - 8, my + 2.5)]
        d.polygon(poly(band), fill=TEETH)
        d.line(poly(band + [band[0]]), fill=INK, width=lw)
        for tx_ in (-5.5, 0, 5.5):
            d.line(poly([(mx + tx_, my - 2.0 * amt + 0.6), (mx + tx_, my + 2.6)]), fill=INK,
                   width=max(1, lw - 1))
    elif shape == "laugh":
        pts_m = [(mx - 12, my - 2), (mx + 12, my - 2)]
        for i in range(1, 12):
            t = i / 12
            pts_m.append((mx + 12 - 24 * t, my - 2 + 11 * math.sin(math.pi * t)))
        d.polygon(poly(pts_m), fill=MOUTH_DARK)
        d.line(poly(pts_m + [pts_m[0]]), fill=INK, width=lw)
        d.polygon(poly([(mx - 10, my - 2), (mx + 10, my - 2), (mx + 8, my + 1.5), (mx - 8, my + 1.5)]),
                  fill=TEETH)
    elif shape == "open_o":
        x0, y0 = P(mx - 3.2, my - 4.5)
        x1, y1 = P(mx + 3.2, my + 4.5)
        d.ellipse([x0, y0, x1, y1], fill=MOUTH_DARK, outline=INK, width=lw)
        hx, hy = P(mx - 1, my - 2)
        r = 1.1 * scale
        d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=TEETH)

    extra = spec.get("extra", "none")
    if extra == "tear":
        for sgn in (-1, 1):
            dx, dy_ = 19 * sgn, 9
            d.polygon(poly([(dx, dy_), (dx - 2, dy_ + 4), (dx, dy_ + 7), (dx + 2, dy_ + 4)]), fill=WATER)
    elif extra == "sweat":
        dx, dy_ = 38, -30
        d.polygon(poly([(dx, dy_), (dx - 3.5, dy_ + 6), (dx, dy_ + 10), (dx + 3.5, dy_ + 6)]), fill=WATER,
                  outline=INK, width=max(1, lw - 1))
    elif extra == "vein":
        dx, dy_ = 37, -20
        for ang_v in (45, 135, 225, 315):
            a = math.radians(ang_v)
            mid = (dx + 4 * math.cos(a), dy_ + 4 * math.sin(a))
            end = (dx + 7 * math.cos(a + 0.5), dy_ + 7 * math.sin(a + 0.5))
            d.line(poly([(dx, dy_), mid, end]), fill=INK, width=lw, joint="curve")
    elif extra == "blush":
        for sgn in (-1, 1):
            x0, y0 = P(26 * sgn - 7, 15)
            x1, y1 = P(26 * sgn + 7, 23)
            d.ellipse([x0, y0, x1, y1], fill=BLUSH)

    return im.resize((size, size), Image.LANCZOS)


def has_preset(expression: str) -> bool:
    return mock_spec(expression) is not None
