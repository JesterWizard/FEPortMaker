"""GBA Fire Emblem portrait engine (no GUI code).

Turns a square AI "fake pixel art" render that already contains the full GBA
FE portrait insertion layout into a 128x112 portrait with game ramps,
sampled colours or a source palette. GBA output uses 16 slots.

Pipeline
    downscale_portrait   fixed 128x128 grid, centre-weighted dominant vote per
                         cell, bottom 16 rows cut -> (112,128,4)
    PortraitProject      roles (hair, skin, eyes, cloth...) each own a pixel
                         mask on the small image and a real ramp of `count`
                         colours; render() maps every pixel to the palette
                         [background, outline, *ramps]. Custom engines can
                         use a larger indexed palette or an RGB PNG.

All colour maths is OKLab (fe_image._to_lab).  0.02 ~ just noticeable.
"""

from __future__ import annotations

import base64
import math
import os
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np

import fe_image as E
import fe_frames

OUT_W, OUT_H, GRID = 128, 112, 128
MAX_COLORS = 16
INDEXED_MAX = 256
MAX_RAMP = 6                      # longest ramp the library holds

DEFAULT_ROLES = [("hair", 3), ("skin", 4), ("eyes", 2), ("cloth_a", 3), ("cloth_b", 2)]

ROLE_LABELS = {
    "hair": "Hair", "skin": "Skin", "eyes": "Eyes",
    "cloth_a": "Cloth A", "cloth_b": "Cloth B", "cloth_c": "Cloth C",
    "accent": "Accent/Metal", "metal": "Accent/Metal", "light": "Shared light",
}
# our role name -> library role tag(s) that count as a "native" match
ROLE_LIBRARY = {
    "hair": ("hair",), "skin": ("skin",), "eyes": ("eyes",),
    "cloth_a": ("cloth", "metal", "light"), "cloth_b": ("cloth", "metal", "light"),
    "cloth_c": ("cloth", "metal", "light"),
    "accent": ("metal", "other"), "metal": ("metal", "other"),
    "light": ("light",),
}
ROLE_MISMATCH_PENALTY = {"eyes": 0.02, "light": 0.02}    # default _DEFAULT_PENALTY
_DEFAULT_PENALTY = 0.05               # other-role ramps rank below same-role ones
_USES_BONUS = 0.004               # score -= this * log1p(uses)
_AB_WEIGHT = 1.0                  # a/b (hue, chroma) weight vs L when scoring ramps
# reference ramps (Blade's sheets) are hair / skin material: used for another role they rank a
# little lower, so game cloth / eye ramps stay in view and win unless clearly worse
_REF_OTHER_ROLE_PENALTY = 0.015
# a ramp whose darkest shade is darker than the set's outline inverts the outline contrast
# (Blade's ramps are drawn for the dark FE8 outline #382040; Elibe's is the lighter #584060):
# score += this * how far (OKLab L) the darkest shade is below the outline, minus a margin
_BELOW_OUTLINE_WEIGHT = 0.5
_BELOW_OUTLINE_MARGIN = 0.02

# GBA FE insertion layout inside the 128x112 cell: (x0, y0, x1, y1)
MAIN_BOX = (0, 0, 96, 80)          # main portrait
MINI_BOX = (96, 16, 128, 48)       # 32x32 map/mini portrait
EYE_BOX = (96, 48, 128, 80)        # eye animation frames
MOUTH_BOX = (0, 80, 96, 112)       # 3x2 mouth frames (mostly face skin)

BG_TOL = 0.06                     # bg-like if within this of the source bg...
BG_TOL_ANY = 0.03                 # ...and border-connected, or this close anywhere
DEFAULT_BG = (0xA1, 0xC7, 0x96)
_SEED = 12345


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _hex(c) -> str:
    return "#%02X%02X%02X" % tuple(int(v) for v in c[:3])


def _rgb(h) -> tuple[int, int, int]:
    if isinstance(h, str):
        s = h.lstrip("#")
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    return tuple(int(v) for v in h[:3])


def _lab(colors) -> np.ndarray:
    a = np.array([_rgb(c) for c in colors], np.uint8).reshape(-1, 3)
    return E._to_lab(a).astype(np.float64)


@dataclass(frozen=True)
class OriginalPalette:
    name: str
    colors: tuple[tuple[int, int, int], ...]
    omitted: tuple[tuple[int, int, int], ...] = ()
    # Keep the original order independently from the GBA selection. Even
    # when we start in GBA mode the source file need never be opened again.
    full_colors: tuple[tuple[int, int, int], ...] = ()

    def __post_init__(self):
        if not 2 <= len(self.colors) <= MAX_COLORS:
            raise ValueError("Choose a portrait with a background and at least one foreground colour.")

    def for_output(self, custom_engine):
        if custom_engine:
            return self.full_colors or self.colors + self.omitted
        return self.colors


def read_original_palette(path: str) -> OriginalPalette:
    """Keep used indexed colours in file order, including exact non-GBA RGB values."""
    from PIL import Image
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
        # A 128x128 source sheet can have a distinct colour at every pixel.
        entries = rgba.getcolors(maxcolors=GRID * GRID)
        if entries is None:
            raise ValueError("Too many colours. Choose the original pixel-art portrait PNG.")
        counts = {}
        transparent = None
        for count, (r, g, b, a) in entries:
            rgb = (r, g, b)
            if a < 128:
                transparent = rgb
            else:
                counts[rgb] = counts.get(rgb, 0) + count
        if im.mode == "P":
            table = im.getpalette()
            order = [tuple(table[i:i+3]) for i in range(0, len(table), 3)]
            colors = list(dict.fromkeys(c for c in order if c in counts))
        else:
            colors = sorted(counts, key=lambda c: (sum(c), c))
        if transparent is not None:
            bg = transparent
            if bg in counts:  # transparent black and opaque black often coexist
                r, g, b = DEFAULT_BG
                for i in range(len(counts) + 1):
                    bg = (r, g ^ (i >> 8), b ^ (i & 255))
                    if bg not in counts:
                        break
        else:
            corner = rgba.getpixel((0, 0))[:3]
            bg = colors[0] if im.mode == "P" else corner
            # Some editors sort indexed PNGs by brightness. Trust a nonzero
            # background slot when the corner and dominant border agree.
            if bg != corner and E.detect_background(np.asarray(rgba))["color"] == corner:
                bg = corner
            colors.remove(bg)
        # Reserve slot zero. Drop the least-used shades first, preserving the
        # remaining order even when a heavily used highlight is the last entry.
        keep = set(sorted(colors, key=counts.get, reverse=True)[:MAX_COLORS - 1])
        omitted = tuple(c for c in colors if c not in keep)
        return OriginalPalette(os.path.basename(path), (bg, *(c for c in colors if c in keep)),
                               omitted, (bg, *colors) if omitted else ())


def _hue_deg(lab: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0


def _hue_diff(h1, h2):
    d = np.abs(np.asarray(h1) - np.asarray(h2)) % 360.0
    return np.minimum(d, 360.0 - d)


def _layout_box(x: int, y: int):
    """The insert-layout box (MAIN/MINI/EYE/MOUTH) holding small pixel (x, y), or None."""
    for b in (MAIN_BOX, MINI_BOX, EYE_BOX, MOUTH_BOX):
        if b[0] <= x < b[2] and b[1] <= y < b[3]:
            return b
    return None


def _box_mask(box, shape=(OUT_H, OUT_W)) -> np.ndarray:
    m = np.zeros(shape, bool)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = True
    return m


def _kmeans(lab: np.ndarray, k: int, w: np.ndarray | None = None, iters: int = 30,
            restarts: int = 7):
    """Deterministic weighted k-means (engine helpers): one lightness-quantile
    start plus `restarts` k-means++ starts, lowest weighted SSE wins.  Returns
    (centres, labels) with centres sorted dark->light; k is capped by the
    number of points."""
    lab = np.asarray(lab, np.float64).reshape(-1, 3)
    if w is None:
        w = np.ones(len(lab))
    k = int(max(1, min(k, len(lab))))
    w = np.asarray(w, np.float64)
    inits = []
    # ramp-shaped data: seeds at weighted lightness quantiles are usually best
    o = np.argsort(lab[:, 0], kind="stable")
    cw = np.cumsum(w[o]) / max(w.sum(), 1e-12)
    q = np.searchsorted(cw, (np.arange(k) + 0.5) / k).clip(0, len(lab) - 1)
    inits.append(lab[o[q]])
    rng = np.random.default_rng(_SEED)
    for _ in range(restarts):          # plus several k-means++ restarts
        c = E._kmeans_pp(lab, w, k, rng)
        if len(c) < k:                  # degenerate (identical points)
            c = np.concatenate([c, np.repeat(c[-1:], k - len(c), 0)], 0)
        inits.append(c)
    best = None
    for c0 in inits:
        c, lbl, sse = E._lloyd(lab, w, np.array(c0, np.float64), iters)
        if best is None or sse < best[2] - 1e-12:
            best = (c, lbl, sse)
    c, lbl, _ = best
    order = np.argsort(c[:, 0], kind="stable")
    remap = np.empty(k, int)
    remap[order] = np.arange(k)
    return c[order], remap[lbl]


def _load_lib(lib):
    if lib is not None:
        return lib
    import fe_library
    return fe_library.load_library()


def _candidates(lib, set_key: str, n: int, refs: bool = True):
    """fe_library.candidate_ramps(lib, set_key, n, refs=refs) plus cached OKLab arrays."""
    cache = lib.setdefault("_fe_portrait_cache", {}) if isinstance(lib, dict) else {}
    key = (set_key, n, bool(refs))
    if key in cache:
        return cache[key]
    import fe_library
    cands = list(fe_library.candidate_ramps(lib, set_key, n, role=None, refs=bool(refs)))
    cands = [c for c in cands if len(c["colors"]) == n]
    if cands:
        labs = np.stack([_lab(c["colors"]) for c in cands])          # (N,n,3)
        order = np.argsort(labs[:, :, 0], axis=1, kind="stable")     # enforce dark->light
        labs = np.take_along_axis(labs, order[:, :, None], 1)
    else:
        labs = np.zeros((0, n, 3))
    roles = np.array([c.get("role", "other") for c in cands], object)
    uses = np.array([float(c.get("uses", 1) or 1) for c in cands])
    cache[key] = (cands, labs, roles, uses)
    return cache[key]


# --------------------------------------------------------------------------
# downscale
# --------------------------------------------------------------------------

def _grid_samples(rgba: np.ndarray, cell: float, rows: int, k: int):
    """k x k nearest-pixel samples per grid cell -> (rows, GRID, k*k, 4)."""
    h, w = rgba.shape[:2]
    off = (np.arange(k) + 0.5) / k
    xs = np.minimum(((np.arange(GRID)[:, None] + off[None, :]) * cell).astype(np.int64), w - 1)
    ys = np.minimum(((np.arange(rows)[:, None] + off[None, :]) * cell).astype(np.int64), h - 1)
    s = rgba[ys.reshape(-1)][:, xs.reshape(-1)]
    return s.reshape(rows, k, GRID, k, 4).transpose(0, 2, 1, 3, 4).reshape(rows, GRID, k * k, 4)


def downscale_portrait(rgba: np.ndarray, method: str = "vote", return_info: bool = False):
    """Fixed-grid downscale to 128 wide, keep the top 112 rows.

    Square input: 128x128 cells of side/128 source px (fractional); each cell
    takes the colour of its dominant, centre-weighted cluster of samples
    (OKLab vote, tolerance 0.05; the output colour is the mean of the samples
    that agree, so JPEG noise averages out but edges stay crisp).  The bottom
    16 rows are cut.  Non-square input: width scaled to 128, aspect kept,
    then cropped / padded (with the border background) at the bottom to 112
    rows; a warning is reported in info['warnings'].

    method: 'vote' (default) | 'center' (centre pixel) | 'kmode' (mode of a
    global 48-colour k-means quantisation).  Transparent cells stay
    transparent (alpha 0).
    """
    img = E._as_rgba(rgba)
    h, w = img.shape[:2]
    warnings: list[str] = []
    cell = w / float(GRID)
    rows = int(round(h / cell))
    if h != w:
        warnings.append(f"input is {w}x{h}, not square: scaled width to {GRID}, "
                        f"{rows} rows -> {'cropped' if rows >= OUT_H else 'padded'} to {OUT_H} at the bottom")
    take = min(rows, OUT_H)
    k = int(np.clip(round(cell), 2, 6)) if method != "center" else 1
    if method == "center":
        k = 1
    s = _grid_samples(img, cell, take, k)                       # (take,G,k*k,4)
    alpha = s[..., 3]
    rgb = s[..., :3]
    off = (np.arange(k) + 0.5) / k - 0.5
    yy, xx = np.meshgrid(off, off, indexing="ij")
    wc = np.exp(-(xx ** 2 + yy ** 2) / (2 * 0.3 ** 2)).reshape(-1).astype(np.float32)
    out = np.zeros((take, GRID, 4), np.uint8)

    if method == "center" or k == 1:
        out[..., :3] = rgb[:, :, 0]
        out[..., 3] = np.where(alpha[:, :, 0] >= E.ALPHA_CUTOFF, 255, 0)
    else:
        lab = E._to_lab(rgb.reshape(-1, 3)).reshape(take, GRID, k * k, 3)
        opaque = alpha >= E.ALPHA_CUTOFF
        wop = wc[None, None, :] * opaque
        if method == "kmode":
            flat = lab.reshape(-1, 3).astype(np.float64)
            rng = np.random.default_rng(_SEED)
            sub = flat[rng.choice(len(flat), min(len(flat), 40000), replace=False)]
            c = E._kmeans_pp(sub, np.ones(len(sub)), 48, rng)
            c, _, _ = E._lloyd(sub, np.ones(len(sub)), c, 20)
            lbl = E._nearest(flat.astype(np.float32), c.astype(np.float32)).reshape(take * GRID, k * k)
            acc = np.zeros((take * GRID, len(c)))
            np.add.at(acc, (np.repeat(np.arange(take * GRID), k * k), lbl.reshape(-1)),
                      wop.reshape(-1))
            win = acc.argmax(1)
            m = (lbl == win[:, None]) * wop.reshape(take * GRID, k * k)
            m = m.reshape(take, GRID, k * k)
        elif method == "vote":
            m = np.zeros((take, GRID, k * k), np.float32)
            tol2 = 0.05 ** 2
            for r in range(take):                       # row-chunked pairwise vote
                L = lab[r]
                d2 = ((L[:, :, None, :] - L[:, None, :, :]) ** 2).sum(-1)
                near = (d2 < tol2) & opaque[r][:, None, :] & opaque[r][:, :, None]
                sup = (near * wc[None, None, :]).sum(2) * np.sqrt(wc)[None, :]
                best = np.argmax(sup, 1)
                m[r] = near[np.arange(GRID), best] * wc[None, :]
        else:
            raise ValueError(f"unknown downscale method {method!r}")
        tot = m.sum(2)
        ok = tot > 0
        mean = (m[..., None] * lab).sum(2) / np.maximum(tot, 1e-12)[..., None]
        out[..., :3] = E._lab_to_rgb_u8(mean.reshape(-1, 3)).reshape(take, GRID, 3)
        # cells that are mostly transparent stay transparent
        op_share = (wop.sum(2) / wc.sum())
        out[..., 3] = np.where(ok & (op_share >= 0.5), 255, 0)

    if take < OUT_H:
        bgc = E.detect_background(out)["color"] if out[..., 3].any() else (0, 0, 0)
        pad = np.zeros((OUT_H - take, GRID, 4), np.uint8)
        pad[..., :3] = bgc
        pad[..., 3] = 255 if out[..., 3].any() else 0
        out = np.concatenate([out, pad], 0)
    if return_info:
        return out, {"warnings": warnings, "cell": cell, "method": method}
    return out


# --------------------------------------------------------------------------
# stray pixels
# --------------------------------------------------------------------------
# An AI render is not a clean pixel grid, so single cells of a colour that matches nothing
# around them survive the palette mapping (about 1 in 15 cells on a portrait). Most are
# shade flicker: a cell one shade off its neighbours. Real single pixels, such as an eye
# highlight or an iris dot, differ from their neighbours by a large step. The threshold
# (OKLab-like distance from the neighbours' colour) separates the two.
#
# The local rule above has two blind spots: it happily deletes a real one-pixel detail the
# original also had (a tooth glint, an earring, iris dots outside the protected eye zone),
# and it misses deformities that span two or three cells, because those cells match *each
# other*. The "Reference" mode fixes both by consulting the original portrait the generation
# was made from: a cell the original also had (here or one cell away, allowing for a pixel
# of generation drift) is supported and never touched, while a small group of cells that
# disagree with the original inside otherwise-unchanged surroundings is reverted to the
# original's colour. Large areas that differ are the intended edit and are left alone.
STRAY_SHADE_MAX = 0.25        # "Shades only": remove isolated cells within this distance of their neighbours
STRAY_ALL = float("inf")      # "All except eyes": remove every isolated cell outside the eyes

# mode name -> (largest shade distance removed, use the reference portrait, also fix small blobs)
STRAY_MODES: dict[str, tuple[float, bool, bool] | None] = {
    "Reference": (STRAY_ALL, True, True),
    "All except eyes": (STRAY_ALL, False, False),
    "Shades only": (STRAY_SHADE_MAX, True, False),
    "Off": None,
}
_REF_LAB_CACHE: dict = {}     # single-entry cache: reference array -> its OKLab values

REF_SUPPORT_TOL = 0.10        # replacement backed by the new neighbourhood within this distance
REF_CENTRE_TOL = 0.08         # new cell within this OKLab distance of the reference cell here = supported
REF_NEAR_TOL = 0.045          # ...or this close to a neighbouring reference cell (drifted detail)
REF_BLOB_MAX = 6              # largest disagreeing group the Reference mode reverts wholesale
REF_BLOB_RING_AGREE = 0.65    # ...provided most of the ring around it still agrees with the reference

_NEIGH8 = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _neighbour_stack(idx: np.ndarray) -> np.ndarray:
    """(H, W, 8) palette indices of the eight neighbours, -1 outside the sheet."""
    h, w = idx.shape
    out = np.full((h, w, 8), -1, np.int32)
    for k, (dy, dx) in enumerate(_NEIGH8):
        ys = slice(max(0, -dy), h - max(0, dy))
        yd = slice(max(0, dy), h - max(0, -dy))
        xs = slice(max(0, -dx), w - max(0, dx))
        xd = slice(max(0, dx), w - max(0, -dx))
        out[ys, xs, k] = idx[yd, xd]
    return out


def stray_cells(idx: np.ndarray) -> np.ndarray:
    """Bool mask of cells whose colour matches none of their eight neighbours."""
    nb = _neighbour_stack(np.asarray(idx, np.int32))
    return ~(nb == np.asarray(idx, np.int32)[..., None]).any(-1)


def _majority_neighbour(idx: np.ndarray) -> np.ndarray:
    """Palette index most of each cell's eight neighbours share (-1 outside / no valid neighbour)."""
    nb = _neighbour_stack(idx)
    weight = np.array([1, 2, 1, 2, 2, 1, 2, 1], np.int32)      # 4-neighbours are at 1, 3, 4, 6
    # votes for each neighbour's value, summed over all eight neighbours (no palette-sized table)
    votes = np.zeros(nb.shape, np.int32)
    for k in range(8):
        same = (nb == nb[..., k:k + 1]) & (nb >= 0)
        votes[..., k] = np.where(nb[..., k] >= 0, (same * weight).sum(-1), -1)   # outside cells never win
    best = np.argmax(votes, -1)
    return np.take_along_axis(nb, best[..., None], -1)[..., 0]


def _shifted_min_dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per cell, the smallest OKLab distance between a[y,x] and b over b's 3x3 neighbourhood."""
    bp = np.pad(b, ((1, 1), (1, 1), (0, 0)), mode="edge")
    h, w = a.shape[:2]
    best = np.full((h, w), np.inf)
    for dy in range(3):
        for dx in range(3):
            d = np.sqrt(((a - bp[dy:dy + h, dx:dx + w]) ** 2).sum(-1))
            best = np.minimum(best, d)
    return best


def _reference_maps(idx: np.ndarray, pal, small_lab: np.ndarray, reference: np.ndarray):
    """(reference palette indices, reference Lab, supported mask) for a downscaled reference.

    A cell is *supported* when the reference had this cell's colour at the same place or one
    cell away (generation drift), or when the reference maps to the same palette index here.
    Supported cells are real detail carried over from the original, never deformities.
    """
    ref = E._as_rgba(reference)
    import hashlib
    _key = (id(reference), ref.shape, hashlib.blake2b(ref.tobytes(), digest_size=16).digest())
    _cached = _REF_LAB_CACHE.get("entry")
    if _cached is not None and _cached[0] == _key:
        ref_lab = _cached[1]
    else:
        ref_lab = E._to_lab(ref[..., :3].reshape(-1, 3)).reshape(ref.shape[:2] + (3,)).astype(np.float64)
        _REF_LAB_CACHE["entry"] = (_key, ref_lab)
    pal_lab = _lab(list(pal))
    ref_idx = np.zeros(ref_lab.shape[:2], np.int32)
    opaque = ref[..., 3] >= E.ALPHA_CUTOFF
    if opaque.any():
        ref_idx[opaque] = E._sqdist(ref_lab[opaque], pal_lab).argmin(1)
    supported = ref_idx == np.asarray(idx, np.int32)
    if small_lab is not None and np.shape(small_lab) == ref_lab.shape:
        small_lab = np.asarray(small_lab, np.float64)
        centre = np.sqrt(((small_lab - ref_lab) ** 2).sum(-1))
        supported |= centre <= REF_CENTRE_TOL
        supported |= _shifted_min_dist(small_lab, ref_lab) <= REF_NEAR_TOL
    return ref_idx, ref_lab, supported


def _ref_blob_mask(idx: np.ndarray, ref_idx: np.ndarray, supported: np.ndarray, protect) -> np.ndarray:
    """Small groups of cells that disagree with the reference inside unchanged surroundings.

    These are the 2-6 cell deformities the isolated-cell rule cannot see. A group qualifies
    when at most REF_BLOB_MAX of its cells differ from the reference and most of the ring
    around it still agrees with the reference, i.e. it sits in a part of the portrait the
    generation was not asked to change.
    """
    from scipy import ndimage
    diff = (np.asarray(idx, np.int32) != ref_idx) & ~supported
    if protect is not None:
        diff &= ~np.asarray(protect, bool)
    if not diff.any():
        return diff
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    lbl, n = ndimage.label(diff, structure=cross)
    if n == 0:
        return diff
    sizes = np.bincount(lbl.ravel(), minlength=n + 1)
    agree = np.asarray(idx, np.int32) == ref_idx
    out = np.zeros(diff.shape, bool)
    for cid in np.flatnonzero((sizes >= 1) & (sizes <= REF_BLOB_MAX)):
        if cid == 0:
            continue
        comp = lbl == cid
        ring = ndimage.binary_dilation(comp, structure=np.ones((3, 3), bool)) & ~comp
        if ring.sum() >= 3 and agree[ring].mean() >= REF_BLOB_RING_AGREE:
            out |= comp
    return out


def suspect_cells(idx: np.ndarray, pal, small_lab=None, reference=None, protect=None) -> np.ndarray:
    """Cells still suspect after a pass: isolated, and (with a reference) not supported by it.

    With a reference, qualifying small disagreeing groups are included too, so *Mark stray*
    shows exactly what the Reference mode would still revert.
    """
    idx = np.asarray(idx, np.int32)
    iso = stray_cells(idx)
    if reference is None or np.asarray(reference).shape[:2] != idx.shape:
        return iso
    if small_lab is None:
        small_lab = _lab(list(pal))[idx]
    ref_idx, _ref_lab, supported = _reference_maps(idx, pal, small_lab, reference)
    out = iso & ~supported
    if protect is not None:
        out &= ~np.asarray(protect, bool)
    return out | _ref_blob_mask(idx, ref_idx, supported, protect)


def remove_stray(idx: np.ndarray, pal, max_shade: float = STRAY_SHADE_MAX, protect=None,
                 reference=None, small_lab=None, blobs: bool = False):
    """Replace stray cells, using the reference portrait when one is given.

    Without a reference this is the local rule: an isolated cell takes the colour most of
    its neighbours share, unless that colour is more than max_shade away (OKLab, in the
    palette's space). With a reference (the downscaled original), cells the original also
    had are protected, replacements prefer the original's colour at that cell when the
    neighbourhood supports it, and with blobs=True small disagreeing groups in unchanged
    surroundings are reverted to the original outright. Cells under the protect mask (the
    eyes) are never changed. Returns (new indices, removed count, mask of cells still suspect).
    """
    idx = np.asarray(idx, np.int32)
    pal_lab = _lab(list(pal))
    use_ref = reference is not None and np.asarray(reference).shape[:2] == idx.shape
    if use_ref and small_lab is None:
        small_lab = pal_lab[idx]
    ref_idx = ref_lab = supported = None
    if use_ref:
        ref_idx, ref_lab, supported = _reference_maps(idx, pal, small_lab, reference)
    out = idx.copy()
    removed = 0
    if use_ref and blobs:
        blob = _ref_blob_mask(out, ref_idx, supported, protect)
        if blob.any():
            out[blob] = ref_idx[blob]
            removed += int(blob.sum())
    iso = stray_cells(out)
    if iso.any():
        maj = _majority_neighbour(out)
        pref = maj
        if use_ref:
            # Prefer the original's colour here, but only when the new neighbourhood backs
            # it up (it is a neighbour's colour, or the reference colour is found nearby in
            # the new render) - a generation that drifted a pixel must not resurrect a
            # colour from the wrong side of an edge.
            near_new = _shifted_min_dist(ref_lab, np.asarray(small_lab, np.float64)) <= REF_SUPPORT_TOL
            backed = near_new | (ref_idx == maj) | (ref_idx[..., None] == _neighbour_stack(out)).any(-1)
            pref = np.where(backed & (ref_idx != out), ref_idx, maj)
        dist = np.linalg.norm(pal_lab[out] - pal_lab[np.clip(pref, 0, len(pal_lab) - 1)], axis=-1)
        fix = iso & (pref >= 0) & (pref != out) & (dist <= max_shade)
        if protect is not None:
            fix &= ~np.asarray(protect, bool)
        if use_ref:
            fix &= ~supported
        out[fix] = pref[fix]
        removed += int(fix.sum())
    if use_ref:
        # Same result as suspect_cells(out, ...) but reuses ref_idx/supported
        # computed above (centre/near terms unchanged; only the equality term
        # needs the updated indices).
        supported_new = supported | (ref_idx == out)
        left = stray_cells(out) & ~supported_new
        if protect is not None:
            left &= ~np.asarray(protect, bool)
        left |= _ref_blob_mask(out, ref_idx, supported_new, protect)
    else:
        left = stray_cells(out)
    return out, removed, left


# --------------------------------------------------------------------------
# project state
# --------------------------------------------------------------------------

@dataclass
class RoleState:
    name: str
    label: str
    count: int
    mask: np.ndarray | None = None        # bool (112,128)
    ramp: list | None = None              # list[(r,g,b)] dark->light
    ramp_id: str | None = None
    centers: np.ndarray | None = field(default=None, repr=False)  # source OKLab centres (count,3)
    # Own colours instead of a library ramp (kept through re-matching):
    #   "image"  - the role's own colours in this portrait (follows region / count changes)
    #   "custom" - colours the user picked (resampled when the count changes)
    lock: str | None = None
    custom: list | None = None            # the picked colours, list[(r,g,b)]


class PortraitProject:
    """All state for one portrait: small image, roles, palette, mapping."""

    def __init__(self, src_rgba, set_key: str = "elibe", lib=None, method: str = "vote",
                 auto: bool = False, use_refs: bool = True, reference_rgba=None,
                 reference_name: str = ""):
        self.lib = _load_lib(lib)
        # also offer the reference ramps (fe_library lib["refs"], e.g. Blade's hair / skin sheets)
        self.use_refs = bool(use_refs)
        src = E._as_rgba(src_rgba)
        self.small, info = downscale_portrait(src, method=method, return_info=True)
        self.warnings: list[str] = list(info["warnings"])
        self.duplicates: list[str] = []
        self.set_key = self._canon_set(set_key)
        self.original_palette: OriginalPalette | None = None
        self.custom_engine = False
        self._background = _rgb(self.lib.get("background", DEFAULT_BG)) if isinstance(self.lib, dict) else DEFAULT_BG
        self.outline = self._set_outline(self.set_key)
        self.roles: list[RoleState] = [RoleState(n, ROLE_LABELS.get(n, n), c) for n, c in DEFAULT_ROLES]
        # recoloured regions: role name -> bool mask.  Those pixels are drawn
        # with that role's existing ramp (by relative lightness) and cost no
        # extra palette slots - e.g. black hair-ties painted with the eye red.
        self.recolor: dict[str, np.ndarray] = {}
        # direct pixel edits on the result (Pixel edit mode in the Sprite Cleaner):
        # (y, x) -> RGB colour to force there, or None to erase to the background.
        # Stored by colour, not palette index, so edits follow the colour when the
        # palette/roles change; applied at the end of render_indices.
        self.pixel_edits: dict[tuple[int, int], tuple[int, int, int] | None] = {}
        # eye / mouth frame cleanup (fe_frames): only the eyes / mouth are copied from
        # the frames, everything else is the face, so nothing flickers when they play
        self.frame_fix: dict = fe_frames.default_settings()
        self.frame_info: dict = {}
        # stray pixels (see remove_stray / STRAY_MODES). The reference is the original
        # portrait this image was generated from, downscaled to the same grid; it is what
        # lets the Reference mode tell carried-over detail from generation deformities.
        # Off by default at engine level (exact-render callers see upstream behaviour);
        # the app sets this from its Stray pixels setting (default Reference) on load.
        self.stray_mode: str = "Off"
        self.reference: np.ndarray | None = None        # (112,128,4) uint8, same grid as small
        self.reference_name: str = ""
        self._reference_distinct = False                # reference differs from this image itself
        if reference_rgba is not None:
            self.set_reference(reference_rgba, reference_name)
        self.stray_info: dict = {"removed": 0, "left": 0}
        self.stray_mask: np.ndarray | None = None
        self.before_cleanup = None
        self._analyse()
        for r in self.roles:            # something sane before any guess
            self._pick_default_ramp(r)
        if auto:
            self.auto_guess()

    # ---- basics ---------------------------------------------------------
    @property
    def stray_max_shade(self) -> float | None:
        """Legacy view of stray_mode: the largest shade distance the mode removes (None = off)."""
        params = STRAY_MODES.get(getattr(self, "stray_mode", "Reference"))
        return None if params is None else params[0]

    @stray_max_shade.setter
    def stray_max_shade(self, value) -> None:
        if value is None:
            self.stray_mode = "Off"
        elif value == STRAY_SHADE_MAX:
            self.stray_mode = "Shades only"
        else:
            self.stray_mode = "All except eyes"

    def set_reference(self, reference_rgba, name: str = "") -> None:
        """Set the original portrait used to spot generation deformities (downscaled once)."""
        arr = E._as_rgba(reference_rgba)
        if arr.shape == (OUT_H, OUT_W, 4):
            small = np.array(arr, np.uint8, copy=True)
        else:
            small = downscale_portrait(arr)
        self.reference = small
        self.reference_name = name or self.reference_name
        # A sheet opened as its own reference supports every cell; treat it as no reference
        # so the local rule still applies to it.
        self._reference_distinct = not np.array_equal(small, self.small)

    def _canon_set(self, set_key: str) -> str:
        sets = self.lib["sets"]
        if set_key in sets:
            return set_key
        k = str(set_key).strip().lower()
        for key, info in sets.items():
            if k == key.lower() or k == str(info.get("label", "")).lower() or k.startswith(key):
                return key
        raise KeyError(f"unknown game set {set_key!r} (have {list(sets)})")

    def _set_info(self, set_key):
        try:
            import fe_library
            return fe_library.set_info(self.lib, set_key)
        except (ImportError, AttributeError):
            return self.lib["sets"][set_key]

    def _set_outline(self, set_key):
        info = self._set_info(set_key)
        return _rgb(info["outline"])

    def role(self, name: str) -> RoleState:
        for r in self.roles:
            if r.name == name:
                return r
        raise KeyError(name)

    def used_slots(self) -> int:
        return 2 + sum(int(r.count) for r in self.roles)

    @property
    def role_limit(self) -> int:
        return INDEXED_MAX if self.custom_engine else MAX_COLORS

    # ---- analysis of the small image ------------------------------------
    def _analyse(self):
        """Source background mask, OKLab cache, source outline estimate."""
        small = self.small
        h, w = small.shape[:2]
        self.lab = E._to_lab(small[..., :3].reshape(-1, 3)).reshape(h, w, 3).astype(np.float64)
        transparent = small[..., 3] < E.ALPHA_CUTOFF
        if (~transparent).any():
            det = E.detect_background(small)
            self.src_bg = tuple(det["color"])
        else:
            self.src_bg = self.background
        d = np.sqrt(((self.lab - _lab([self.src_bg])[0]) ** 2).sum(-1))
        near = (d < BG_TOL) & ~transparent
        from scipy import ndimage
        lbl, _ = ndimage.label(near)
        edge = np.unique(np.concatenate([lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
        edge = edge[edge > 0]
        bg = np.isin(lbl, edge) | (d < BG_TOL_ANY) | transparent
        # empty layout slots (top/bottom of the right column) are background
        self.bg_mask = bg
        fg = ~bg
        self.fg_mask = fg
        # colour segmentation of the foreground (keeps small distinct colours
        # such as eyes apart) + source outline estimate
        fl = self.lab[fg]
        if len(fl) >= 8:
            c, lbls = _segment_colors(fl)
            mass = np.bincount(lbls, minlength=len(c)).astype(float)
            chroma = np.hypot(c[:, 1], c[:, 2])
            dark = (c[:, 0] < 0.40) & (chroma < 0.06) & (mass >= 0.005 * len(fl))
            if dark.any():
                # big AND dark: mass discounted by lightness above the darkest
                lmin = c[dark, 0].min()
                sc = mass * np.exp(-(c[:, 0] - lmin) / 0.05)
                pick = int(np.argmax(np.where(dark, sc, -1)))
            else:
                pick = int(np.argmin(c[:, 0]))
            self.src_outline = c[pick]
            self._fg_centers, self._fg_labels = c, lbls
        else:
            self.src_outline = _lab([self.outline])[0]
            self._fg_centers, self._fg_labels = None, None

    def _role_pixels(self, r: RoleState) -> np.ndarray:
        """OKLab of the role's masked fg pixels that are not outline-like."""
        if r.mask is None:
            return np.zeros((0, 3))
        m = r.mask & self.fg_mask
        px = self.lab[m]
        if len(px) == 0:
            return px
        # drop pixels that are closer to the source outline than to the role body
        do = np.sqrt(((px - self.src_outline) ** 2).sum(-1))
        if len(px) > 4:
            keep = (do > 0.05) | (px[:, 0] > self.src_outline[0] + 0.12)
            if keep.sum() >= max(1, r.count):
                px = px[keep]
        return px

    def _update_centers(self, r: RoleState):
        px = self._role_pixels(r)
        if r.count <= 0 or len(px) == 0:
            r.centers = None
            return
        r.centers, _ = _kmeans(px, r.count)
        if len(r.centers) < r.count:          # fewer pixels than colours
            r.centers = np.concatenate([r.centers, np.repeat(r.centers[-1:], r.count - len(r.centers), 0)])

    # ---- ramp matching ----------------------------------------------------
    def _score(self, r: RoleState, target: np.ndarray, weights: np.ndarray, k: int):
        cands, labs, roles, uses = _candidates(self.lib, self.set_key, r.count, self.use_refs)
        if not cands:
            return []
        wn = weights / max(weights.sum(), 1e-12)
        diff = labs - target[None]
        diff[..., 1:] *= _AB_WEIGHT                                   # hue/chroma matter more
        d = np.sqrt((diff ** 2).sum(-1))                              # (N,n)
        score = (d * wn[None]).sum(1)
        native = ROLE_LIBRARY.get(r.name, ())
        pen = ROLE_MISMATCH_PENALTY.get(r.name, _DEFAULT_PENALTY)
        is_native = np.isin(roles, list(native))
        score = score + np.where(is_native, 0.0, pen)
        score = score - _USES_BONUS * np.log1p(uses)
        is_ref = np.array([bool(c.get("source")) for c in cands])
        if is_ref.any():
            score = score + np.where(is_ref & ~is_native, _REF_OTHER_ROLE_PENALTY, 0.0)
            ol = float(_lab([self.outline])[0, 0])
            below = np.maximum(0.0, ol - _BELOW_OUTLINE_MARGIN - labs[:, 0, 0])
            score = score + np.where(is_ref, _BELOW_OUTLINE_WEIGHT * below, 0.0)
        top = np.argsort(score, kind="stable")
        out, seen = [], set()
        for i in top:
            c = cands[int(i)]
            key = tuple(c["colors"])
            if key in seen:
                continue
            seen.add(key)
            colors = [_rgb(x) for x in c["colors"]]
            order = np.argsort(_lab(colors)[:, 0], kind="stable")
            dct = dict(c)
            dct["colors"] = [_hex(colors[j]) for j in order]
            dct["score"] = float(score[i])
            out.append(dct)
            if len(out) >= k:
                break
        return out

    def match_ramps(self, role_name: str, k: int = 8) -> list[dict]:
        """Best k library ramps with exactly role.count colours for the role's
        masked pixels (lower score = better).  Roles without pixels are
        matched against their current ramp (or nothing -> library order)."""
        r = self.role(role_name)
        if r.count <= 0:
            return []
        if r.centers is None:
            self._update_centers(r)
        if r.centers is not None:
            px = self._role_pixels(r)
            d = E._sqdist(px, r.centers)
            lbl = np.argmin(d, 1)
            wts = np.bincount(lbl, minlength=r.count).astype(np.float64) + 1.0
            return self._score(r, r.centers, wts, k)
        if r.ramp:
            target = _lab(r.ramp)
            if len(target) != r.count:
                target = _resample_lab(target, r.count)
            return self._score(r, target, np.ones(r.count), k)
        return self._default_ramps(r, k)

    def _default_ramps(self, r: RoleState, k: int = 8):
        cands, labs, roles, uses = _candidates(self.lib, self.set_key, r.count, self.use_refs)
        if not cands:
            return []
        native = ROLE_LIBRARY.get(r.name, ())
        score = -np.log1p(uses) - np.where(np.isin(roles, list(native)), 10.0, 0.0)
        out = []
        for i in np.argsort(score, kind="stable")[:k]:
            dct = dict(cands[int(i)])
            dct["score"] = float(score[i])
            out.append(dct)
        return out

    def _pick_default_ramp(self, r: RoleState):
        if r.count <= 0:
            r.ramp, r.ramp_id = [], None
            return
        best = self._default_ramps(r, 1)
        if best:
            self.set_ramp(r.name, best[0])

    def set_ramp(self, role_name: str, ramp_dict) -> None:
        """Use a ramp dict ({"colors": [hex], "id"}).  A dict with "lock" set
        ("image" / "custom", see image_ramp / set_custom_ramp) makes the role
        keep its own colours; a library ramp clears that."""
        r = self.role(role_name)
        if ramp_dict is None:
            r.ramp, r.ramp_id, r.lock, r.custom = [], None, None, None
            return
        lock = ramp_dict.get("lock")
        if lock == "image":
            r.lock, r.custom = "image", None
            self._refresh_locked(r)
            return
        if lock == "custom":
            self.set_custom_ramp(role_name, ramp_dict.get("custom_colors") or ramp_dict["colors"], snap=False)
            return
        cols = [_rgb(c) for c in ramp_dict["colors"]]
        order = np.argsort(_lab(cols)[:, 0], kind="stable")
        r.ramp = [cols[i] for i in order]
        r.ramp_id = ramp_dict.get("id")
        r.lock, r.custom = None, None

    # ---- own colours (image / custom) -------------------------------------
    def image_colors(self, role_name: str) -> list[tuple[int, int, int]]:
        """The role's own colours in this portrait: its k-means centres,
        dark->light, snapped to GBA 15-bit colour."""
        r = self.role(role_name)
        if r.count <= 0:
            return []
        if r.centers is None:
            self._update_centers(r)
        if r.centers is None:
            return []
        cols = [tuple(int(v) for v in c) for c in E._lab_to_rgb_u8(np.asarray(r.centers))]
        return ramp_from_colors(cols, r.count)

    def image_ramp(self, role_name: str) -> dict | None:
        """Candidate ramp made of the role's own colours (None without pixels)."""
        cols = self.image_colors(role_name)
        if not cols:
            return None
        return {"id": "image", "lock": "image", "colors": [_hex(c) for c in cols],
                "label": "Image Colors", "source": "image"}

    def set_custom_ramp(self, role_name: str, colors, snap: bool = True) -> None:
        """Give the role colours of your own (any count; resampled to the
        role's colour count, sorted dark->light).  Kept through re-matching."""
        r = self.role(role_name)
        cols = [tuple(int(v) for v in (_rgb(c) if isinstance(c, str) else c)[:3]) for c in colors]
        if not cols:
            raise ValueError("no colours")
        if snap:
            cols = [snap15(c) for c in cols]
        r.lock, r.custom = "custom", cols
        self._refresh_locked(r)

    def set_ramp_color(self, role_name: str, index: int, color, snap: bool = True) -> None:
        """Replace one colour of the role's current ramp (makes it custom)."""
        r = self.role(role_name)
        ramp = list((r.ramp or [])[: max(0, r.count)])
        if not 0 <= index < len(ramp):
            raise IndexError(index)
        c = tuple(int(v) for v in (_rgb(color) if isinstance(color, str) else color)[:3])
        ramp[index] = snap15(c) if snap else c
        r.lock, r.custom = "custom", ramp
        r.ramp, r.ramp_id = ramp, "custom"     # keep the user's order for this edit

    def unlock(self, role_name: str) -> None:
        """Back to the best library ramp."""
        r = self.role(role_name)
        r.lock, r.custom = None, None
        self._rematch(r)

    def _refresh_locked(self, r: RoleState) -> None:
        if r.count <= 0:
            r.ramp, r.ramp_id = [], r.lock
            return
        if r.lock == "image":
            cols = self.image_colors(r.name)
            if not cols:            # no pixels: keep what it had, at the new length
                cols = ramp_from_colors(r.ramp or [self.outline], r.count)
            r.ramp, r.ramp_id = cols, "image"
            return
        src = r.custom or r.ramp or [self.outline]
        if len(src) == r.count and r.ramp_id == "custom" and r.ramp and len(r.ramp) == r.count \
                and sorted(map(tuple, r.ramp)) == sorted(map(tuple, src)):
            return                  # unchanged: keep the user's order
        on_grid = all(int(v) % 8 == 0 and int(v) <= 248 for c in src for v in c[:3])
        r.ramp, r.ramp_id = ramp_from_colors(src, r.count, snap=on_grid), "custom"

    def _rematch(self, r: RoleState):
        if r.count <= 0:
            r.ramp = []
            r.ramp_id = r.lock
            return
        if r.lock:
            self._refresh_locked(r)
            return
        best = self.match_ramps(r.name, 1)
        if best:
            self.set_ramp(r.name, best[0])

    # ---- counts / roles ---------------------------------------------------
    def set_count(self, role_name: str, n: int) -> bool:
        r = self.role(role_name)
        n = int(n)
        if n < 0 or n > MAX_RAMP:
            return False
        if n > r.count and self.used_slots() - r.count + n > self.role_limit:
            return False
        r.count = n
        self._update_centers(r)
        self._rematch(r)
        return True

    def add_role(self, name: str, label: str | None = None, count: int = 2) -> bool:
        if any(r.name == name for r in self.roles):
            return False
        if count < 0 or count > MAX_RAMP or self.used_slots() + count > self.role_limit:
            return False
        r = RoleState(name, label or ROLE_LABELS.get(name, name), int(count))
        self.roles.append(r)
        self._pick_default_ramp(r)
        return True

    def remove_role(self, name: str) -> bool:
        for i, r in enumerate(self.roles):
            if r.name == name:
                del self.roles[i]
                self.recolor.pop(name, None)
                return True
        return False

    def set_use_refs(self, flag: bool) -> None:
        """Include (True) or leave out the reference ramps, and re-match every role."""
        self.use_refs = bool(flag)
        self._rematch_all()

    def _rematch_all(self) -> None:
        for r in self.roles:
            if r.count <= 0:
                continue
            self._rematch(r)

    def set_game(self, set_key: str) -> None:
        set_key = self._canon_set(set_key)   # raises KeyError on bad key
        self.set_key = set_key
        self.outline = self._set_outline(set_key)
        # same masks; roles without pixels are matched against their old ramp.
        # Roles with their own colours (image / custom) keep them.
        self._rematch_all()

    # ---- regions ---------------------------------------------------------
    def region_from_click(self, x: int, y: int, tol: float = 0.08, mode: str = "replace",
                          role: str | None = None, rematch: bool = True,
                          everywhere: bool = False, keep_material: bool = True) -> np.ndarray:
        """Flood-select the 4-connected region of pixels within `tol` (OKLab)
        of the clicked pixel's colour, on the small image; background is never
        selected.  mode: replace | add | remove (role mask).  Pixels added to
        a role are taken away from every other role.  Returns the role mask
        (or just the region when role is None).

        everywhere=True also selects the pixels within `tol` of the clicked
        colour in the other parts of the insert layout (main portrait, mini
        portrait, blink frames, mouth frames), which repeat every material.
        For the eyes role the selection follows the iris' hue and chroma
        (so the dark and bright iris steps are taken together) inside a small
        window around the click instead of plain colour distance, so it does
        not leak into dark hair.

        keep_material=True: a 'replace' keeps those pixels of the role's old
        region that are the same material as the new selection (similar hue,
        or both grey/white), so one click on a face shade does not throw away
        the other shades and frame copies the example already had; pixels of a
        different material (e.g. a hat wrongly guessed as hair) are dropped."""
        region = self.click_region(x, y, tol, everywhere=everywhere, eyes=(role == "eyes"))
        if role is None:
            return region
        h, w = self.lab.shape[:2]
        r = self.role(role)
        cur = r.mask if r.mask is not None else np.zeros((h, w), bool)
        if mode == "replace":
            new = region
            if keep_material and r.mask is not None and region.any():
                new = region | self._same_material(r.mask & ~region, region)
        elif mode == "add":
            new = cur | region
        elif mode == "remove":
            new = cur & ~region
        else:
            raise ValueError(f"unknown mode {mode!r}")
        if mode in ("replace", "add"):
            for o in self.roles:
                if o is not r and o.mask is not None and (o.mask & region).any():
                    o.mask = o.mask & ~region
                    if not o.mask.any():
                        o.mask = None
                    self._update_centers(o)
                    if o.lock == "image":
                        self._refresh_locked(o)
        r.mask = new if new.any() else None
        self._update_centers(r)
        if rematch or r.lock == "image":
            self._rematch(r)
        return r.mask if r.mask is not None else np.zeros((h, w), bool)

    def _same_material(self, cand: np.ndarray, region: np.ndarray) -> np.ndarray:
        """Pixels of `cand` whose colour belongs to the same material as `region`."""
        lab = self.lab
        rc = np.hypot(lab[..., 1], lab[..., 2])
        sel = region & self.fg_mask
        if not sel.any():
            return np.zeros_like(cand)
        if float(np.median(rc[sel])) < 0.03:                  # grey / white material
            return cand & (rc < 0.04)
        a, b = lab[..., 1][sel], lab[..., 2][sel]
        mh = float(np.degrees(np.arctan2(b.sum(), a.sum())) % 360.0)   # chroma-weighted mean hue
        return cand & (rc >= 0.025) & (_hue_diff(_hue_deg(lab), mh) < 30)

    def click_region(self, x: int, y: int, tol: float = 0.08, everywhere: bool = False,
                     eyes: bool = False, material: bool = False) -> np.ndarray:
        """The pixels a click at (x, y) selects (no role is changed).  Empty
        when the click is on background.  material=True floods by colour
        (hue / chroma, within tol/5) with a wide lightness range (2*tol), so a
        shaded object (e.g. a black hair-tie with a highlight) is taken whole
        while neighbouring parts of a different colour are not."""
        from scipy import ndimage
        h, w = self.lab.shape[:2]
        x = int(np.clip(int(x), 0, w - 1))
        y = int(np.clip(int(y), 0, h - 1))
        region = np.zeros((h, w), bool)
        if not self.fg_mask[y, x]:
            return region
        seed = self.lab[y, x]
        if material:
            d_ab = np.hypot(self.lab[..., 1] - seed[1], self.lab[..., 2] - seed[2])
            ok = (d_ab <= max(0.012, tol / 5.0)) & \
                (np.abs(self.lab[..., 0] - seed[0]) <= 2.0 * tol) & self.fg_mask
        else:
            d = np.sqrt(((self.lab - seed) ** 2).sum(-1))
            ok = (d <= tol) & self.fg_mask
        box = _layout_box(x, y)
        s_chroma = float(np.hypot(seed[1], seed[2]))
        if eyes and s_chroma >= 0.05:
            px_c = np.hypot(self.lab[..., 1], self.lab[..., 2])
            hue_ok = _hue_diff(_hue_deg(self.lab), _hue_deg(seed)) < 30
            # saturation (chroma / lightness) separates an iris from skin shadow
            # of a similar hue; lightness may differ a lot (dark + bright step)
            sat = px_c / np.maximum(self.lab[..., 0], 0.05)
            s_sat = s_chroma / max(float(seed[0]), 0.05)
            ok_e = self.fg_mask & hue_ok & (px_c >= max(0.04, 0.5 * s_chroma)) & \
                (sat >= 0.6 * s_sat) & (np.abs(self.lab[..., 0] - seed[0]) <= max(0.3, 2.5 * tol))
            win = np.zeros((h, w), bool)
            win[max(0, y - 6):y + 7, max(0, x - 12):x + 13] = True
            lbl, _ = ndimage.label(ok_e & win)
            region = lbl == lbl[y, x]
            if everywhere:
                # both eyes of the main portrait (same band), the blink frames
                # and the mini portrait's eye band
                band = np.zeros((h, w), bool)
                if box == MAIN_BOX:
                    band[max(0, y - 6):y + 7, MAIN_BOX[0]:MAIN_BOX[2]] = True
                else:
                    band[24:56, MAIN_BOX[0]:MAIN_BOX[2]] = True
                band |= _box_mask(EYE_BOX) | _box_mask((MINI_BOX[0], MINI_BOX[1] + 8, MINI_BOX[2], MINI_BOX[1] + 22))
                region = region | (ok_e & band)
            return region
        if eyes:                        # dark / grey eyes: plain flood, kept near the click
            win = np.zeros((h, w), bool)
            win[max(0, y - 6):y + 7, max(0, x - 12):x + 13] = True
            ok = ok & win
        lbl, _ = ndimage.label(ok)
        region = lbl == lbl[y, x]
        if everywhere and not eyes:
            other = np.zeros((h, w), bool)
            for b in (MAIN_BOX, MINI_BOX, EYE_BOX, MOUTH_BOX):
                if b != box:
                    other |= _box_mask(b)
            region = region | (ok & other)
        return region

    def recolor_region(self, x: int, y: int, tol: float = 0.08, role: str | None = None,
                       mode: str = "add", everywhere: bool = False) -> np.ndarray:
        """Recolour the region a click at (x, y) selects with `role`'s ramp
        (mode 'add'), or undo any recolour there (mode 'remove').  The role's
        own mask and ramp matching are not changed, except that the region's
        pixels are taken out of every role mask so they stop pulling that
        role's colours.  Returns the selected region."""
        region = self.click_region(x, y, tol, everywhere=everywhere, material=True)
        if not region.any():
            return region
        for k in list(self.recolor):
            self.recolor[k] = self.recolor[k] & ~region
            if not self.recolor[k].any():
                del self.recolor[k]
        if mode == "remove":
            return region
        if mode != "add":
            raise ValueError(f"unknown mode {mode!r}")
        self.role(role)                                   # KeyError on bad role
        self.recolor[role] = self.recolor.get(role, np.zeros_like(region)) | region
        for o in self.roles:
            if o.mask is not None and (o.mask & region).any():
                o.mask = o.mask & ~region
                if not o.mask.any():
                    o.mask = None
                self._update_centers(o)
                if o.lock == "image":
                    self._refresh_locked(o)
        return region

    def clear_recolor(self) -> None:
        self.recolor = {}

    def set_mask(self, role_name: str, mask, rematch: bool = True):
        r = self.role(role_name)
        r.mask = None if mask is None else (np.asarray(mask, bool) & self.fg_mask)
        if r.mask is not None and not r.mask.any():
            r.mask = None
        self._update_centers(r)
        if rematch or r.lock == "image":
            self._rematch(r)

    # ---- automatic first guess (requirement 7) --------------------------
    def auto_guess(self) -> dict:
        self.recolor = {}
        return self._auto_guess()

    def _blink_eye_counts(self, K: int):
        """Per colour cluster: how many of its pixels are the face's eyes, found as the
        pixels that differ between the face and the half / closed eye frames at the
        place those frames fit best (8-pixel tiles, tolerant of AI colour noise).
        None when the sheet has no eye frames that fit the face."""
        self.eye_tile = None
        lab = self.lab
        fg = self.fg_mask
        face = lab[:80, :96]
        frames = [lab[48:64, 96:128], lab[64:80, 96:128]]
        fr_fg = [fg[48:64, 96:128], fg[64:80, 96:128]]
        use = [i for i in range(2) if fr_fg[i].mean() > 0.3]
        if not use:
            return None
        # only drawn pixels count: background matching background must not decide
        # the fit (a mostly-empty frame would otherwise fit an empty face corner)
        scores = []
        for ty in range(9):
            for tx in range(9):
                wf = fg[ty * 8:ty * 8 + 16, tx * 8:tx * 8 + 32]
                if wf.mean() < 0.5:
                    continue
                w = face[ty * 8:ty * 8 + 16, tx * 8:tx * 8 + 32]
                scs = []
                for i in use:
                    m = fr_fg[i]     # the frame's drawn pixels must match the face
                    d = np.sqrt(((frames[i] - w) ** 2).sum(-1))
                    scs.append(float((d < 0.05)[m].mean()) if m.sum() >= 64 else 0.0)
                scores.append((float(np.mean(scs)), tx, ty))
        if not scores:
            return None
        scores.sort(reverse=True)
        sc, tx, ty = scores[0]
        # a flat frame (plain skin) fits many places equally well: no answer
        if sc < 0.5 or (len(scores) > 1 and scores[1][0] > sc - 0.1):
            return None
        w = face[ty * 8:ty * 8 + 16, tx * 8:tx * 8 + 32]
        wf = fg[ty * 8:ty * 8 + 16, tx * 8:tx * 8 + 32]
        changed = np.zeros((16, 32), bool)
        for i in use:
            changed |= (np.sqrt(((frames[i] - w) ** 2).sum(-1)) > 0.08) & fr_fg[i] & wf
        if changed.sum() < 6 or changed.mean() > 0.6:   # nothing / everything differs
            return None
        sel = np.zeros(fg.shape, bool)
        sel[ty * 8:ty * 8 + 16, tx * 8:tx * 8 + 32] = changed
        sel &= fg
        lab_map = np.full(fg.shape, -1, np.int64)
        lab_map[fg] = self._fg_labels
        hit = lab_map[sel]
        hit = hit[hit >= 0]
        self.eye_tile = (tx, ty)
        return np.bincount(hit, minlength=K).astype(float)

    def _auto_guess(self) -> dict:
        """Guess every role's mask from layout + colour heuristics and pick the
        best ramps (requirement 7).  Returns {role: n_pixels}; notes about
        roles that found nothing go to self.guess_notes.

        Colour clusters of the foreground are labelled in this order:
        outline-like darks -> skin seed (the colour that dominates the mouth
        frames) -> eyes (most saturated small cluster seen in the eye areas)
        -> skin (hue chain from the seed, concentrated in the mouth frames)
        -> materials (similar hue AND spatially adjacent clusters) -> hair
        (material dominating the top of the main portrait) -> clothing
        (remaining materials ranked by mass in the lower main portrait)."""
        notes: list[str] = []
        fg = self.fg_mask
        self.guess_notes = notes
        if self._fg_centers is None:
            return {}
        C, lbls = self._fg_centers, self._fg_labels
        K = len(C)
        ys, xs = np.nonzero(fg)
        chroma = np.hypot(C[:, 1], C[:, 2])
        hue = _hue_deg(C)
        mass = np.bincount(lbls, minlength=K).astype(float)
        total = mass.sum()

        def count_in(box):
            x0, y0, x1, y1 = box
            sel = (xs >= x0) & (xs < x1) & (ys >= y0) & (ys < y1)
            return np.bincount(lbls[sel], minlength=K).astype(float)

        n_mouth = count_in(MOUTH_BOX)
        n_main = count_in(MAIN_BOX)
        n_top = count_in((0, 0, 96, 30))
        n_low = count_in((0, 56, 96, 80))
        n_eye = count_in(EYE_BOX) + count_in((0, 24, 96, 52))
        f_mouth = n_mouth / np.maximum(mass, 1)
        in_main = (xs < MAIN_BOX[2]) & (ys < MAIN_BOX[3])
        cy = np.where(n_main > 0, np.bincount(lbls[in_main], weights=ys[in_main], minlength=K)
                      / np.maximum(n_main, 1), 99.0)

        # spatial adjacency between clusters (4-neighbour pixel pairs)
        cl = np.full(fg.shape, -1, np.int64)
        cl[ys, xs] = lbls
        adj = np.zeros((K, K))
        for a, b in ((cl[:, :-1], cl[:, 1:]), (cl[:-1, :], cl[1:, :])):
            ok = (a >= 0) & (b >= 0) & (a != b)
            np.add.at(adj, (a[ok], b[ok]), 1)
        adj = adj + adj.T
        aff = adj / np.maximum(np.minimum(mass[:, None], mass[None, :]), 1)

        d_out = np.sqrt(((C - self.src_outline) ** 2).sum(-1))
        # outline-like: the outline itself, and dark neutrals (black ribbons,
        # deep shadows) which GBA portraits draw with the outline colour
        free = ~((d_out < 0.04) | ((C[:, 0] < 0.45) & (chroma < 0.03)))
        groups: dict[str, list[int]] = {}

        # skin seed
        skin_ok = free & (C[:, 0] > 0.55) & (chroma > 0.02) & (_hue_diff(hue, 65) < 45)
        skin_seed = int(np.argmax(np.where(skin_ok, n_mouth, -1))) if skin_ok.any() else None
        skin_hue = hue[skin_seed] if skin_seed is not None else 65.0

        # eyes.  First choice: the blink frames.  The pixels that change between
        # the face and its closed-eye frame ARE the eyes, so iris colours are the
        # chromatic clusters that live there (a red ribbon or jacket in the same
        # band never does).  Without usable blink frames: the most saturated
        # small cluster seen in the eye areas.
        small_c = mass < 0.04 * total
        blink = self._blink_eye_counts(K)
        found_eyes = False
        if blink is not None:
            cnt = blink
            frac = cnt / np.maximum(mass, 1)
            # an iris cluster lives mostly in the eyes (main face, mini portrait and
            # eye frames hold all of it); eyelids, lashes and skin shading also
            # change between the frames but live mostly elsewhere
            # (an iris cluster can also be shared with clothing of the same hue -
            # then much of its mass lives elsewhere, hence the low 0.1 floor)
            cand = free & (chroma >= 0.03) & small_c & (frac >= 0.1) & (
                (cnt >= 2) | ((cnt >= 1) & (frac >= 0.2)))
            if skin_seed is not None:
                cand[skin_seed] = False
            tx, ty = self.eye_tile
            n_loc = (count_in((tx * 8, ty * 8, tx * 8 + 32, ty * 8 + 16)) + count_in(EYE_BOX)
                     + count_in((96, 16, 128, 48)))
            if cand.any():
                # eyelid shading is skin-hued: a skin-hued cluster only wins when
                # nothing else lives in the eyes (brown eyes)
                skinlike = np.where(_hue_diff(hue, skin_hue) < 20, 0.5, 1.0)
                seed = int(np.argmax(np.where(cand, cnt * chroma * frac * skinlike, -1)))
                g = [i for i in range(K) if free[i] and small_c[i] and i != skin_seed
                     and chroma[i] >= 0.5 * chroma[seed] and _hue_diff(hue[i], hue[seed]) < 25
                     and C[i, 0] <= C[seed, 0] + 0.2
                     and (frac[i] >= 0.1 or (n_loc[i] > 0 and mass[i] <= 0.002 * total))]
                groups["eyes"] = g
                free[g] = False
                found_eyes = True
            else:
                # the blink frames located the eyes but no clean iris colour stands
                # out (grey / dark eyes, or an iris split into tiny clusters): stay
                # inside the eyes - never fall back to the whole band, where a
                # ribbon or jacket would win again
                weak = free & small_c & (cnt > 0) & (chroma >= 0.02) & (
                    _hue_diff(hue, skin_hue) >= 20)
                if skin_seed is not None:
                    weak[skin_seed] = False
                nonskin = free & (cnt > 0) & ((chroma < 0.02) | (_hue_diff(hue, skin_hue) >= 20))
                if skin_seed is not None:
                    nonskin[skin_seed] = False
                if weak.any():
                    seed = int(np.argmax(np.where(weak, cnt * (chroma + 0.02), -1)))
                    g = [i for i in range(K) if weak[i] and _hue_diff(hue[i], hue[seed]) < 25]
                    groups["eyes"] = g
                    free[g] = False
                    found_eyes = True
                elif nonskin.any():
                    notes.append("Eyes: the blink frames show the eyes, but they have no colour of "
                                 "their own - click the eyes to set them.")
                    found_eyes = True
                # else: only skin changed - the frames don't really show the eyes,
                # so the band heuristic below gets its turn
        eye_ok = free & small_c & (n_eye > 0) & (
            (chroma >= 0.13) | ((_hue_diff(hue, skin_hue) > 40) & (chroma > 0.06)))
        if skin_seed is not None:
            eye_ok[skin_seed] = False
        if not found_eyes and eye_ok.any():
            seed = int(np.argmax(np.where(eye_ok, chroma * np.log1p(n_eye), -1)))
            g = [i for i in range(K) if free[i] and small_c[i] and n_eye[i] > 0
                 and chroma[i] >= 0.6 * chroma[seed] and _hue_diff(hue[i], hue[seed]) < 25
                 and C[i, 0] <= C[seed, 0] + 0.15]      # eye shine is left to nearest/light
            groups["eyes"] = g
            free[g] = False

        # skin: hue chain from the seed.  A cluster joins when its hue is close
        # to a skin colour already found and it either sits in the mouth frames
        # like the seed does, or shows up in the mouth frames at all AND touches
        # the skin found so far (face shadows: mostly in the main face, a little
        # in the mouth frames).  Clusters living in the top band and not in the
        # mouth frames (hair) never join.
        if skin_seed is not None:
            g = [skin_seed]
            free[skin_seed] = False
            thr = 0.5 * f_mouth[skin_seed]
            seed_top = n_top[skin_seed] / max(n_main[skin_seed], 1)
            hair_frac = max(0.3, 2.0 * seed_top + 0.1)
            grown = True
            while grown and len(g) < 8:
                grown = False
                for i in range(K):
                    if not free[i] or C[i, 0] <= 0.35 or chroma[i] <= 0.025:
                        continue
                    if min(_hue_diff(hue[i], hue[j]) for j in g) >= 30:
                        continue
                    if n_main[i] >= 8 and n_top[i] > hair_frac * n_main[i]:
                        continue                         # lives in the hair band: hair-like
                    touches = max(aff[i, j] for j in g) > 0.04
                    if f_mouth[i] >= thr or (touches and n_mouth[i] >= 3 and f_mouth[i] >= 0.04):
                        g.append(i)
                        free[i] = False
                        grown = True
                # A pale yellow highlight can sit just outside the normal hue
                # range of the peach midtone. If it is stranded, look for a
                # darker neighbour repeated across the mouth frames. Otherwise
                # peach shadows can join red hair and consume one of its slots.
                if len(g) == 1 and C[skin_seed, 0] > 0.90:
                    midtones = [i for i in range(K) if free[i] and 0.55 < C[i, 0] < C[skin_seed, 0]
                                and chroma[i] > 0.025 and 20 < hue[i] < hue[skin_seed]
                                and hue[skin_seed] - hue[i] < 45 and aff[i, skin_seed] >= 0.12
                                and n_mouth[i] >= max(8, 0.15 * n_mouth[skin_seed]) and f_mouth[i] >= thr
                                and n_top[i] <= hair_frac * n_main[i]]
                    if midtones:
                        mid = max(midtones, key=lambda i: n_mouth[i])
                        g.append(mid)
                        free[mid] = False
                        grown = True
            g, dropped = _prune_skin(g, skin_seed, C[:, 0], hue, mass, n_main, n_top)
            free[dropped] = True                # back to the materials (blonde hair)
            groups["skin"] = g

        # materials: union of similar-colour clusters that touch each other
        rest = [i for i in range(K) if free[i]]
        fam = {i: i for i in rest}

        def find(i):
            while fam[i] != i:
                fam[i] = fam[fam[i]]
                i = fam[i]
            return i
        neutral = chroma < 0.03
        for a in rest:
            for b in rest:
                if a < b and aff[a, b] > 0.08:
                    same = (neutral[a] and neutral[b] and abs(C[a, 0] - C[b, 0]) < 0.3) or (
                        not neutral[a] and not neutral[b] and _hue_diff(hue[a], hue[b]) < 30) or (
                        np.sqrt(((C[a] - C[b]) ** 2).sum()) < 0.06)
                    if same:
                        fam[find(a)] = find(b)
        mats: dict[int, list[int]] = {}
        for i in rest:
            mats.setdefault(find(i), []).append(i)
        mats_l = [m for m in mats.values() if mass[m].sum() >= 4]

        # hair: the material that dominates the top band of the main portrait
        # (penalised for mass in the lower portrait).  Its clusters that live
        # in the lower portrait or the mouth frames are split off again - they
        # are clothing (or skin shadow), not hair.
        if mats_l:
            top_score = [n_top[m].sum() - 0.5 * n_low[m].sum() for m in mats_l]
            hi = int(np.argmax(top_score))
            if top_score[hi] > 0 and n_top[mats_l[hi]].sum() >= 4:
                m = mats_l.pop(hi)
                hair = [i for i in m if f_mouth[i] <= 0.3 and (
                    cy[i] < 50 or n_top[i] >= 0.1 * max(n_main[i], 1))]
                low = [i for i in m if i not in hair]
                # long hair drawn in a second shade family: other materials of a
                # similar hue that touch the hair and also reach the top band
                grown = bool(hair)
                while grown:
                    grown = False
                    for j, m2 in enumerate(mats_l):
                        top_f = n_top[m2].sum() / max(n_main[m2].sum(), 1)
                        if top_f < 0.2 or max(f_mouth[m2]) > 0.3:
                            continue
                        near_hue = min(_hue_diff(hue[a], hue[b]) for a in m2 for b in hair) < 30 or (
                            all(neutral[a] for a in m2) and all(neutral[b] for b in hair))
                        if near_hue and adj[np.ix_(m2, hair)].sum() > 0:
                            hair = hair + mats_l.pop(j)
                            grown = True
                            break
                if hair:
                    groups["hair"] = hair
                if low and mass[low].sum() >= 4:
                    mats_l.append(low)

        # clothing & extra roles: remaining materials by lower-portrait mass
        mats_l.sort(key=lambda m: -(n_low[m].sum() * 2 + n_main[m].sum()))
        names = [r.name for r in self.roles]
        if "light" in names:
            li = [j for j, m in enumerate(mats_l)
                  if all(neutral[i] for i in m) and max(C[i, 0] for i in m) > 0.8]
            if li:
                groups["light"] = mats_l.pop(li[0])
        for name in ("cloth_a", "cloth_b", "cloth_c", "accent", "metal"):
            if name in names and mats_l:
                groups[name] = mats_l.pop(0)
        if mats_l:
            notes.append(f"{len(mats_l)} colour group(s) left without a role (mapped to nearest)")

        result = {}
        empty = []
        for r in self.roles:
            g = groups.get(r.name)
            r.mask = None
            if g:
                pm = np.zeros(fg.shape, bool)
                pm[ys, xs] = np.isin(lbls, g)
                r.mask = pm if pm.any() else None
            if r.mask is None and r.count > 0:
                notes.append(f"no region found for {r.label}: its {r.count} colour(s) were given "
                             f"to other roles")
                empty.append(r)
        # a role without pixels would only waste palette slots: give it 0 colours
        # and hand the freed slots to the roles with the most colour variety
        freed = 0
        for r in empty:
            freed += r.count
            r.count = 0
        if freed:
            nclust = {r.name: len(groups.get(r.name) or []) for r in self.roles}
            while freed > 0:
                best, best_v = None, 0.0
                for r in self.roles:
                    if r.mask is None or r.count >= min(MAX_RAMP - 1, 5):
                        continue
                    spare = nclust.get(r.name, 0) - r.count
                    if spare <= 0:
                        continue
                    v = spare * float(r.mask.sum()) / (r.count + 1)
                    if v > best_v:
                        best, best_v = r, v
                if best is None:
                    break
                best.count += 1
                freed -= 1
        for r in self.roles:
            self._update_centers(r)
            self._rematch(r)
            result[r.name] = int(r.mask.sum()) if r.mask is not None else 0
        return result

    # ---- palette / render / export --------------------------------------
    @property
    def background(self):
        return self.original_palette.colors[0] if self.original_palette else self._background

    def palette(self) -> list[tuple[int, int, int]]:
        self.duplicates = []
        if self.original_palette:
            return list(self.original_palette.for_output(self.custom_engine))
        pal = [tuple(self.background), tuple(self.outline)]
        for r in self.roles:
            for c in (r.ramp or [])[: max(0, r.count)]:
                c = tuple(int(v) for v in c)
                if c in pal:
                    self.duplicates.append(f"{r.label}: {_hex(c)} already in palette")
                    continue
                pal.append(c)
        return pal[:self.role_limit]

    def _render_cache_key(self, pal):
        import hashlib
        def _mk(m):
            return None if m is None else hashlib.blake2b(np.ascontiguousarray(m).tobytes(), digest_size=16).digest()
        roles_key = tuple((r.name, r.count, tuple(r.ramp or []), r.lock,
                           tuple(r.custom) if r.custom else None, _mk(r.mask)) for r in self.roles)
        recolor_key = tuple(sorted((k, _mk(v)) for k, v in self.recolor.items()))
        return (tuple(pal), self.custom_engine, self.stray_mode,
                tuple(sorted((str(k), repr(v)) for k, v in self.frame_fix.items())),
                tuple(sorted((k, repr(v)) for k, v in self.pixel_edits.items())),
                roles_key, recolor_key,
                (tuple(self.original_palette.colors), tuple(self.original_palette.full_colors),
                 tuple(self.original_palette.omitted)) if self.original_palette else None,
                _mk(self.reference) if (self._reference_distinct and self.reference is not None) else None,
                _mk(self.small))

    def render_indices(self) -> tuple[np.ndarray, list]:
        """(112,128) int palette indices + palette."""
        pal = self.palette()
        _key = self._render_cache_key(pal)
        _cache = getattr(self, "_render_cache", None)
        if _cache is not None and _cache[0] == _key:
            self.before_cleanup = _cache[2].copy()
            self.stray_mask = None if _cache[3] is None else _cache[3].copy()
            self.stray_info = dict(_cache[4])
            self.frame_info = dict(_cache[5])
            return _cache[1].copy(), list(pal)
        if self.original_palette:
            # Match the downscaled input directly. Role reduction can already
            # have collapsed two distinct shades into one by the render stage.
            fg = self.fg_mask
            out = np.zeros(fg.shape, np.int32)
            if self.custom_engine:
                # Large palettes can contain valid shades very close to the
                # background. Preserve exact matches even inside its tolerance.
                from scipy.spatial import cKDTree
                distance, ids = cKDTree(_lab(pal[1:])).query(self.lab)
                opaque = self.small[..., 3] >= E.ALPHA_CUTOFF
                fg = (fg | (distance < 1e-7)) & opaque
                out[fg] = 1 + ids[fg]
            else:
                out[fg] = 1 + E._sqdist(self.lab[fg], _lab(pal[1:])).argmin(1)
            skin_ids = ()
            for role in self.roles:
                if role.name == "skin" and role.mask is not None:
                    hits = np.bincount(out[role.mask & fg], minlength=len(pal))
                    total = np.bincount(out[fg], minlength=len(pal))
                    skin_ids = np.flatnonzero(2 * hits > total)
        else:
            out, skin_ids = self._role_indices(pal)
        self.before_cleanup = np.array(pal, np.uint8)[out]
        out, self.frame_info = fe_frames.clean_sheet(out, pal, self.frame_fix, skin_ids=skin_ids)
        mode = self.stray_mode if self.stray_mode in STRAY_MODES else "Reference"
        params = STRAY_MODES[mode]
        reference = self.reference if (self._reference_distinct and params is not None and params[1]) else None
        # The eyes stay untouched in every mode; with a reference the ring is wider (brows
        # and lash flicker a generation was asked to change sit just outside it) and the
        # mouth frames are protected too - clean_sheet already rebuilt those from the face,
        # and an expression edit legitimately redraws a few lip pixels there.
        protect = self._eye_zone(expand=2 if mode == "Reference" else 1)
        if mode == "Reference" and self._reference_distinct:
            if protect is None:
                protect = _box_mask(MOUTH_BOX)
            else:
                protect = protect | _box_mask(MOUTH_BOX)
        if params is None:
            removed = 0
            ref = self.reference if self._reference_distinct else None
            self.stray_mask = suspect_cells(out, pal, self.lab, ref, protect)
        else:
            max_shade, _use_ref, blobs = params
            out, removed, self.stray_mask = remove_stray(
                out, pal, max_shade, protect=protect, reference=reference,
                small_lab=self.lab, blobs=blobs)
        self.stray_info = {"removed": removed, "left": int(self.stray_mask.sum())}
        if self.pixel_edits:
            pal_lab = _lab(pal)
            nearest: dict[tuple[int, int, int], int] = {}
            for (y, x), colour in self.pixel_edits.items():
                if not (0 <= y < out.shape[0] and 0 <= x < out.shape[1]):
                    continue
                if colour is None:
                    out[y, x] = 0
                else:
                    idx = nearest.get(colour)
                    if idx is None:
                        idx = int(np.argmin(((pal_lab - _lab([colour])[0]) ** 2).sum(1)))
                        nearest[colour] = idx
                    out[y, x] = idx
                if self.stray_mask is not None:
                    self.stray_mask[y, x] = False      # hand edits are intentional, never "stray"
            self.stray_info["left"] = int(self.stray_mask.sum()) if self.stray_mask is not None else 0
        self._render_cache = (_key, out.copy(), np.array(self.before_cleanup, copy=True),
                              None if self.stray_mask is None else self.stray_mask.copy(),
                              dict(self.stray_info), dict(self.frame_info))
        return out, pal

    def _role_indices(self, pal):
        idx_of = {c: i for i, c in enumerate(pal)}
        # Switching back to GBA may leave extra role shades. Keep the user's
        # ramps intact and fit only the output to the available slots.
        if self.used_slots() > self.role_limit:
            for r in self.roles:
                for color in r.ramp or []:
                    if tuple(color) not in idx_of:
                        idx_of[tuple(color)] = 1 + int(E._sqdist(_lab([color]), _lab(pal[1:])).argmin())
        h, w = self.lab.shape[:2]
        out = np.zeros((h, w), np.int32)
        fg = self.fg_mask
        # source-side centres -> palette index
        src_c = [self.src_outline]
        dst_i = [1]
        role_src = {}
        for r in self.roles:
            ramp = (r.ramp or [])[: max(0, r.count)]
            if not ramp:
                continue
            ids = [idx_of.get(tuple(int(v) for v in c), 1) for c in ramp]
            if r.centers is not None and len(r.centers) == len(ramp):
                cent = r.centers
            else:
                cent = _lab(ramp)
            role_src[r.name] = (cent, ids)
            src_c.extend(list(cent))
            dst_i.extend(ids)
        src_c = np.array(src_c, np.float64)
        dst_i = np.array(dst_i, np.int32)
        owner = np.full((h, w), -1, np.int32)
        for k, r in enumerate(self.roles):
            if r.mask is not None and r.name in role_src:
                owner[r.mask & fg] = k
        # unmasked fg: nearest source centre over everything
        un = fg & (owner < 0)
        if un.any():
            out[un] = dst_i[np.argmin(E._sqdist(self.lab[un], src_c), 1)]
        for k, r in enumerate(self.roles):
            sel = owner == k
            if not sel.any():
                continue
            cent, ids = role_src[r.name]
            cc = np.concatenate([self.src_outline[None], cent], 0)
            ii = np.array([1] + list(ids), np.int32)
            out[sel] = ii[np.argmin(E._sqdist(self.lab[sel], cc), 1)]
        # recoloured regions: map by lightness rank onto [outline + ramp]
        pal_l = _lab(pal)[:, 0]
        for name, m in self.recolor.items():
            try:
                r = self.role(name)
            except KeyError:
                continue
            ramp = (r.ramp or [])[: max(0, r.count)]
            sel = m & fg
            if not ramp or not sel.any():
                continue
            ids = [idx_of.get(tuple(int(v) for v in c), 1) for c in ramp]
            if len(ramp) >= 3:          # short ramps (2-colour eyes) would lose a
                ids = [1] + ids         # whole tone to the outline otherwise
            ids = np.array(ids, np.int32)
            tl = pal_l[ids]
            L = self.lab[..., 0][sel]
            lo, hi = np.percentile(L, 2), np.percentile(L, 98)
            t = np.clip((L - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
            want = tl.min() + t * (tl.max() - tl.min())
            out[sel] = ids[np.argmin(np.abs(want[:, None] - tl[None, :]), 1)]
        out[~fg] = 0
        skin_ids = role_src["skin"][1] if "skin" in role_src else ()
        return out, skin_ids

    def _eye_zone(self, expand: int = 1):
        """The eyes role plus a ring of cells around it: highlights and iris dots stay untouched."""
        try:
            m = self.role("eyes").mask
        except KeyError:
            return None
        if m is None or not m.any():
            return None
        m = np.asarray(m, bool)
        for _ in range(max(0, int(expand))):
            m = m | (_neighbour_stack(m.astype(np.int32)) == 1).any(-1)
        return m

    def render(self) -> np.ndarray:
        idx, pal = self.render_indices()
        p = np.array(pal, np.uint8)
        rgba = np.empty(idx.shape + (4,), np.uint8)
        rgba[..., :3] = p[idx]
        rgba[..., 3] = 255
        return rgba

    def export_png(self, path: str) -> None:
        if len(self.palette()) <= INDEXED_MAX:
            return self.export_indexed(path)
        from PIL import Image
        rgb = self.render()[..., :3]
        Image.fromarray(rgb).save(path, format="PNG")
        with Image.open(path) as chk:
            if chk.mode != "RGB" or not np.array_equal(np.asarray(chk), rgb):
                raise IOError("saved RGB PNG pixels differ from the render")

    def export_indexed(self, path: str) -> None:
        from PIL import Image
        idx, pal = self.render_indices()
        if len(pal) > INDEXED_MAX:
            raise ValueError("More than 256 colours require RGB PNG export.")
        table = list(pal) if self.custom_engine else pal + [self.background] * (MAX_COLORS - len(pal))
        im = Image.fromarray(idx.astype(np.uint8), "P")
        im.putpalette([v for c in table for v in c])
        im.save(path, format="PNG", optimize=False)
        # verify by re-reading
        with Image.open(path) as chk:
            chk.load()
            if chk.mode != "P":
                raise IOError(f"saved PNG is mode {chk.mode}, expected P")
            cp = chk.getpalette()
            got = np.array(chk)
        if tuple(cp[:3]) != tuple(self.background):
            raise IOError("index 0 of the saved palette is not the background")
        if got.shape != (OUT_H, OUT_W) or int(got.max()) >= len(pal):
            raise IOError("saved PNG has wrong size or invalid palette indices")
        if cp != [v for c in table for v in c] or not np.array_equal(got, idx):
            raise IOError("saved PNG palette or pixels differ from the render")

    def save_palette(self, path: str) -> None:
        E.save_palette(path, self.palette())

    # ---- persistence ------------------------------------------------------
    def to_dict(self) -> dict:
        def pack(m):
            if m is None:
                return None
            return base64.b64encode(np.packbits(m.reshape(-1)).tobytes()).decode("ascii")
        return {
            "version": 1, "set": self.set_key, "use_refs": self.use_refs,
            "custom_engine": self.custom_engine,
            "stray_mode": self.stray_mode,
            "reference": ({"name": self.reference_name,
                           "small": base64.b64encode(self.reference.tobytes()).decode("ascii")}
                          if self.reference is not None else None),
            "original_palette": ({"name": self.original_palette.name,
                                  "colors": [_hex(c) for c in self.original_palette.colors],
                                  "full_colors": [_hex(c) for c in self.original_palette.full_colors],
                                  "omitted": [_hex(c) for c in self.original_palette.omitted]}
                                 if self.original_palette else None),
            "pixel_edits": [[y, x, _hex(c) if c is not None else None]
                            for (y, x), c in sorted(self.pixel_edits.items())],
            "roles": [{"name": r.name, "label": r.label, "count": r.count,
                       "mask": pack(r.mask), "ramp": [_hex(c) for c in (r.ramp or [])],
                       "ramp_id": r.ramp_id, "lock": r.lock,
                       "custom": [_hex(c) for c in r.custom] if r.custom else None}
                      for r in self.roles],
            "recolor": {k: pack(m) for k, m in self.recolor.items()},
            "frames": {k: (pack(v) if isinstance(v, np.ndarray) else
                           (list(v) if isinstance(v, tuple) else v))
                       for k, v in self.frame_fix.items()},
        }

    @classmethod
    def from_dict(cls, d: dict, src_rgba, lib=None) -> "PortraitProject":
        p = cls(src_rgba, d.get("set", "elibe"), lib, use_refs=d.get("use_refs", True))
        p.custom_engine = bool(d.get("custom_engine", False))
        if d.get("stray_mode") in STRAY_MODES:
            p.stray_mode = d["stray_mode"]
        for y, x, c in d.get("pixel_edits") or []:
            p.pixel_edits[(int(y), int(x))] = _rgb(c) if c else None
        if ref := d.get("reference"):
            try:
                raw = np.frombuffer(base64.b64decode(ref["small"]), np.uint8)
                if raw.size == OUT_H * OUT_W * 4:
                    p.reference = raw.reshape(OUT_H, OUT_W, 4).copy()
                    p.reference_name = str(ref.get("name", "") or "")
                    p._reference_distinct = not np.array_equal(p.reference, p.small)
            except (ValueError, KeyError):
                pass
        if source := d.get("original_palette"):
            p.original_palette = OriginalPalette(source["name"], tuple(map(_rgb, source["colors"])),
                                                 tuple(map(_rgb, source.get("omitted", []))),
                                                 tuple(map(_rgb, source.get("full_colors", []))))
        p.roles = []
        n = OUT_H * OUT_W
        for rd in d.get("roles", []):
            m = None
            if rd.get("mask"):
                bits = np.unpackbits(np.frombuffer(base64.b64decode(rd["mask"]), np.uint8))[:n]
                m = bits.reshape(OUT_H, OUT_W).astype(bool)
            r = RoleState(rd["name"], rd.get("label", rd["name"]), int(rd.get("count", 0)), m,
                          [_rgb(c) for c in rd.get("ramp", [])], rd.get("ramp_id"))
            if rd.get("lock") in ("image", "custom"):
                r.lock = rd["lock"]
                r.custom = [_rgb(c) for c in rd["custom"]] if rd.get("custom") else None
            p.roles.append(r)
            p._update_centers(r)
        for k, b in (d.get("recolor") or {}).items():
            bits = np.unpackbits(np.frombuffer(base64.b64decode(b), np.uint8))[:n]
            p.recolor[k] = bits.reshape(OUT_H, OUT_W).astype(bool)
        fr = d.get("frames")
        if isinstance(fr, dict):
            nf = fe_frames.PART_W * fe_frames.PART_H
            for k in p.frame_fix:
                v = fr.get(k)
                if k in ("eyes", "mouth", "blink"):
                    p.frame_fix[k] = bool(v) if v is not None else True
                elif k.endswith("_xy"):
                    p.frame_fix[k] = (int(v[0]), int(v[1])) if v else None
                elif v:
                    bits = np.unpackbits(np.frombuffer(base64.b64decode(v), np.uint8))[:nf]
                    p.frame_fix[k] = bits.reshape(fe_frames.PART_H, fe_frames.PART_W).astype(bool)
        return p


def _segment_colors(lab: np.ndarray, tol: float = 0.04, max_k: int = 40, min_px: int = 3):
    """Leader clustering of OKLab pixels (heaviest colour first) refined by
    Lloyd; tiny clusters (< min_px) are merged away.  Returns (centres
    sorted dark->light, labels)."""
    lab = np.asarray(lab, np.float64)
    q = np.round(lab / 0.01).astype(np.int64)
    keys, inv, cnt = np.unique(q[:, 0] * 1_000_000 + q[:, 1] * 1000 + q[:, 2],
                               return_inverse=True, return_counts=True)
    inv = inv.ravel()
    ulab = np.zeros((len(keys), 3))
    for j in range(3):
        ulab[:, j] = np.bincount(inv, weights=lab[:, j], minlength=len(keys)) / cnt
    w = cnt.astype(np.float64)
    while True:
        lbl = E._leader_clusters(ulab, w, tol)
        mass = np.bincount(lbl, weights=w)
        keep = np.where(mass >= min_px)[0]
        if len(keep) <= max_k or tol > 0.2:
            break
        tol *= 1.25
    if len(keep) == 0:
        keep = np.array([int(np.argmax(mass))])
    cent = np.stack([np.bincount(lbl, weights=w * ulab[:, j], minlength=len(mass))
                     for j in range(3)], 1) / np.maximum(mass, 1e-12)[:, None]
    cent = cent[keep]
    cent, ul, _ = E._lloyd(ulab, w, cent, 10)
    order = np.argsort(cent[:, 0], kind="stable")
    remap = np.empty(len(cent), int)
    remap[order] = np.arange(len(cent))
    return cent[order], remap[ul][inv]


def _prune_skin(g, seed, L, hue, mass, n_main, n_top, tol: float = 18.0):
    """Drop hue-chain skin members that are too yellow for their lightness.

    GBA skin shades get redder as they darken, while blonde / light-brown
    hair stays yellow at every lightness - so where the two touch (or the
    mouth frames show hair) the plain hue chain swallows the hair.  Fit
    hue ~ lightness on the members that clearly are not hair (little mass in
    the top band of the main portrait) and drop members more than ``tol``
    degrees yellower than that line.  Returns (kept, dropped)."""
    g = list(g)
    if len(g) < 4:
        return g, []
    gi = np.array(g)
    top_f = n_top[gi] / np.maximum(n_main[gi], 1)
    sure = gi[(top_f < 0.12) & (n_main[gi] >= 3)]
    if len(sure) < 3 or np.ptp(L[sure]) < 0.12:
        return g, []
    w = np.sqrt(mass[sure])
    hs = hue[sure]
    # unwrap hues around the seed so 350 and 10 fit on one line
    ref = hue[seed]
    hs = ref + (hs - ref + 180.0) % 360.0 - 180.0
    slope, icpt = np.polyfit(L[sure], hs, 1, w=w)
    slope = max(float(slope), 0.0)              # skin never gets yellower as it darkens
    if slope == 0.0:
        icpt = float(np.average(hs, weights=w))
    hi = ref + (hue[gi] - ref + 180.0) % 360.0 - 180.0
    pred = icpt + slope * L[gi]
    bad = (hi - pred > tol) & (gi != seed)
    return [int(i) for i in gi[~bad]], [int(i) for i in gi[bad]]


def snap15(c) -> tuple[int, int, int]:
    """Nearest GBA (15-bit, 5 bits per channel) colour, written the way FE
    palettes are usually shown: each channel a multiple of 8, 0..248."""
    return tuple(int(min(248, max(0, math.floor(int(v) / 8.0 + 0.5) * 8))) for v in c[:3])


def ramp_from_colors(colors, n: int, snap: bool = True) -> list[tuple[int, int, int]]:
    """n colours dark->light from any list of colours: sorted by OKLab
    lightness and, when the length differs, resampled along the ramp."""
    cols = [tuple(int(v) for v in _rgb(c)[:3]) if isinstance(c, str) else tuple(int(v) for v in c[:3])
            for c in colors]
    if n <= 0 or not cols:
        return []
    lab = _lab(cols)
    order = np.argsort(lab[:, 0], kind="stable")
    lab, cols = lab[order], [cols[i] for i in order]
    if len(cols) != n:
        lab = _resample_lab(lab, n)
        cols = [tuple(int(v) for v in c) for c in E._lab_to_rgb_u8(lab)]
    if snap:
        cols = [snap15(c) for c in cols]
    return cols


def colors_from_pixels(rgb, n: int, snap: bool = True) -> list[tuple[int, int, int]]:
    """n representative colours (dark->light) of an (N,3) uint8 pixel array:
    OKLab k-means weighted by pixel count."""
    px = np.asarray(rgb, np.uint8).reshape(-1, 3)
    if n <= 0 or len(px) == 0:
        return []
    keys, cnt = np.unique(px, axis=0, return_counts=True)
    lab = E._to_lab(keys).astype(np.float64)
    cent, _ = _kmeans(lab, min(n, len(keys)), w=cnt.astype(np.float64))
    cols = [tuple(int(v) for v in c) for c in E._lab_to_rgb_u8(np.asarray(cent))]
    return ramp_from_colors(cols, n, snap)


def _resample_lab(lab: np.ndarray, n: int) -> np.ndarray:
    """Linear resample of a dark->light OKLab ramp to n entries."""
    if len(lab) == 1:
        return np.repeat(lab, n, 0)
    t = np.linspace(0, len(lab) - 1, n)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(lab) - 1)
    f = (t - i0)[:, None]
    return lab[i0] * (1 - f) + lab[i1] * f
