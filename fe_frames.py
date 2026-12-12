"""Frame cleanup for GBA Fire Emblem portrait sheets (no GUI code).

The game pastes a whole 32x16 eye or mouth frame over the face.  Every frame pixel that
differs from the face shows up when the frame is on screen, so stray pixels the
downscale left around the edges of a frame (a hair strand one shade off, a jaw-line
pixel, a strip of background where the generator forgot the hair) flicker while the
portrait blinks or talks.

clean_sheet() rebuilds each frame from the face itself and copies over only the part
that really animates: the eyes in the eye frames, the mouth in the mouth frames.

    1. find where the frames line up with the face, to the pixel (frames drawn a few
       pixels off the 8-px tile grid are shifted back into place);
    2. 'moving' pixels = pixels where the frames disagree with the face *and* with each
       other (junk that is the same in every frame is not animation);
    3. the strongest moving blobs (by colour change, so a one-shade hair flicker loses
       to an opening mouth) are the eyes / mouth; small far-off specks are dropped;
    4. each frame = the face, with that frame's changes inside a small zone around
       the blobs copied in.  Painted 'always keep' / 'never keep' masks override 3-4.

Works on palette-index images (sheet: (112,128) ints, index 0 = background).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage, signal

TILE = 8
FACE_W, FACE_H = 96, 80
PART_W, PART_H = 32, 16
MAX_TX = (FACE_W - PART_W) // TILE     # 8
MAX_TY = (FACE_H - PART_H) // TILE     # 8
EYE_SLOTS = ((96, 48), (96, 64))       # half-closed, closed
KINDS = ("eyes", "mouth")
SHIFT = 4                              # frames may be off the tile grid by up to this
MIN_SCORE = 0.5                        # below this the frames don't belong at the box
SEED_DE = 0.10                         # OKLab change that counts as a real (non-flicker) change
ZONE = 2                               # px around the moving blobs whose changes are kept
_SQ = np.ones((3, 3), bool)
DEFAULT_TILE = {"eyes": (4, 3), "mouth": (4, 6)}   # usual boxes, for ties / no match


def mouth_slot(n: int) -> tuple[int, int]:
    return 32 * (n % 3), 80 + 16 * (n // 3)


def slots(kind: str):
    return list(EYE_SLOTS) if kind == "eyes" else [mouth_slot(n) for n in range(6)]


def default_settings() -> dict:
    return {"eyes": True, "mouth": True, "blink": True, "eye_xy": None, "mouth_xy": None,
            **{f"{scope}_{action}": None for kind in KINDS
               for scope in [kind] + [f"{kind}_{i}" for i in range(len(slots(kind)))]
               for action in ("keep", "drop")}}


def _frames(sheet, kind):
    return [sheet[y:y + PART_H, x:x + PART_W] for x, y in slots(kind)]


def _usable(frames):
    """Frames with something drawn in them (a mouth alone on background counts)."""
    return [f for f in frames if int((f != 0).sum()) >= 4 and len(np.unique(f)) > 1]


def _anchor(frames):
    """Frames solid enough to line up against the face (fall back to all drawn ones)."""
    big = [f for f in frames if int((f != 0).sum()) >= 26]
    return big or frames


def score_map(face, frames):
    """M[oy + SHIFT, ox + SHIFT] = mean over frames of the share of the frame's drawn
    pixels that equal the face when the frame's top-left sits on face pixel (ox, oy),
    for every ox in [-SHIFT, FACE_W - PART_W + SHIFT] (same for oy).  Parts falling
    off the face count as mismatches."""
    g = np.full((FACE_H + 2 * SHIFT, FACE_W + 2 * SHIFT), -1, np.int64)
    g[SHIFT:SHIFT + FACE_H, SHIFT:SHIFT + FACE_W] = face
    total = np.zeros((g.shape[0] - PART_H + 1, g.shape[1] - PART_W + 1))
    for f in frames:
        d = f != 0
        n = max(1, int(d.sum()))
        acc = np.zeros_like(total)
        for c in np.unique(f[d]):
            a = ((f == c) & d).astype(np.float64)
            b = (g == c).astype(np.float64)
            acc += np.rint(signal.correlate(b, a, mode="valid", method="fft"))
        total += acc / n
    return total / max(1, len(frames))


def _score_at(face, frames, ox, oy) -> float:
    """The score_map value at one offset (kept for callers / tests)."""
    return float(score_map(face, frames)[oy + SHIFT, ox + SHIFT])


def _near_tile(o, hi):
    return int(min(hi, max(0, math.floor(o / TILE + 0.5))))


def find_offset(face, frames, tile=None, grid_only=False, default=(4, 3)):
    """(ox, oy, score, near_tile, grid_tile).  (ox, oy) = the face pixel where the
    frames' top-left lines up best, over every pixel offset (or within SHIFT px of
    `tile` when given); near_tile = the tile box that offset belongs to; grid_tile =
    the tile whose unshifted placement fits best (what the game shows uncleaned).
    grid_only: only unshifted placements (for frames too small to line up reliably)."""
    M = score_map(face, frames)
    oys = np.arange(-SHIFT, FACE_H - PART_H + SHIFT + 1)
    oxs = np.arange(-SHIFT, FACE_W - PART_W + SHIFT + 1)
    gx = np.array([_near_tile(o, MAX_TX) for o in oxs])
    gy = np.array([_near_tile(o, MAX_TY) for o in oys])
    dist = np.abs(oys - gy * TILE)[:, None] + np.abs(oxs - gx * TILE)[None, :]
    key = M - 0.002 * dist                    # small preference for staying on the grid
    if tile is not None:
        tx, ty = tile
        ok = ((np.abs(oys - ty * TILE) <= SHIFT)[:, None] & (np.abs(oxs - tx * TILE) <= SHIFT)[None, :])
        key = np.where(ok, key, -np.inf)
    if grid_only:
        key = np.where(dist == 0, key, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(key)), key.shape)
    ox, oy = int(oxs[ix]), int(oys[iy])
    grid = max(((M[ty * TILE + SHIFT, tx * TILE + SHIFT],
                 -abs(tx - default[0]) - abs(ty - default[1]), tx, ty)
                for ty in range(MAX_TY + 1) for tx in range(MAX_TX + 1)))
    near = (int(gx[ix]), int(gy[iy]))
    # exactly half a tile off: two boxes are equally near - take the better-fitting one
    for ax, o in ((0, ox), (1, oy)):
        if o % TILE == TILE // 2:
            alt = list(near)
            alt[ax] = near[ax] + (1 if near[ax] * TILE < o else -1)
            hi = MAX_TX if ax == 0 else MAX_TY
            if 0 <= alt[ax] <= hi and (M[alt[1] * TILE + SHIFT, alt[0] * TILE + SHIFT]
                                       > M[near[1] * TILE + SHIFT, near[0] * TILE + SHIFT]):
                near = tuple(alt)
    if grid_only and tile is None:
        ox, oy, near = grid[2] * TILE, grid[3] * TILE, (grid[2], grid[3])
        return ox, oy, float(grid[0]), near, near
    return ox, oy, float(M[iy, ix]), near, (grid[2], grid[3])


def _aligned(face, frame, tile, ox, oy):
    """The frame as it should look at the tile box: content moved by the offset from
    the tile, uncovered pixels taken from the face."""
    tx, ty = tile
    bx, by = tx * TILE, ty * TILE
    win = face[by:by + PART_H, bx:bx + PART_W]
    out = win.copy()
    dx, dy = ox - bx, oy - by
    ys, xs = np.mgrid[0:PART_H, 0:PART_W]
    sy, sx = ys - dy, xs - dx
    ok = (sy >= 0) & (sy < PART_H) & (sx >= 0) & (sx < PART_W)
    out[ok] = frame[sy[ok], sx[ok]]
    return out, win


def _de(lab, a, b):
    return np.sqrt(((lab[a] - lab[b]) ** 2).sum(-1))


def _feature_zone(win, frames, lab, moving, strength, kind, skin_ids):
    """Look for movement supported by nearby skin, even for a single off-centre eye.

    On noisy renders the largest difference can be the hair or a whole jawline.
    For a blink, look for the patch of skin revealed when the eye closes. For
    speech, look for variation between mouth poses inside the face.
    """
    if not len(skin_ids):
        return None
    eyes = kind == "eyes"
    face_skin = np.isin(win, skin_ids)
    if eyes:
        closed = frames[-1]
        skin = np.isin(closed, skin_ids)
        change = (closed != win) & (closed != 0) & (win != 0)
        # Find each upper lash independently. Only a dark run covered by
        # lighter lid skin anchors an eye. A drifting strand of hair can form
        # a long vertical line but rarely has this horizontal support.
        light = lab[:, 0]
        lash = change & (skin | (win == 1)) & ~face_skin & (light[closed] - light[win] > 0.08)
        run = ndimage.convolve(lash.astype(int), np.ones((1, 5)), mode="constant")
        labels, n = ndimage.label(lash & (run >= 3), _SQ)
        sizes = np.bincount(labels.ravel())
        anchors = [i for i in range(1, n + 1) if sizes[i] >= 3]
        if anchors:
            zone = np.zeros_like(change)
            spans = []
            for i in sorted(anchors, key=lambda j: -sizes[j]):
                ys, xs = np.nonzero(labels == i)
                # Stray light pixels can split one iris into multiple runs.
                if any(xs.min() <= right + 1 and xs.max() >= left - 1 for left, right in spans):
                    continue
                spans.append((xs.min(), xs.max()))
                # A little space above the lash for the crease, more below
                # it for the iris and lowered lid, even on a sloping face.
                height = max(4, min(6, (int(np.ptp(xs)) + 5) // 2))
                zone[max(0, ys.min() - 1):max(ys.max() + 3, ys.min() + height + 1),
                     max(0, xs.min() - 2):xs.max() + 3] = True
                if len(spans) == 2:
                    break
            around = ndimage.binary_dilation(change & zone & (skin | face_skin | lash), _SQ)
            return zone & around & (win != 0)
        seed = change & (skin | face_skin) & (_de(lab, closed, win) >= 0.075)
        surface = face_skin | skin
    else:
        # Persistent differences from the face are poor evidence for a lip.
        seed = moving & (strength >= 0.065) & (win != 0)
        surface = face_skin
    density = ndimage.uniform_filter(surface.astype(float), size=5, mode="nearest")
    seed &= density >= (0.32 if eyes else 0.5)
    labels, n = ndimage.label(seed, _SQ)
    groups = []
    for i in range(1, n + 1):
        part = labels == i
        if part.sum() < (4 if eyes else 3):
            continue
        # Favour compact motion surrounded by skin. A long high-contrast
        # boundary should not outweigh the smaller, quieter lips.
        score = (np.minimum(strength[part], 0.22) * density[part] ** 2).sum()
        groups.append((score, i))
    if not groups:
        return None
    groups.sort(reverse=True)
    best, i = groups[0]
    core = labels == i
    if eyes:
        # No left/right split or shared eye height. A second cluster may be
        # a foreshortened eye, or there may only be one eye in this pose.
        for score, j in groups[1:]:
            if score < 0.16 * best:
                break
            part = labels == j
            if (part & skin & ~face_skin).sum() >= 2:
                core |= part
                break
    # Grow only into adjacent changes. Do not copy a rectangular margin of
    # hair, brow or cheek pixels just because it lies close to the feature.
    near = ndimage.binary_dilation(core, _SQ)
    return near & (win != 0) & (density >= 0.2)


def keep_masks(win, frames, lab, keep=None, drop=None, kind="mouth", skin_ids=()):
    """Per-frame bool masks of the pixels to copy from each (aligned) frame, plus
    (moving, kept_any, dropped_any) for display."""
    D = [(f != win) & (f != 0) for f in frames]
    U = np.zeros(win.shape, bool)
    for d in D:
        U |= d
    if len(frames) >= 2:
        # 'same in every frame' over the frames that draw the pixel: frames trimmed
        # to just the mouth on background must not make constant junk look animated
        ref = np.zeros(win.shape, frames[0].dtype)
        for f in frames:
            ref = np.where(ref == 0, f, ref)
        same = np.ones(win.shape, bool)
        for f in frames:
            same &= (f == ref) | (f == 0)
        V = U & ~same
        if V.sum() < 4:
            V = U
    else:
        V = U
    # colour change strength per pixel (largest over the frames)
    S = np.zeros(win.shape)
    for f, d in zip(frames, D):
        S = np.maximum(S, np.where(d, _de(lab, f, win), 0.0))
    zone = _feature_zone(win, frames, lab, V, S, kind, skin_ids)
    guided = zone is not None
    if not guided:
        zone = np.zeros(win.shape, bool)
    if not guided and V.any():
        lbl, n = ndimage.label(V, structure=_SQ)
        strong = (S >= SEED_DE) & V
        ids = np.arange(1, n + 1)
        weight = ndimage.sum(np.where(V, S, 0.0), lbl, ids)
        nstrong = ndimage.sum(strong, lbl, ids)
        weight = np.where(nstrong >= 2, weight, 0.0)        # needs a real change
        if not weight.any() and kind == "eyes":
            # Tiny low-contrast blinks may use two nearly identical dark
            # shades. Preserve compact, connected strokes in that case.
            low = U & (S >= 0.06)
            groups, count = ndimage.label(low, _SQ)
            sizes = np.bincount(groups.ravel())
            for j in sorted(range(1, count + 1), key=lambda j: -sizes[j])[:2]:
                if sizes[j] >= 4 and (V & (groups == j)).sum() >= 2:
                    zone |= groups == j
        if weight.max(initial=0.0) > 0:
            top = weight.max()
            want = 2 if kind == "eyes" else 1                 # eyes: one blob per eye
            order = [i for i in np.argsort(-weight) if weight[i] > 0]
            if kind != "eyes":
                # the mouth is the biggest strong change among the heavy blobs, not
                # just the heaviest (a dark line outweighs pale lips per pixel)
                heavy = [i for i in order if weight[i] >= 0.5 * top]
                first = max(heavy, key=lambda i: (nstrong[i], weight[i]))
                order = [first] + [i for i in order if i != first]
            kept = [ids[order[0]]]
            # the second eye: a real change of its own (a wink's other side is junk)
            if want == 2 and len(order) > 1 and weight[order[1]] >= 0.25 * top:
                kept.append(ids[order[1]])
            # further pieces of the same eye / mouth (a lip split from the teeth):
            # strong enough *and* right next to what is already kept
            near = ndimage.binary_dilation(np.isin(lbl, kept), _SQ, iterations=3)
            for i in order[len(kept):]:
                if weight[i] >= 0.35 * top and (near & (lbl == ids[i])).any():
                    kept.append(ids[i])
            # grow the zone from the strongly changed pixels only, so one-shade
            # flicker touching a blob doesn't widen it
            R = np.isin(lbl, kept) & strong
            zone = ndimage.binary_dilation(R, _SQ, iterations=ZONE)
            if kind == "eyes":
                # an eyelid covering the open eye's lash line changes those pixels
                # the same way in every frame (so they are not 'moving'); follow
                # strong changes that touch the eye so the old lashes don't float
                # (dark face pixels only - lashes / lid lines - and only a few px)
                dark = lab[win][..., 0] < 0.5
                zone |= ndimage.binary_dilation(R, _SQ, iterations=4,
                                                mask=U & (S >= SEED_DE)) & dark
    masks = []
    if guided:
        # A disconnected dot or pair beside the moving feature can persist
        # across several frames. Do not mistake that persistence for a lid.
        components, _ = ndimage.label(zone & U, _SQ)
        sizes = np.bincount(components.ravel())
        zone &= sizes[components] >= 3
    for d in D:
        m = d & zone
        if guided and m.sum() >= 4:
            # Remove isolated flashes around a stroke. A tiny expression
            # made only of a few pixels should remain editable as drawn.
            connected = ndimage.convolve(m.astype(int), _SQ, mode="constant") > 1
            if (connected & m).sum() >= 3:
                m &= connected
        if keep is not None:
            m |= keep & d
        if drop is not None:
            m &= ~drop
        masks.append(m)
    kept_any = np.zeros(win.shape, bool)
    for m in masks:
        kept_any |= m
    return masks, V, kept_any, U & ~kept_any


# ---------------------------------------------------------------- blink frames
# The generator often draws the half-closed eye frame almost like the open eyes (the
# blink then looks like open -> open -> shut), and sometimes paints flat lid skin over
# hair or brow above the eyes in the closed frame.  These fixes only use colours
# already in the face and the frames.
LASH_FRAC = 0.4         # open pixel counts as lash if L <= Lmin + LASH_FRAC*(Lskin - Lmin)
MIN_LASH = 4            # px of lash needed for a blob to count as an eye
CREASE_DL = 0.05        # darkening by this much one row above the lash = crease, kept
MAX_REVERT = 0.4        # undo at most this share of the closed frame's changes
HALF_DARK_DL = 0.12     # half-blink: lash = darkest eye colour + this
HALF_SHIFT = 0.35       # the lid drops by this share of the eye's height
HALF_BAND = 2           # rows of lash carried down with the lid


def fix_closed(win, closed, lab, protect=None):
    """Undo closed-frame changes above the open eyes' upper lash line (lid skin
    painted over hair / brow).  Kept: everything from the lash line down within the
    eye's columns (+-1 px), a darker crease one row above it, dark lid-line pixels
    joined to that, and `protect` (painted 'always keep').  Returns (closed frame,
    pixels reverted)."""
    L = lab[:, 0]
    d = closed != win
    if not d.any() or ((closed == 0) & (win != 0)).any():
        return closed, 0
    painted = closed[d]
    cnt = np.bincount(painted, minlength=len(L))
    lskin = L[np.nonzero(cnt >= 0.2 * cnt.max())[0]].max()
    lmin = L[win[d]].min()
    thr = lmin + LASH_FRAC * (lskin - lmin)
    H, W = win.shape
    lash = d & (L[win] <= thr)
    lbl, n = ndimage.label(ndimage.binary_dilation(lash, _SQ, iterations=2))
    keep = np.zeros_like(d)
    for e in range(1, n + 1):
        m = (lbl == e) & lash
        if m.sum() < MIN_LASH:
            continue
        xs = np.nonzero(m.any(0))[0]
        top = np.full(W + 2, H, int)
        for x in xs:
            top[x + 1] = np.nonzero(m[:, x])[0].min()
        sm = np.minimum(np.minimum(top[:-2], top[1:-1]), top[2:])
        for x in range(max(0, xs.min() - 1), min(W, xs.max() + 2)):
            t = sm[x]
            if t >= H:
                continue
            keep[t:, x] = True
            if t >= 1 and d[t - 1, x] and L[closed[t - 1, x]] <= L[win[t - 1, x]] - CREASE_DL:
                keep[t - 1, x] = True
    if not keep.any():
        return closed, 0
    lid = d & (L[closed] <= thr)
    keep |= ndimage.binary_propagation(keep & d, structure=_SQ, mask=(keep & d) | lid)
    if protect is not None:
        keep |= protect
    rev = d & ~keep
    n_rev = int(rev.sum())
    if n_rev == 0 or n_rev > MAX_REVERT * int(d.sum()):
        return closed, 0
    out = closed.copy()
    out[rev] = win[rev]
    return out, n_rev


def _lash_l(Lw, m):
    """Lightness of the upper lash: per column, the darkest of the top 3 changed
    pixels; median over the columns (a black pupil can be darker than the lash)."""
    v = []
    for x in np.nonzero(m.any(0))[0]:
        ys = np.nonzero(m[:, x])[0][:3]
        v.append(Lw[ys, x].min())
    return float(np.median(v)) if v else 1.0


def _dark_level(Lw, m, lmin, dl):
    """Darkness cut-off for lash in eye blob m: near the darkest pixel, or near the
    lash itself when the pupil is much darker (capped so skin never counts)."""
    return max(lmin + dl, min(_lash_l(Lw, m) + 0.03, lmin + 0.35))


def _shift_eyes(win, closed, L):
    """The (up to two) eyes: biggest blobs of closed-frame change with real lash in
    the open frame and a dark lid line in the closed one."""
    d = closed != win
    lbl, n = ndimage.label(ndimage.binary_dilation(d, _SQ), structure=_SQ)
    if n == 0:
        return []
    Lw, Lc = L[win], L[closed]
    lmin = min(Lw[d].min(), Lc[d].min())
    sizes = ndimage.sum(d, lbl, range(1, n + 1))
    out = []
    for i in sorted(range(n), key=lambda i: (-sizes[i], i)):
        m = (lbl == i + 1) & d
        if sizes[i] < 6:
            continue
        dark = _dark_level(Lw, m, lmin, 0.13)
        if sizes[i] < 6 or (m & (Lw <= dark)).sum() < 3 or (m & (Lc <= dark)).sum() < 2:
            continue
        out.append(m)
        if len(out) == 2:
            break
    return out


def make_half(win, closed, lab):
    """A half-closed eye frame from the open eyes and the closed frame: per column the
    upper lash (and a band of it) slides down a third of the eye, with lid skin above
    it taken from the closed frame."""
    L = lab[:, 0]
    Lw, Lc = L[win], L[closed]
    H = win.shape[0]
    half = win.copy()
    for m in _shift_eyes(win, closed, L):
        dark_l = _dark_level(Lw, m, Lw[m].min(), HALF_DARK_DL)
        skin_l = dark_l + 0.15
        dk = m & (Lw <= dark_l)
        semi = m & (Lw <= skin_l)
        cols, runs = {}, []
        for x in range(win.shape[1]):
            ys = np.nonzero(dk[:, x])[0]
            if len(ys) == 0:
                continue
            top = ys.min()
            while top > 0 and semi[top - 1, x]:
                top -= 1
            bot = np.nonzero(m[:, x])[0].max()
            r = 1
            while top + r < H and Lw[top + r, x] <= skin_l:
                r += 1
            cols[x] = (top, bot)
            runs.append(r)
        if len(cols) < 3:
            continue
        xs = sorted(cols)
        B = int(min(HALF_BAND, np.median(runs)))
        hts = np.array([cols[x][1] - cols[x][0] + 1 for x in xs])
        S = max(1, int(round(HALF_SHIFT * np.percentile(hts, 75))))
        s = np.array([min(S, max(0, cols[x][1] - cols[x][0] - B)) for x in xs])
        for i in range(1, len(s)):                 # no steps of more than 1 px
            s[i] = min(s[i], s[i - 1] + 1)
        for i in range(len(s) - 2, -1, -1):
            s[i] = min(s[i], s[i + 1] + 1)
        skin_px = closed[m & (Lc > skin_l)]
        skin = int(np.bincount(skin_px, minlength=len(L)).argmax()) if len(skin_px) else None
        for x, sx in zip(xs, s):
            top, bot = cols[x]
            if sx == 0:
                continue
            band = win[top:top + B, x].copy()
            for y in range(top, top + sx):
                if Lc[y, x] > skin_l:
                    c = closed[y, x]
                elif top > 0 and Lw[top - 1, x] > skin_l:
                    c = win[top - 1, x]
                else:
                    c = skin if skin is not None else win[y, x]
                half[y, x] = c
            for k, v in enumerate(band):
                if top + sx + k < H:
                    half[top + sx + k, x] = v
    return half


def _eye_inside(win, closed, lab):
    """The open eyes' inside (iris / white / pupil, below the upper lash), as far as
    the closed frame covers it."""
    L = lab[:, 0]
    Lw = L[win]
    d = (closed != win) & (win != 0)
    de = _de(lab, win, closed)
    strong = d & (de >= 0.08)
    lbl, n = ndimage.label(strong, structure=_SQ)
    out = np.zeros(win.shape, bool)
    if n == 0:
        return out
    ids = np.arange(1, n + 1)
    w = ndimage.sum(de * strong, lbl, ids)
    sizes = ndimage.sum(strong, lbl, ids)
    order = [i for i in np.argsort(-w, kind="stable") if sizes[i] >= 6]
    for j, i in enumerate(order[:2]):
        if j and w[i] < 0.25 * w[order[0]]:
            break
        comp = lbl == ids[i]
        lmin = Lw[comp].min()
        dark = comp & (Lw <= lmin + 0.15)
        cc = closed[comp]
        skinset = np.unique(cc[L[cc] >= np.median(L[cc])])
        eyepx = comp & ~np.isin(win, skinset)
        for x in np.nonzero(dark.any(0))[0]:
            t = np.nonzero(dark[:, x])[0].min()
            b = np.nonzero(eyepx[:, x])[0].max() if eyepx[:, x].any() else -1
            y = t
            while y <= b and Lw[y, x] <= lmin + 0.15:
                y += 1
            out[y:b + 1, x] = True
    return out & (closed != win)


def _hidden(win, frame, inside):
    """Median per-column share of the eyes' inside that `frame` covers."""
    eyec = np.unique(win[inside])
    hid = inside & ~np.isin(frame, eyec)
    cols = [float(hid[:, x].sum()) / inside[:, x].sum()
            for x in range(win.shape[1]) if inside[:, x].sum() >= 2]
    return float(np.median(cols)) if cols else None


def _drawn_eye_stroke(win, half, closed, inside, lab):
    """Look for a connected change across a visible eye after stabilization.

    A lash can move one row and still use only colours already inside the
    open eye. Test each eye separately so a tilt, fringe or wink is fine.
    """
    changed = (win != half) & (half != 0) & (win != 0)
    light = lab[:, 0]
    for eye in _shift_eyes(win, closed, light):
        labels, _ = ndimage.label(eye & changed, structure=_SQ)
        dark = _dark_level(light[win], eye, light[win[eye]].min(), HALF_DARK_DL)
        detail = inside | (light[win] <= dark) | (light[half] <= dark)
        for label, (_, xs) in enumerate(ndimage.find_objects(labels), 1):
            # Ignore isolated dots, short pairs and vertical edge flicker.
            if xs.stop - xs.start >= 3 and np.any((labels == label) & detail):
                return True
    return False


def weak_half(win, half, closed, synth, lab) -> bool:
    """Does the drawn half-closed frame barely close the eyes (so the blink reads as
    open, open, shut)?"""
    if np.array_equal(synth, win):
        return False                                  # no eye found to rebuild
    inside = _eye_inside(win, closed, lab)
    if _drawn_eye_stroke(win, half, closed, inside, lab):
        return False
    h_drawn = _hidden(win, half, inside)
    h_syn = _hidden(win, synth, inside)
    h_cl = _hidden(win, closed, inside)
    if h_drawn is not None and h_syn:
        return h_drawn < 0.6 * h_syn or (h_cl is not None and h_drawn < 0.25 * h_cl)
    e_half = float(_de(lab, win, half).sum())
    e_closed = float(_de(lab, win, closed).sum())
    return e_closed > 0 and e_half < 0.25 * e_closed


def clean_sheet(sheet: np.ndarray, pal, settings: dict | None = None, *, skin_ids=()):
    """Return (cleaned sheet, info).  `pal` = list of RGB tuples for the indices.
    info[kind] = dict(tile, shift, score, kept, dropped, status, overlay masks)."""
    import fe_image as E
    st = dict(default_settings())
    st.update(settings or {})
    out = sheet.copy()
    face = sheet[:FACE_H, :FACE_W]
    lab = E._to_lab(np.array(pal, np.uint8).reshape(-1, 3))
    info = {}
    for kind in KINDS:
        frames = _frames(sheet, kind)
        use = _usable(frames)
        user_tile = st.get("eye_xy" if kind == "eyes" else "mouth_xy")
        user_tile = tuple(user_tile) if user_tile is not None else None
        if not use:
            info[kind] = {"status": "no frames drawn", "tile": user_tile}
            continue
        anchor = _anchor(use)
        small = all(int((f != 0).sum()) < 26 for f in anchor)
        ox, oy, score, near, grid = find_offset(face, anchor, user_tile, grid_only=small,
                                                default=DEFAULT_TILE[kind])
        if len(anchor) < len(use):          # judge the fit on every drawn frame, by pixels
            n = [max(1, int((f != 0).sum())) for f in use]
            allsc = sum(float(score_map(face, [f])[oy + SHIFT, ox + SHIFT]) * k
                        for f, k in zip(use, n)) / sum(n)
            score = max(score, allsc)
        tile = user_tile if user_tile is not None else near
        d = {"tile": tile, "shift": (ox - tile[0] * TILE, oy - tile[1] * TILE), "score": score}
        info[kind] = d
        if not st.get(kind):
            d["status"] = "off"
            continue
        # frames that are only small strips on background (just the changed pixels)
        # can't be judged by how well they match the face: with a box set by hand they
        # stay where drawn and only get the face filled in around them
        if score < MIN_SCORE and not (small and user_tile is not None):
            if user_tile is None:
                # nothing lines up: show the box the game would use as drawn
                d.update(tile=grid, shift=(0, 0))
            d["status"] = (f"frames match the face only {score:.0%} here - left as drawn"
                           + ("; move the box onto them to fill in the face" if small else ""))
            continue
        live_idx = [i for i, f in enumerate(frames) if any(f is u for u in use)]
        aligned, win = {}, None
        for i in live_idx:
            aligned[i], win = _aligned(face, frames[i], tile, ox, oy)
        live = [aligned[i] for i in live_idx]
        masks, V, _, _ = keep_masks(
            win, live, lab, st.get(f"{kind}_keep"), st.get(f"{kind}_drop"), kind, skin_ids)
        sl = slots(kind)
        for i, m in zip(live_idx, masks):    # blank frames are left alone (the preview warns)
            x, y = sl[i]
            new = win.copy()
            new[m] = aligned[i][m]
            out[y:y + PART_H, x:x + PART_W] = new
        rebuilt = False
        if kind == "eyes" and st.get("blink") and 1 in live_idx:
            (hx, hy), (cx, cy) = sl
            half = out[hy:hy + PART_H, hx:hx + PART_W]
            pk, pd = st.get("eyes_keep"), st.get("eyes_drop")
            before_c = out[cy:cy + PART_H, cx:cx + PART_W].copy()
            closed, n_rev = fix_closed(win, before_c, lab, pk)
            if n_rev:
                out[cy:cy + PART_H, cx:cx + PART_W] = closed
            synth = make_half(win, closed, lab)
            if 0 not in live_idx or weak_half(win, half, closed, synth, lab):
                if pk is not None and 0 in live_idx:  # painted marks still win
                    synth[pk] = half[pk]
                if pd is not None:
                    synth[pd] = win[pd]
                if not np.array_equal(synth, win):
                    out[hy:hy + PART_H, hx:hx + PART_W] = synth
                    rebuilt = True
            d.update(closed_fixed=n_rev, half_rebuilt=rebuilt, half_present=0 in live_idx)
        # Single-frame marks override shared marks and synthesis. Compute the
        # preview dots from the final frames, including a newly generated lid.
        kept = np.zeros((len(sl), PART_H, PART_W), bool)
        removed = np.zeros_like(kept)
        for i, frame in enumerate(_frames(out, kind)):
            if i not in aligned and not (rebuilt and i == 0):
                continue
            src = aligned.get(i, win)
            pk = st.get(f"{kind}_{i}_keep")
            pd = st.get(f"{kind}_{i}_drop")
            if pk is not None and i in aligned:
                m = pk & (src != 0)
                frame[m] = src[m]
            if pd is not None:
                frame[pd] = win[pd]
            kept[i] = frame != win
            removed[i] = (src != win) & ~kept[i]
        d.update(status="cleaned", kept=int(kept.sum()), dropped=int(removed.sum()), moving=V,
                 kept_any=kept.any(0), dropped_any=removed.any(0) & ~kept.any(0),
                 kept_frames=kept, dropped_frames=removed)
    return out, info


def describe(info: dict, kind: str) -> str:
    d = info.get(kind) or {}
    st = d.get("status", "")
    if st == "off":
        return "off - frames are used as drawn"
    if st != "cleaned":
        return st
    sx, sy = d["shift"]
    msg = f"kept {d['kept']} px, removed {d['dropped']} stray px"
    if sx or sy:
        parts = []
        if sx:
            parts.append(f"{abs(sx)} px {'right' if sx > 0 else 'left'}")
        if sy:
            parts.append(f"{abs(sy)} px {'down' if sy > 0 else 'up'}")
        msg += "; frames moved " + ", ".join(parts) + " to line up"
    if d.get("half_rebuilt"):
        msg += " · half-blink rebuilt" + (" (no clear lid movement)" if d.get("half_present") else " (missing)")
    elif d.get("half_present"):
        msg += " · kept drawn half-blink"
    if d.get("closed_fixed"):
        msg += f"; closed eyes: undid {d['closed_fixed']} px of lid painted over hair/brow"
    return msg
