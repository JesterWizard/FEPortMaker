"""Image I/O, background detection and colour clustering for FE portraits."""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from fe_oklab import oklab_to_srgb, srgb_to_oklab

RGB = tuple[int, int, int]
ALPHA_CUTOFF = 128
BG_TOL = 0.05
_SAMPLE_TARGET = 100_000


def _as_rgba(img: np.ndarray) -> np.ndarray:
    """Return an RGBA uint8 view/copy of an (H,W), (H,W,3) or (H,W,4) array."""
    a = np.asarray(img)
    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating) and a.size and a.max() <= 1.0:
            a = a * 255.0
        a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    if a.ndim == 2:
        a = np.dstack([a, a, a])
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"expected (H,W,3|4) image, got shape {a.shape}")
    if a.shape[2] == 3:
        a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
    return a


def _to_lab(rgb_u8: np.ndarray) -> np.ndarray:
    """uint8 RGB (...,3) -> float32 OKLab (...,3)."""
    return srgb_to_oklab(np.asarray(rgb_u8, np.float32) / 255.0).astype(np.float32)


def _lab_to_rgb_u8(lab: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(oklab_to_srgb(np.asarray(lab, np.float64)) * 255), 0, 255).astype(np.uint8)


def _pack(rgb: np.ndarray) -> np.ndarray:
    rgb = rgb.astype(np.int32)
    return (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]


def _unpack(keys: np.ndarray) -> np.ndarray:
    keys = np.asarray(keys, np.int64)
    return np.stack([(keys >> 16) & 255, (keys >> 8) & 255, keys & 255], -1).astype(np.uint8)


def _subsample(rgba: np.ndarray, target: int = _SAMPLE_TARGET) -> np.ndarray:
    """Deterministic strided subsample to about `target` pixels -> (N,4)."""
    h, w = rgba.shape[:2]
    stride = max(1, int(np.ceil(np.sqrt(h * w / float(target)))))
    return rgba[::stride, ::stride].reshape(-1, 4)


def _sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared euclidean distances (N,3) x (K,3) -> (N,K)."""
    an = np.einsum("nc,nc->n", a, a)
    bn = np.einsum("kc,kc->k", b, b)
    return np.maximum(an[:, None] + bn[None, :] - 2.0 * (a @ b.T), 0.0)


def _nearest(lab: np.ndarray, pal_lab: np.ndarray, chunk: int = 262_144) -> np.ndarray:
    """Index of nearest palette entry for each row of lab (chunked)."""
    out = np.empty(len(lab), np.int32)
    pn = np.einsum("kc,kc->k", pal_lab, pal_lab)
    for s in range(0, len(lab), chunk):
        x = lab[s:s + chunk]
        # |x-p|^2 = |x|^2 - 2 x.p + |p|^2 ; |x|^2 constant per row
        d = pn[None, :] - 2.0 * (x @ pal_lab.T)
        out[s:s + chunk] = np.argmin(d, axis=1)
    return out


def _border_pixels(rgba: np.ndarray) -> np.ndarray:
    """Pixels of the image border ring (thickness ~1% of the short side, >=1)."""
    h, w = rgba.shape[:2]
    t = max(1, min(h, w) // 100)
    t = min(t, max(1, min(h, w) // 4))
    parts = [rgba[:t].reshape(-1, 4), rgba[h - t:].reshape(-1, 4),
             rgba[t:h - t, :t].reshape(-1, 4), rgba[t:h - t, w - t:].reshape(-1, 4)]
    return np.concatenate(parts, 0)


def load_image(path: str) -> np.ndarray:
    """Load png/jpg/webp/gif(first frame)/bmp/... as RGBA uint8 (H,W,4).

    Applies EXIF orientation and converts palette / LA / L / CMYK modes.
    """
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        try:
            im.seek(0)
        except EOFError:
            pass
        try:
            im = ImageOps.exif_transpose(im)
        except Exception:
            pass
        if im.mode == "P" and "transparency" in im.info:
            im = im.convert("RGBA")
        elif im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
            a = np.asarray(im, np.float64)
            mx = float(np.nanmax(a)) if a.size else 0.0
            if im.mode == "F" and mx <= 1.0:
                a = a * 255.0                      # float image in 0..1
            elif mx > 255.0:
                a = a / (256.0 if mx <= 65535.0 else mx / 255.0)  # 16-bit (or wider) range
            im = Image.fromarray(np.nan_to_num(a).clip(0, 255).astype(np.uint8))
        rgba = np.array(im.convert("RGBA"), dtype=np.uint8)
    return np.ascontiguousarray(rgba)


def save_palette(path: str, palette: Sequence[Sequence[int]]) -> None:
    """Write palette as .hex (RRGGBB per line) or .gpl (GIMP palette)."""
    ext = os.path.splitext(path)[1].lower()
    cols = [tuple(int(v) for v in c[:3]) for c in palette]
    if ext == ".hex":
        text = "".join(f"{r:02x}{g:02x}{b:02x}\n" for r, g, b in cols)
    elif ext == ".gpl":
        name = os.path.splitext(os.path.basename(path))[0] or "palette"
        lines = ["GIMP Palette", f"Name: {name}", "Columns: 8", "#"]
        lines += [f"{r:3d} {g:3d} {b:3d}\t#{r:02x}{g:02x}{b:02x}" for r, g, b in cols]
        text = "\n".join(lines) + "\n"
    else:
        raise ValueError(f"unsupported palette extension {ext!r} (use .hex or .gpl)")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _leader_clusters(lab: np.ndarray, weights: np.ndarray, tol: float) -> np.ndarray:
    """Greedy leader clustering (heaviest first). Returns cluster label per row."""
    order = np.argsort(-weights, kind="stable")
    labels = np.full(len(lab), -1, np.int32)
    tol2 = tol * tol
    k = 0
    for i in order:
        if labels[i] >= 0:
            continue
        d = np.einsum("nc,nc->n", lab - lab[i], lab - lab[i])
        m = (d <= tol2) & (labels < 0)
        labels[m] = k
        k += 1
    return labels


_STANDIN_CANDIDATES = [(255, 0, 255), (0, 255, 255), (0, 255, 0), (255, 255, 0), (0, 0, 0),
                       (255, 255, 255), (255, 0, 0), (0, 0, 255), (128, 128, 128)]
_STANDIN_MIN_DIST = 0.15   # stand-in must be this far (deltaE_ok) from every opaque colour


def _standin_color(img: np.ndarray, border: np.ndarray) -> RGB:
    """Opaque stand-in for a transparent background: the mean border RGB if
    no opaque pixel is near it, otherwise the candidate farthest from all
    opaque colours (so the stand-in never collides with a real sprite colour)."""
    rgb = border[:, :3].astype(np.float64)
    mean = tuple(int(v) for v in np.rint(rgb.mean(0))) if len(rgb) else (0, 0, 0)
    flat = _subsample(img)
    op = flat[flat[:, 3] >= ALPHA_CUTOFF][:, :3]
    if len(op) == 0:
        return mean
    keys = np.unique(_pack(op))
    if len(keys) > 20000:
        keys = keys[:: int(np.ceil(len(keys) / 20000))]
    lab = _to_lab(_unpack(keys)).astype(np.float64)
    cands = [mean] + _STANDIN_CANDIDATES
    best, best_d = mean, -1.0
    for c in cands:
        d = float(np.sqrt(_sqdist(lab, _to_lab(np.array([c], np.uint8)).astype(np.float64)).min()))
        if d >= _STANDIN_MIN_DIST:
            return tuple(int(v) for v in c)
        if d > best_d:
            best, best_d = c, d
    return tuple(int(v) for v in best)


def detect_background(rgba: np.ndarray) -> dict:
    """Find the backdrop: {'color': (r,g,b), 'transparent': bool, 'coverage': 0..1}.

    Transparent if a meaningful share of pixels (>=2% overall or >=25% of the
    border) has alpha < 128; then 'color' is an opaque stand-in (mean RGB of
    the border pixels if no opaque pixel is close to it, else a far-away
    colour such as magenta).  Otherwise the biggest OKLab cluster of the
    border ring wins and a real pixel colour from it is returned.
    """
    img = _as_rgba(rgba)
    border = _border_pixels(img)
    sample = _subsample(img)
    tr_all = float(np.mean(sample[:, 3] < ALPHA_CUTOFF))
    tr_border = float(np.mean(border[:, 3] < ALPHA_CUTOFF))
    if tr_all >= 0.02 or tr_border >= 0.25:
        return {"color": _standin_color(img, border), "transparent": True, "coverage": tr_all}

    opaque = border[border[:, 3] >= ALPHA_CUTOFF]
    if len(opaque) == 0:
        opaque = sample[sample[:, 3] >= ALPHA_CUTOFF]
    if len(opaque) == 0:
        return {"color": (0, 0, 0), "transparent": True, "coverage": 1.0}
    keys, counts = np.unique(_pack(opaque[:, :3]), return_counts=True)
    rgb = _unpack(keys)
    lab = _to_lab(rgb)
    if len(keys) > 4000:  # noisy border: cluster the 4000 most common colours
        top = np.argsort(-counts, kind="stable")[:4000]
        keys, counts, rgb, lab = keys[top], counts[top], rgb[top], lab[top]
    labels = _leader_clusters(lab, counts.astype(np.float64), BG_TOL)
    mass = np.bincount(labels, weights=counts)
    best = int(np.argmax(mass))
    m = labels == best
    c_lab, c_w = lab[m], counts[m].astype(np.float64)
    mean = (c_lab * c_w[:, None]).sum(0) / c_w.sum()
    # representative = frequent colour close to the cluster mean (medoid-ish)
    d = np.sqrt(np.einsum("nc,nc->n", c_lab - mean, c_lab - mean))
    score = d - 0.004 * np.log1p(c_w)
    pick = rgb[m][int(np.argmin(score))]
    color = tuple(int(v) for v in pick)

    s_op = sample[sample[:, 3] >= ALPHA_CUTOFF]
    if len(s_op):
        dl = _to_lab(s_op[:, :3]) - _to_lab(np.array(color, np.uint8))
        coverage = float(np.mean(np.einsum("nc,nc->n", dl, dl) <= BG_TOL ** 2))
    else:
        coverage = 0.0
    return {"color": color, "transparent": False, "coverage": coverage}


def _kmeans_pp(lab: np.ndarray, w: np.ndarray, k: int, rng: np.random.Generator,
               init: np.ndarray | None = None) -> np.ndarray:
    """Weighted k-means++ seeding of k new centres (distances to `init`
    centres, if given, count as already covered)."""
    idx: list[int] = []
    if init is not None and len(init):
        d2 = _sqdist(lab, np.asarray(init, np.float64)).min(1)
    else:
        i0 = int(rng.choice(len(lab), p=w / w.sum()))
        idx.append(i0)
        d2 = np.einsum("nc,nc->n", lab - lab[i0], lab - lab[i0])
    while len(idx) < k:
        p = d2 * w
        tot = p.sum()
        if tot <= 0:
            break
        i = int(rng.choice(len(lab), p=p / tot))
        idx.append(i)
        d2 = np.minimum(d2, np.einsum("nc,nc->n", lab - lab[i], lab - lab[i]))
    return lab[idx].copy()


def _lloyd(lab: np.ndarray, w: np.ndarray, centers: np.ndarray, iters: int = 30,
           fixed: np.ndarray | None = None):
    """Weighted Lloyd iterations (centres flagged in `fixed` do not move).
    Returns centers, labels, sse."""
    c = centers.copy()
    for _ in range(iters):
        d = _sqdist(lab, c)
        lab_idx = np.argmin(d, 1)
        wsum = np.bincount(lab_idx, weights=w, minlength=len(c))
        new = np.stack([np.bincount(lab_idx, weights=w * lab[:, j], minlength=len(c))
                        for j in range(3)], 1)
        empty = wsum <= 0
        new[~empty] /= wsum[~empty, None]
        if empty.any():  # re-seed empty clusters at worst-covered points
            dmin = d[np.arange(len(lab)), lab_idx] * w
            for e in np.where(empty)[0]:
                j = int(np.argmax(dmin))
                new[e] = lab[j]
                dmin[j] = 0
        if fixed is not None:
            new[fixed] = c[fixed]
        if np.allclose(new, c, atol=1e-6):
            c = new
            break
        c = new
    d = _sqdist(lab, c)
    lab_idx = np.argmin(d, 1)
    sse = float((d[np.arange(len(lab)), lab_idx] * w).sum())
    return c, lab_idx, sse


def count_colors(rgba: np.ndarray) -> int:
    """Number of distinct opaque RGB colours."""
    flat = _as_rgba(rgba).reshape(-1, 4)
    op = flat[flat[:, 3] >= ALPHA_CUTOFF]
    if len(op) == 0:
        return 0
    return int(len(np.unique(_pack(op[:, :3]))))
