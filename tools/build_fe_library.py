"""Build data/fe_ramps.json: colour ramps taken from real GBA Fire Emblem portraits.

Run:  .venv/Scripts/python.exe tools/build_fe_library.py [--sheet data/gbafe_sheet.png]
                                                        [--out data/fe_ramps.json]
                                                        [--contact _scratch/lib/contact.png]

Method (per portrait cell, 128x112):
  * Skip cells that are empty (<=2 colours) or have more than 16 colours.
  * Remove the sheet background and the set's outline colour.
  * Measure how often every pair of colours touches (4-neighbour adjacency) over the whole cell
    and how alike they are in OKLab hue/chroma. Greedily merge colours into groups ("ramps")
    while the link between groups is strong (touching a lot, similar hue, or a plain
    lightness step of the same hue). Groups hold at most 6 colours.
  * Order each ramp dark -> light by OKLab L.
  * Label a role from the ramp's position in the 96x80 main portrait, its hue and how many
    portraits of the set share its colours (skin ramps are shared by hundreds of portraits).
  * Deduplicate identical ramps across portraits (first portrait is kept as the source).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import fe_image as E  # noqa: E402  (OKLab helpers)

CELL_W, CELL_H = 128, 112
BLOCK_X = (0, 897, 1794)
ROWS = 27
BACKGROUND = 0xA1C796
MAIN_W, MAIN_H = 96, 80           # main portrait area (top-left of the cell)
SETS = {
    "elibe": {"label": "Elibe Colors", "cols": range(1, 15)},
    "magvel": {"label": "Magvel Colors", "cols": range(15, 22)},
}
MAX_RAMP = 6


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def hexs(k: int) -> str:
    return f"#{int(k):06X}"


def unpack(keys) -> np.ndarray:
    keys = np.asarray(keys, np.int64)
    return np.stack([(keys >> 16) & 255, (keys >> 8) & 255, keys & 255], -1).astype(np.uint8)


def lab_of(keys) -> np.ndarray:
    return E._to_lab(unpack(keys)).astype(np.float64)


def cell_origin(row: int, col: int) -> tuple[int, int]:
    b = (col - 1) // 7
    return BLOCK_X[b] + ((col - 1) % 7) * CELL_W, (row - 1) * CELL_H


def hue_deg(lab: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(lab[..., 2], lab[..., 1])) % 360.0


def chroma(lab: np.ndarray) -> np.ndarray:
    return np.hypot(lab[..., 1], lab[..., 2])


def hue_gap(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return min(d, 360.0 - d)


# --------------------------------------------------------------------------
# per-portrait analysis
# --------------------------------------------------------------------------

def adjacency(cell: np.ndarray, idx: dict[int, int]) -> np.ndarray:
    """Symmetric count of 4-neighbour contacts between colours (index map idx)."""
    n = len(idx)
    lut_keys = np.array(list(idx.keys()), np.int64)
    lut_vals = np.array(list(idx.values()), np.int64)
    order = np.argsort(lut_keys)
    lut_keys, lut_vals = lut_keys[order], lut_vals[order]

    def to_idx(a):
        pos = np.searchsorted(lut_keys, a)
        pos = np.clip(pos, 0, len(lut_keys) - 1)
        ok = lut_keys[pos] == a
        return np.where(ok, lut_vals[pos], -1)

    m = to_idx(cell)
    A = np.zeros((n, n), np.float64)
    for a, b in ((m[:, :-1], m[:, 1:]), (m[:-1, :], m[1:, :])):
        a = a.ravel(); b = b.ravel()
        ok = (a >= 0) & (b >= 0) & (a != b)
        np.add.at(A, (a[ok], b[ok]), 1)
    return A + A.T


def pair_compat(la: np.ndarray, lb: np.ndarray) -> float:
    """0..1: how plausible it is that two colours are shades of one material."""
    ca, cb = chroma(la), chroma(lb)
    if ca < 0.025 and cb < 0.025:                      # two neutrals (greys/whites)
        return 1.0
    if min(ca, cb) < 0.025:                            # neutral vs coloured: only if the
        # coloured one is weak and the neutral is a near-white/near-black end of a ramp
        return 0.35 if max(ca, cb) < 0.07 else 0.08
    g = hue_gap(float(hue_deg(la)), float(hue_deg(lb)))
    return float(np.exp(-(g / 28.0) ** 2))


def segment(keys: np.ndarray, A: np.ndarray, lab: np.ndarray) -> list[list[int]]:
    """Greedy agglomerative grouping of a portrait's colours into ramps (indices)."""
    n = len(keys)
    groups = [[i] for i in range(n)]
    per = A.sum(1) + 1e-9          # contact totals, used to normalise adjacency
    C = chroma(lab)
    white = (lab[:, 0] > 0.95) & (C < 0.02)
    neutral = C < 0.04
    comp = np.array([[pair_compat(lab[i], lab[j]) for j in range(n)] for i in range(n)])

    def link(g1, g2, relaxed=False):
        a = A[np.ix_(g1, g2)].sum()
        if a <= 0:
            return 0.0
        strength = a / min(per[g1].sum(), per[g2].sum())     # 0..1
        c = comp[np.ix_(g1, g2)]
        cc = 0.5 * c.mean() + 0.5 * c.max()
        if relaxed and c.max() < 0.3:
            return 0.0                 # never glue a single colour onto an unrelated hue
        if relaxed and len(g1) == 1 and white[g1[0]] and not all(neutral[j] for j in g2):
            return 0.0                 # eye-shine white stays out of coloured ramps
        return float(np.sqrt(strength) * cc)

    def merge_pass(threshold, relaxed=False, only_single=False):
        while True:
            best, bi, bj = 0.0, -1, -1
            for i in range(len(groups)):
                for j in range(len(groups)):
                    if i == j or (only_single and len(groups[i]) != 1):
                        continue
                    if not only_single and j < i:
                        continue
                    if len(groups[i]) + len(groups[j]) > MAX_RAMP:
                        continue
                    s_ = link(groups[i], groups[j], relaxed)
                    if s_ > best:
                        best, bi, bj = s_, i, j
            if best < threshold:
                return
            groups[bi] = groups[bi] + groups[bj]
            del groups[bj]

    merge_pass(0.22)
    # leftover single colours join the group they touch most (any hue), if they touch enough
    merge_pass(0.12, relaxed=True, only_single=True)
    return groups


def eye_window(cell: np.ndarray):
    """Locate the 32x16 blink frames inside the main portrait.

    Returns (dy, dx, changed_mask) where changed_mask (16x32 bool) marks main-portrait pixels
    that change when the character blinks (iris, eye white, shine, lashes), or None."""
    from numpy.lib.stride_tricks import sliding_window_view
    main = cell[:MAIN_H, :MAIN_W]
    win = sliding_window_view(main, (16, 32))
    f1 = cell[48:64, 96:128]
    f2 = cell[64:80, 96:128]
    eq = (win == f2).sum((2, 3)) + (win == f1).sum((2, 3))
    dy, dx = np.unravel_index(int(eq.argmax()), eq.shape)
    w = main[dy:dy + 16, dx:dx + 32]
    changed = (w != f1) | (w != f2)
    if changed.sum() < 4 or eq.max() < 2 * 16 * 32 * 0.6:
        return None
    return int(dy), int(dx), changed


def analyse_cell(cell: np.ndarray, outline: int, ctx: dict):
    """Split one portrait's palette into ramps.

    Returns (palette keys, [(key list, forced role or None)], per-colour stats dict)."""
    u, cnt = np.unique(cell, return_counts=True)
    keep = (u != BACKGROUND) & (u != outline)
    keys = u[keep]
    idx = {int(k): i for i, k in enumerate(keys)}
    A = adjacency(cell, idx)
    lab = lab_of(keys)
    main = cell[:MAIN_H, :MAIN_W]
    mouth = cell[80:112, 0:96]
    stats = {}
    for k in keys:
        ys, xs = np.nonzero(main == k)
        stats[int(k)] = {
            "main": len(ys),
            "all": int((cell == k).sum()),
            "cy": float(ys.mean()) if len(ys) else -1.0,
            "cx": float(xs.mean()) if len(xs) else -1.0,
            "top": int((ys < 30).sum()),
            "low": int((ys >= 56).sum()),
            "mouthframe": int((mouth == k).sum()),
            "eye": 0,
        }
    ew = eye_window(cell)
    if ew is not None:
        dy, dx, changed = ew
        ek, ec = np.unique(main[dy:dy + 16, dx:dx + 32][changed], return_counts=True)
        for k, c in zip(ek, ec):
            if int(k) in stats:
                stats[int(k)]["eye"] = int(c)

    taken: set[int] = set()
    out: list[tuple[list[int], str | None]] = []

    # ---- skin: warm colours that dominate the mouth frames (shared skin colours count
    #      even when they are rarer there); at most 4 plus the shared face-line colour ----
    skin = []
    for k in keys:
        k = int(k)
        st = stats[k]
        L, C = float(lab[idx[k], 0]), float(chroma(lab[idx[k]]))
        h = float(hue_deg(lab[idx[k]]))
        warm = (35.0 <= h <= 115.0 and C >= 0.03) or (C < 0.065 and L > 0.9 and 60 <= h <= 120)
        if not warm or L < 0.52 or st["mouthframe"] < 10:
            continue
        if k in ctx["skin"] or st["mouthframe"] >= 0.25 * st["all"]:
            skin.append(k)
    skin = sorted(skin, key=lambda k: -stats[k]["mouthframe"])[:4]
    line = ctx["line"]
    if skin and line in idx and line not in skin and len(skin) < 6:
        skin.append(line)              # the shared face-line colour is the skin's darkest step
    if len(skin) >= 2:
        out.append((skin, "skin"))
        taken.update(skin)

    # ---- eyes: colours that live (almost) only where the blink frames change ------------
    eyes = []
    for k in keys:
        k = int(k)
        st = stats[k]
        if k in taken or st["eye"] < 2 or st["main"] == 0:
            continue
        L, C = float(lab[idx[k], 0]), float(chroma(lab[idx[k]]))
        if L > 0.93 and C < 0.03:
            continue                   # eye shine white: shared light colour, not the iris
        if st["eye"] >= 0.5 * st["main"] or (st["main"] <= 12 and st["eye"] >= 0.3 * st["main"]):
            eyes.append(k)
    if len(eyes) == 1:
        # one private iris colour: pair it with the most common other non-skin eye colour
        k0 = eyes[0]
        others = [int(k) for k in keys if int(k) not in taken and int(k) != k0 and int(k) != line
                  and stats[int(k)]["eye"] > 0
                  and not (lab[idx[int(k)], 0] > 0.93 and chroma(lab[idx[int(k)]]) < 0.03)]
        others.sort(key=lambda k: -stats[k]["eye"])
        if others:
            out.append(([k0, others[0]], "eyes"))   # second colour stays in its own ramp too
            taken.add(k0)
    elif len(eyes) >= 2:
        eyes = sorted(eyes, key=lambda k: -stats[k]["eye"])[:4]
        out.append((eyes, "eyes"))
        taken.update(eyes)

    # ---- everything else: adjacency + hue grouping -------------------------------------
    rest = [i for i, k in enumerate(keys) if int(k) not in taken]
    if rest:
        sub = A[np.ix_(rest, rest)]
        groups = segment(keys[rest], sub, lab[rest])
        for g in groups:
            out.append(([int(keys[rest[i]]) for i in g], None))
    out = clean_entries(out, ctx["line"])
    return [int(k) for k in u if k != BACKGROUND], out, stats


NEUTRAL_C = 0.02                  # chroma below this = grey / white / black
MAX_STEP_HUE = 40.0               # larger hue jump between adjacent ramp steps = two materials


def split_ramp(g: list[int], line) -> list[list[int]]:
    """Split a colour group into clean ramps: greys/whites are taken out of coloured ramps
    (they form their own ramp when there are 2+), and a coloured ramp is cut wherever two
    lightness-adjacent steps differ in hue by more than MAX_STEP_HUE (the set's shared
    face-line colour is exempt: it is the skin ramp's darkest step)."""
    g = sorted(g, key=lambda k: lab_of([k])[0, 0])
    lab = lab_of(g)
    C = chroma(lab)
    if (C < 0.03).all():
        return [g]
    neutral = C < NEUTRAL_C
    col = [k for k, n in zip(g, neutral) if not n]
    neu = [k for k, n in zip(g, neutral) if n]
    pieces: list[list[int]] = []
    cur: list[int] = []
    for k in col:
        if cur and k != line and cur[-1] != line:
            la, lb = lab_of([cur[-1]])[0], lab_of([k])[0]
            if min(chroma(la), chroma(lb)) >= 0.03 and \
                    hue_gap(float(hue_deg(la)), float(hue_deg(lb))) > MAX_STEP_HUE:
                pieces.append(cur)
                cur = []
        cur.append(k)
    if cur:
        pieces.append(cur)
    if len(neu) >= 2:
        pieces.append(neu)
    elif len(neu) == 1:
        pieces.append(neu)          # single colour: no ramp, but keeps the bookkeeping honest
    return pieces


def clean_entries(entries, line):
    """Apply split_ramp to every group; forced roles stay only on the plausible piece."""
    out = []
    for g, role in entries:
        pieces = split_ramp(g, line)
        if role is None or len(pieces) == 1:
            if role == "skin" and not _skin_like(pieces[0], line):
                role = None
            out.extend((p, role) for p in pieces)
            continue
        if role == "skin":
            keep = [i for i, p in enumerate(pieces) if _skin_like(p, line)]
            keep = keep[:1]
        else:                       # eyes: the piece with the most colours (ties: first)
            keep = [max(range(len(pieces)), key=lambda i: len(pieces[i]))]
        for i, p in enumerate(pieces):
            out.append((p, role if i in keep else None))
    return out


def _skin_like(g, line) -> bool:
    """A skin ramp has its shadow: the face-line colour or a tone darker than L 0.72."""
    if len(g) < 2:
        return False
    lab = lab_of(g)
    return (line in g) or float(lab[:, 0].min()) < 0.72


# --------------------------------------------------------------------------
# roles
# --------------------------------------------------------------------------

def group_info(g, stats) -> dict:
    lab = lab_of(g)
    st = [stats[k] for k in g]
    main = sum(s["main"] for s in st)
    cy = (sum(s["cy"] * s["main"] for s in st if s["main"]) / main) if main else -1.0
    return {
        "main": main, "cy": cy,
        "top": sum(s["top"] for s in st) / max(main, 1),
        "low": sum(s["low"] for s in st) / max(main, 1),
        "C": float(chroma(lab).mean()), "L": float(lab[:, 0].mean()),
    }


def assign_roles(entries, stats):
    """entries: [(keys, forced role or None)] -> (roles, infos)."""
    infos = [group_info(g, stats) for g, _ in entries]
    roles = [r or "" for _, r in entries]
    for i, f in enumerate(infos):
        if roles[i]:
            continue
        if f["L"] > 0.9 and f["C"] < 0.035:
            roles[i] = "light"
    # hair: the biggest unlabelled group living in the top of the main portrait
    cand = [i for i, f in enumerate(infos) if not roles[i] and f["main"] >= 25 and f["top"] >= 0.25]
    if cand:
        i = max(cand, key=lambda i: infos[i]["main"] * infos[i]["top"])
        roles[i] = "hair"
    for i, f in enumerate(infos):
        if roles[i]:
            continue
        if f["main"] < 6:
            roles[i] = "other"
        elif f["C"] < 0.03 and f["L"] > 0.45:
            roles[i] = "metal"                   # greys / silver / steel
        elif f["low"] >= 0.35 or f["cy"] >= 48:
            roles[i] = "cloth"
        elif f["main"] >= 25 and f["top"] >= 0.4:
            roles[i] = "hair"                    # second hair-like group (two-tone hair, hat)
        else:
            roles[i] = "cloth" if f["cy"] >= 38 else "other"
    return roles, infos


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

MIN_COLORS = 8                    # cells with fewer colours are frames / junk, not portraits


def load_sheet(path: str) -> np.ndarray:
    im = np.array(Image.open(path).convert("RGB")).astype(np.int64)
    return (im[..., 0] << 16) | (im[..., 1] << 8) | im[..., 2]


def find_cells(sheet: np.ndarray, cols):
    for col in cols:
        for row in range(1, ROWS + 1):
            x, y = cell_origin(row, col)
            cell = sheet[y:y + CELL_H, x:x + CELL_W]
            if cell.shape != (CELL_H, CELL_W):
                continue
            n = len(np.unique(cell))
            if n < MIN_COLORS or n > 16:
                continue
            yield row, col, x, y, cell


def find_outline(cells) -> int:
    """Most common darkest colour of the set's portraits."""
    darkest = Counter()
    for *_, cell in cells:
        u = np.unique(cell)
        u = u[u != BACKGROUND]
        darkest[int(u[np.argmin(lab_of(u)[:, 0])])] += 1
    return darkest.most_common(1)[0][0]


def set_context(cells, outline) -> dict:
    """Set-wide colour statistics: shared skin colours and the shared face-line colour."""
    share, mouth, total = Counter(), Counter(), Counter()
    for *_, cell in cells:
        u, c = np.unique(cell, return_counts=True)
        share.update(int(k) for k in u)
        total.update({int(k): int(v) for k, v in zip(u, c)})
        mu, mc = np.unique(cell[80:112, 0:96], return_counts=True)
        mouth.update({int(k): int(v) for k, v in zip(mu, mc)})
    n = len(cells)
    line = None
    for k, s in share.most_common():
        if k in (BACKGROUND, outline):
            continue
        if s > 0.5 * n and lab_of([k])[0, 0] < 0.55:
            line = k
        break
    skin = set()
    for k, s in share.items():
        if k in (BACKGROUND, outline, line) or s < max(3, 0.01 * n):
            continue
        lab = lab_of([k])[0]
        h, c = float(hue_deg(lab)), float(chroma(lab))
        warm = (35.0 <= h <= 115.0 and c >= 0.03) or (c < 0.065 and lab[0] > 0.9 and 60 <= h <= 120)
        if warm and lab[0] >= 0.52 and mouth[k] / total[k] >= 0.25:
            skin.add(k)
    return {"skin": skin, "line": line, "n": n}


def build(sheet_path: str):
    sheet = load_sheet(sheet_path)
    lib = {"version": 1, "sheet": os.path.basename(sheet_path), "cell_w": CELL_W,
           "cell_h": CELL_H, "background": hexs(BACKGROUND), "sets": {}}
    debug = {}
    for set_key, meta in SETS.items():
        cells = list(find_cells(sheet, meta["cols"]))
        outline = find_outline(cells)
        ctx = set_context(cells, outline)
        portraits, ramps, seen = [], [], {}
        ids = Counter()
        dbg = []
        for row, col, x, y, cell in cells:
            pid = f"{set_key}-r{row:02d}-c{col:02d}"
            pal, entries, stats = analyse_cell(cell, outline, ctx)
            pal_sorted = sorted(pal, key=lambda k: lab_of([k])[0, 0])
            portraits.append({"id": pid, "row": row, "col": col, "x": x, "y": y,
                              "palette": [hexs(k) for k in pal_sorted]})
            roles, infos = assign_roles(entries, stats)
            shown = []
            for (g, _), role, f in zip(entries, roles, infos):
                g = sorted(g, key=lambda k: lab_of([k])[0, 0])
                if len(g) < 2:
                    shown.append((None, g, role))
                    continue
                colors = [hexs(k) for k in g]
                sig = tuple(colors)
                if sig in seen:
                    ramps[seen[sig]]["uses"] += 1
                    shown.append((ramps[seen[sig]]["id"], g, role))
                    continue
                base = f"{pid}-{role}"
                ids[base] += 1
                rid = base if ids[base] == 1 else f"{base}{ids[base]}"
                seen[sig] = len(ramps)
                ramps.append({"id": rid, "portrait": pid, "role": role, "colors": colors,
                              "pixels": int(f["main"]), "uses": 1})
                shown.append((rid, g, role))
            dbg.append((pid, x, y, shown))
        lib["sets"][set_key] = {"label": meta["label"], "outline": hexs(outline),
                                "portraits": portraits, "ramps": ramps}
        debug[set_key] = dbg
        print(f"  {set_key}: line colour {hexs(ctx['line']) if ctx['line'] else None}, "
              f"{len(ctx['skin'])} shared skin colours")
    return lib, debug, sheet


def contact_sheet(sheet_path, debug, out_path, picks):
    """Render picked portraits with their ramps and role labels."""
    from PIL import ImageDraw
    src = Image.open(sheet_path).convert("RGB")
    tiles = []
    for set_key, pid in picks:
        for p, x, y, entries in debug[set_key]:
            if p != pid:
                continue
            sc = 3
            t = Image.new("RGB", (CELL_W * sc + 260, CELL_H * sc), (40, 40, 40))
            t.paste(src.crop((x, y, x + CELL_W, y + CELL_H)).resize((CELL_W * sc, CELL_H * sc),
                                                                     Image.NEAREST), (0, 0))
            d = ImageDraw.Draw(t)
            d.text((4, 4), p, fill=(0, 0, 0))
            yy = 4
            for rid, g, role in entries:
                d.text((CELL_W * sc + 6, yy + 3), (role if rid else "(1)" + role)[:9],
                       fill=(255, 255, 255))
                for i, k in enumerate(g):
                    d.rectangle([CELL_W * sc + 70 + i * 30, yy, CELL_W * sc + 98 + i * 30, yy + 18],
                                fill=tuple(int(v) for v in unpack([k])[0]))
                yy += 22
            tiles.append(t)
    cols = 3
    w, h = tiles[0].size
    W = Image.new("RGB", (w * cols, h * ((len(tiles) + cols - 1) // cols)), (0, 0, 0))
    for i, t in enumerate(tiles):
        W.paste(t, ((i % cols) * w, (i // cols) * h))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    W.save(out_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sheet", default=os.path.join(ROOT, "data", "gbafe_sheet.png"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "fe_ramps.json"))
    ap.add_argument("--contact", default=None, help="optional debug contact-sheet PNG")
    ap.add_argument("--picks", default=None,
                    help="comma list of portrait ids for the contact sheet")
    a = ap.parse_args(argv)
    lib, debug, _ = build(a.sheet)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(lib, f, separators=(",", ":"))
    size = os.path.getsize(a.out)
    print(f"wrote {a.out} ({size / 1024:.0f} KiB)")
    for k, s in lib["sets"].items():
        roles = Counter(r["role"] for r in s["ramps"])
        lens = Counter(len(r["colors"]) for r in s["ramps"])
        print(f"  {k}: outline {s['outline']}, {len(s['portraits'])} portraits, "
              f"{len(s['ramps'])} ramps; roles {dict(roles)}; lengths {dict(sorted(lens.items()))}")
        for role in ("skin", "hair", "eyes", "cloth"):
            top = sorted((r for r in s["ramps"] if r["role"] == role), key=lambda r: -r["uses"])[:3]
            for r in top:
                print(f"     {role:5s} {r['id']:24s} uses={r['uses']:3d} {' '.join(r['colors'])}")
    if a.contact:
        if a.picks:
            picks = [(p.split("-")[0], p) for p in a.picks.split(",")]
        else:
            picks = []
            for k, n in (("elibe", 8), ("magvel", 4)):
                ps = [p for p, *_ in debug[k]]
                step = max(1, len(ps) // n)
                picks += [(k, p) for p in ps[::step][:n]]
        contact_sheet(a.sheet, debug, a.contact, picks)
        print("contact sheet ->", a.contact)


if __name__ == "__main__":
    main()
