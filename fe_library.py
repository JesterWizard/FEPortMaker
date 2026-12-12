"""Ramp library of real GBA Fire Emblem portrait colours (data/fe_ramps.json).

Reference ramps (data/ref_ramps.json, built by tools/build_ref_ramps.py from community colour
sheets such as Blade's hair and skin references) are loaded into lib["refs"] and offered with
every game set when refs=True. Their portraits carry "sheet" (path under data/) and w/h, and
their ramps carry "source" (e.g. "blade").

Built by tools/build_fe_library.py from data/gbafe_sheet.png. Each game set ("elibe" = FE6/FE7,
"magvel" = FE8) holds its portraits and the colour ramps (dark -> light) found in them, labelled
with a best-effort role: hair, skin, eyes, cloth, light, metal or other.

API
    load_library(path=None) -> dict                      (cached per path)
    set_info(lib, set_key) -> dict                       ("elibe"/"magvel" or the label)
    candidate_ramps(lib, set_key, n_colors, role=None, refs=True) -> list[dict]
    ref_ramps(lib) -> list[dict]                         (reference ramps, every source)
    cell_thumbnail(lib, portrait_id, scale=1, main_only=False) -> PIL.Image (RGBA)
    get_portrait(lib, portrait_id) -> dict | None
    hex_to_rgb("#RRGGBB") -> (r, g, b)
"""

from __future__ import annotations

import json
import os
import threading

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_PATH = os.path.join(ROOT, "data", "fe_ramps.json")
REFS_FILE = "ref_ramps.json"          # next to the library file; optional

ROLES = ("hair", "skin", "eyes", "cloth", "light", "metal", "other")
# UI role names -> library roles
_ROLE_ALIASES = {
    "cloth a": "cloth", "cloth b": "cloth", "cloth c": "cloth", "clothing": "cloth",
    "clothing a": "cloth", "clothing b": "cloth", "clothing c": "cloth",
    "accent": "metal", "accent/metal": "metal", "armour": "metal", "armor": "metal",
    "shared light": "light", "highlight": "light", "white": "light", "eye": "eyes",
}
MIN_ROLE_RESULTS = 8          # fewer ramps than this for a role -> fall back to all roles

_lock = threading.Lock()
_libs: dict[str, dict] = {}
_sheets: dict[str, object] = {}


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _norm_role(role):
    if role is None:
        return None
    r = str(role).strip().lower()
    r = _ROLE_ALIASES.get(r, r)
    if r.startswith("cloth"):
        r = "cloth"
    return r


def load_library(path: str | None = None) -> dict:
    """Load (and cache) the ramp library JSON."""
    path = os.path.abspath(path or DEFAULT_PATH)
    with _lock:
        lib = _libs.get(path)
        if lib is None:
            with open(path, "r", encoding="utf-8") as f:
                lib = json.load(f)
            lib["_dir"] = os.path.dirname(path)
            lib["_cache"] = {}
            for s in lib.get("sets", {}).values():
                s["_portraits"] = {p["id"]: p for p in s.get("portraits", [])}
            lib["refs"] = _load_refs(os.path.join(lib["_dir"], REFS_FILE))
            _libs[path] = lib
    return lib


def _load_refs(path: str) -> dict:
    """Reference ramp packs keyed by source ({} when the file is missing or unreadable)."""
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            refs = json.load(f).get("refs", {})
    except (OSError, ValueError):
        return {}
    for src, pack in refs.items():
        pack["_portraits"] = {p["id"]: p for p in pack.get("portraits", [])}
        for r in pack.get("ramps", []):
            r.setdefault("source", src)
    return refs


def ref_ramps(lib: dict) -> list[dict]:
    """All reference ramps (every source), in file order."""
    return [r for pack in (lib.get("refs") or {}).values() for r in pack.get("ramps", [])]


def _set_key(lib: dict, set_key: str) -> str:
    sets = lib["sets"]
    if set_key in sets:
        return set_key
    k = str(set_key).strip().lower()
    for key, s in sets.items():
        if k == key.lower() or k == str(s.get("label", "")).lower() or k.startswith(key):
            return key
    raise KeyError(f"unknown game set {set_key!r} (have {list(sets)})")


def set_info(lib: dict, set_key: str) -> dict:
    """The set dict: label, outline, portraits, ramps (set_key may also be the label)."""
    return lib["sets"][_set_key(lib, set_key)]


def get_portrait(lib: dict, portrait_id: str) -> dict | None:
    for s in lib["sets"].values():
        p = s["_portraits"].get(portrait_id)
        if p is not None:
            return p
    for pack in (lib.get("refs") or {}).values():
        p = pack.get("_portraits", {}).get(portrait_id)
        if p is not None:
            return p
    return None


def _merge_dup(kept: dict, dup: dict) -> None:
    """A ramp identical to one already listed: count its portraits, but never count a
    reference swatch as a game portrait (it is flagged with "in_refs" instead)."""
    if kept.get("source") == dup.get("source"):
        kept["uses"] += dup["uses"]
    elif dup.get("source"):
        kept["in_refs"] = dup["source"]


def _all_candidates(lib: dict, key: str, n: int, refs: bool = True) -> list[dict]:
    """Every ramp of exactly n colours plus every contiguous n-run of longer ramps (deduped).
    refs=True adds the reference ramps after the game set's own (a reference ramp identical
    to a game ramp is not listed again; the game ramp gets "in_refs")."""
    ck = (key, n, bool(refs))
    cache = lib["_cache"]
    if ck in cache:
        return cache[ck]
    ramps = list(lib["sets"][key]["ramps"])
    if refs:
        ramps += ref_ramps(lib)
    out, seen = [], {}
    for r in ramps:                                  # exact-length ramps first
        if len(r["colors"]) == n:
            sig = tuple(r["colors"])
            if sig not in seen:
                seen[sig] = len(out)
                out.append(dict(r))
            else:
                _merge_dup(out[seen[sig]], r)
    for r in ramps:                                  # then sub-runs of longer ramps
        cols = r["colors"]
        if len(cols) <= n or n < 1:
            continue
        for s in range(len(cols) - n + 1):
            sub = cols[s:s + n]
            sig = tuple(sub)
            if sig in seen:
                _merge_dup(out[seen[sig]], r)
                continue
            seen[sig] = len(out)
            d = dict(r)
            d["id"] = f"{r['id']}-s{s}"
            d["colors"] = list(sub)
            d["subset_of"] = r["id"]
            d["_start"] = s
            out.append(d)
    # most-shared first; on ties exact ramps beat subsets, and lighter runs beat darker ones
    # (dropping the dark end of a ramp is safest: the outline colour covers the darkest pixels)
    out.sort(key=lambda d: (-d["uses"], "subset_of" in d, -d.get("_start", 0)))
    for d in out:
        d.pop("_start", None)
    cache[ck] = out
    return out


def candidate_ramps(lib: dict, set_key: str, n_colors: int, role=None, refs: bool = True) -> list[dict]:
    """Ramps with exactly n_colors colours (dark -> light) for a game set.

    Longer ramps also contribute every contiguous n-colour run (key "subset_of" = parent id).
    With role given, only ramps of that role are returned, unless there are fewer than
    MIN_ROLE_RESULTS of them: then the role's ramps come first, followed by all others.
    The returned dicts are copies, ordered most-shared first. For candidates "uses" is the
    number of portraits whose ramps contain that exact run of colours.
    refs=False leaves out the reference ramps (lib["refs"])."""
    n = int(n_colors)
    if n < 1:
        return []
    key = _set_key(lib, set_key)
    allc = _all_candidates(lib, key, n, refs)
    r = _norm_role(role)
    if r is None:
        return [dict(d) for d in allc]
    mine = [d for d in allc if d["role"] == r]
    if len(mine) >= MIN_ROLE_RESULTS:
        return [dict(d) for d in mine]
    return [dict(d) for d in mine] + [dict(d) for d in allc if d["role"] != r]


def _sheet(lib: dict, sheet: str | None = None):
    from PIL import Image
    path = os.path.join(lib.get("_dir", os.path.join(ROOT, "data")), sheet or lib.get("sheet", "gbafe_sheet.png"))
    with _lock:
        im = _sheets.get(path)
        if im is None:
            with Image.open(path) as src:
                im = src.convert("RGBA")
            _sheets[path] = im
    return im


def cell_thumbnail(lib: dict, portrait_id: str, scale: int = 1, main_only: bool = False):
    """RGBA crop of a portrait's 128x112 sheet cell (or its 96x80 main portrait), upscaled
    with nearest neighbour by an integer `scale`.  Reference portraits (with "sheet") give
    their whole swatch tile (w x h) whatever main_only says."""
    from PIL import Image
    p = get_portrait(lib, portrait_id)
    if p is None:
        raise KeyError(f"unknown portrait {portrait_id!r}")
    if p.get("sheet"):
        w, h = int(p["w"]), int(p["h"])
    else:
        w, h = (96, 80) if main_only else (lib.get("cell_w", 128), lib.get("cell_h", 112))
    im = _sheet(lib, p.get("sheet")).crop((p["x"], p["y"], p["x"] + w, p["y"] + h))
    scale = max(1, int(scale))
    if scale > 1:
        im = im.resize((w * scale, h * scale), Image.NEAREST)
    return im
