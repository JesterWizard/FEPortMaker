"""Pre-prepared expression presets for Portrait Maker's 'Expression variation' mode.

Each preset says what may change in a GBA Fire Emblem insert to show an expression.  The cues
are written at the real pixel scale: brows and eyelids move a pixel or two, and a mouth is a
32x16 frame.  The sheet has these frames (see fe_preview.py): the face (96x80) with open eyes,
the mini-portrait (32x32, top right), half-closed and closed eye frames (32x16 each, under the
mini-portrait), and six 32x16 mouths along the bottom (smile open / half / closed, then plain
open / half / closed).  Every preset must describe all of them, so each stays in the same
expression.  The shared rules (16 colours, hard pixels, nothing else moves) live in
nb3_tab.VARIATION_TEMPLATE, not here.
"""
from __future__ import annotations

# Each preset: the cue lines, in this order.  'Extra' is optional.
CUE_KEYS = ("Brows", "Eyes", "Mouth", "Smile row", "Extra")

EXPRESSIONS: dict[str, dict[str, str]] = {
    "Angry": {
        "Brows": "pulled down and inward toward the nose, the inner ends lowest, one to two pixels thick.",
        "Eyes": "upper lids pressed down into a narrow, flat-topped line, as in the half-closed frame.",
        "Mouth": "clenched: a flat or slightly downturned bar, corners dropped by one pixel.",
        "Smile row": "the same clenched mouth, not a smile.",
        "Extra": "optional small vein mark (two or three pixels in the outline colour) at the temple, if it fits.",
    },
    "Happy": {
        "Brows": "relaxed, lifted a pixel at the outer ends.",
        "Eyes": "lower lids curve up, narrowing the eyes into soft upward arcs; the closed frame is a happy arc.",
        "Mouth": "a clear upturned smile, corners raised one pixel above the middle of the mouth.",
        "Smile row": "the full smile; the open and half frames show the mouth opening inside the smile.",
        "Extra": "a few pixels of a skin red or pink already in the portrait on the cheeks, if the palette has one.",
    },
    "Laughing": {
        "Brows": "raised and relaxed at the outer ends.",
        "Eyes": "squeezed into closed or nearly closed happy arcs; the closed frame is a curved arc.",
        "Mouth": "wide open laugh: a dark mouth shape in the outline colour with a light teeth line.",
        "Smile row": "the same wide laughing mouth.",
    },
    "Sad": {
        "Brows": "inner ends raised and tilted up, outer ends lower.",
        "Eyes": "upper lids slightly lowered, lower lids slightly raised, so the eyes look heavy.",
        "Mouth": "downturned at the corners, a one-pixel curve.",
        "Smile row": "the same downturned curve, not a smile.",
        "Extra": "optional single tear pixel column below one eye, in a colour already in the portrait.",
    },
    "Tearful": {
        "Brows": "raised at the inner ends and pulled together.",
        "Eyes": "half-closed with a highlight; a tear streak runs along the lower lid.",
        "Mouth": "trembling: lips pressed in a wobbly, downturned line.",
        "Smile row": "the same trembling, downturned line.",
        "Extra": "the tear streak is a pixel column in a light colour already in the portrait.",
    },
    "Surprised": {
        "Brows": "raised high and arched.",
        "Eyes": "wide open, the eye highlight enlarged by a pixel; the blink frames still close the eyes normally.",
        "Mouth": "a small round open mouth, about three by four pixels, dark inside, in the outline colour.",
        "Smile row": "the same small round mouth.",
    },
    "Worried": {
        "Brows": "raised and drawn together at the inner ends, forming a slight V.",
        "Eyes": "open, the lower lids a little tense and narrowed at the bottom.",
        "Mouth": "a small wobbly line, lips pressed together.",
        "Smile row": "a small uneven line, not a smile.",
        "Extra": "optional sweat drop of two or three pixels in a light colour already in the portrait, at the top corner of the face.",
    },
    "Determined": {
        "Brows": "flat and level, lowered a little at the inner ends.",
        "Eyes": "open and steady, upper lids slightly lowered at the outer corners.",
        "Mouth": "a straight, firm closed line with the lips set.",
        "Smile row": "the same firm line, not a smile.",
    },
    "Smug": {
        "Brows": "one brow raised by a pixel, the other flat.",
        "Eyes": "half-lidded, both upper lids lowered with flat tops.",
        "Mouth": "a one-sided smirk: the corner on the raised-brow side pulled up by one pixel.",
        "Smile row": "the same smirk, lifted on the same side.",
    },
    "Embarrassed": {
        "Brows": "raised in the middle and pulled slightly together, in a flustered arc.",
        "Eyes": "lids lowered a little; gaze unchanged.",
        "Mouth": "a small, tight line pressed to one side.",
        "Smile row": "a small, awkward smile.",
        "Extra": "two or three pixels of a skin pink or red already in the portrait on the cheeks.",
    },
    "Pained": {
        "Brows": "pulled tight and down at the inner ends, forming a sharp V.",
        "Eyes": "squeezed nearly shut, drawn in the closed-eye style.",
        "Mouth": "gritted or clenched: a wide, flat shape with the corners pulled down.",
        "Smile row": "the same grimace.",
    },
    "Disgusted": {
        "Brows": "lowered at the inner ends, one a pixel lower than the other.",
        "Eyes": "lower lids raised, narrowing the eyes into a squint.",
        "Mouth": "a crooked grimace: one corner pulled up and back, the line uneven.",
        "Smile row": "the same crooked grimace.",
    },
    "Neutral": {
        "Brows": "in their natural place, level and relaxed.",
        "Eyes": "open as drawn, lids unchanged.",
        "Mouth": "a straight, relaxed closed line at its natural height.",
        "Smile row": "the same straight line, not a smile.",
    },
    "Calm": {
        "Brows": "relaxed and level, outer ends lowered a fraction.",
        "Eyes": "soft, upper lids lowered a hair so the eyes look gentle.",
        "Mouth": "a small closed smile, corners lifted one pixel.",
        "Smile row": "the same small gentle smile.",
    },
    "Sleepy": {
        "Brows": "relaxed, outer ends drooping a pixel.",
        "Eyes": "heavy and half-closed, upper lids lowered at the outer corners; the blink frames still close normally.",
        "Mouth": "a small slack mouth, slightly open: a tiny dark oval two pixels wide.",
        "Smile row": "the same small slack mouth.",
        "Extra": "optional tiny yawn: no more than the small dark oval above.",
    },
    "Serious": {
        "Brows": "flat and level, lowered a little all along.",
        "Eyes": "steady and open, upper lids lowered at the outer corners.",
        "Mouth": "a straight, firm closed line, lips pressed together.",
        "Smile row": "the same firm line, not a smile.",
    },
    "Annoyed": {
        "Brows": "pulled down and flat, inner ends lowest.",
        "Eyes": "half-lidded with flat tops, narrowing into a glare.",
        "Mouth": "a short tight line downturned at both corners.",
        "Smile row": "the same tight downturned line.",
        "Extra": "optional one-pixel crease between the brows.",
    },
    "Scared": {
        "Brows": "raised high, inner ends tilted up toward the middle.",
        "Eyes": "wide open, highlights enlarged a pixel, lower lids pulled down.",
        "Mouth": "a small trembling open oval, taller than it is wide, dark inside.",
        "Smile row": "the same small trembling oval.",
        "Extra": "optional two-pixel sweat drop at the temple, in a light colour already in the portrait.",
    },
    "Excited": {
        "Brows": "raised high and arched at the outer ends.",
        "Eyes": "wide open and bright, highlights enlarged a pixel.",
        "Mouth": "an open grin: a wide dark shape with a light teeth line along the top.",
        "Smile row": "the same wide grin.",
    },
    "Curious": {
        "Brows": "one raised by a pixel, the other in its natural place.",
        "Eyes": "open and bright; the raised-brow side looks a little wider.",
        "Mouth": "a small slight smile, one corner lifted a pixel.",
        "Smile row": "the same small slight smile.",
    },
    "Proud": {
        "Brows": "level and calm, inner ends lowered a fraction.",
        "Eyes": "half-lidded and steady, flat-topped lids.",
        "Mouth": "a small confident closed smile, one corner lifted a pixel.",
        "Smile row": "the same small confident smile.",
    },
    "Playful": {
        "Brows": "one raised, the other relaxed.",
        "Eyes": "one narrowed almost to a wink, the other open and bright.",
        "Mouth": "a crooked grin: one corner pulled up and back, teeth line showing.",
        "Smile row": "the same crooked grin.",
    },
    "Crying": {
        "Brows": "inner ends raised and tilted up, outer ends lower.",
        "Eyes": "heavy with wet lower lids, highlights bright.",
        "Mouth": "downturned and trembling, corners pulled down a pixel.",
        "Smile row": "the same downturned trembling mouth.",
        "Extra": "a tear streak below each eye: a one-pixel column in a light colour already in the portrait.",
    },
    "Wink": {
        "Brows": "the winking side raised a pixel, the other natural.",
        "Eyes": "the viewer's-left eye closed in a happy arc; the other eye open as drawn. In the closed blink frame both eyes are closed.",
        "Mouth": "a playful smile, the corner on the winking side lifted a pixel.",
        "Smile row": "the same playful smile.",
    },
}

EXPRESSION_NAMES: list[str] = list(EXPRESSIONS)
DEFAULT_EXPRESSION = "Angry"

# Drawing specs for the Expression tab's minimal vector preview (see nb3_vector.py). These are
# NOT sent to the model; they only drive the schematic shown before generating.
#   brow / brow_inner: brow shift in downscaled pixels (+ down, - up); inner = extra at inner ends
#   brow_asym:         extra shift for the viewer's-left brow (+ down, - up)
#   lid:               how far the eye features drop (0 open, 1 half-lidded, 2 nearly closed)
#   lid_asym:          extra lid drop for the viewer's-left eye (wink)
#   mouth:             (shape, strength) drawn at the detected mouth
#   extra:             tear / sweat / vein / blush / none
MOCK_SPECS: dict[str, dict] = {
    "Angry":       {"brow": 1, "brow_inner": 1, "lid": 1, "mouth": ("frown", 1), "extra": "vein"},
    "Annoyed":     {"brow": 1, "brow_inner": 1, "lid": 1, "mouth": ("tight", 1), "extra": "none"},
    "Calm":        {"brow": 0, "brow_inner": 0, "lid": 1, "mouth": ("smile", 1), "extra": "none"},
    "Crying":      {"brow": 0, "brow_inner": -2, "lid": 1, "mouth": ("frown", 1), "extra": "tear"},
    "Curious":     {"brow": 0, "brow_inner": 0, "brow_asym": -1, "lid": 0, "mouth": ("smile", 1), "extra": "none"},
    "Determined":  {"brow": 1, "brow_inner": 1, "lid": 0, "mouth": ("flat", 1), "extra": "none"},
    "Disgusted":   {"brow": 1, "brow_inner": 0, "brow_asym": 1, "lid": 1, "mouth": ("crooked", 1), "extra": "none"},
    "Embarrassed": {"brow": -1, "brow_inner": 0, "lid": 1, "mouth": ("tight", 1), "extra": "blush"},
    "Excited":     {"brow": -2, "brow_inner": 0, "lid": 0, "mouth": ("grin", 2), "extra": "none"},
    "Happy":       {"brow": -1, "brow_inner": 0, "lid": 0, "mouth": ("smile", 2), "extra": "blush"},
    "Laughing":    {"brow": -1, "brow_inner": 0, "lid": 2, "mouth": ("laugh", 2), "extra": "none"},
    "Neutral":     {"brow": 0, "brow_inner": 0, "lid": 0, "mouth": ("flat", 1), "extra": "none"},
    "Pained":      {"brow": 2, "brow_inner": 1, "lid": 2, "mouth": ("grimace", 1), "extra": "none"},
    "Playful":     {"brow": 0, "brow_inner": 0, "brow_asym": -1, "lid": 0, "lid_asym": 1, "mouth": ("grin", 1), "extra": "none"},
    "Proud":       {"brow": 0, "brow_inner": 1, "lid": 1, "mouth": ("smirk", 1), "extra": "none"},
    "Sad":         {"brow": 0, "brow_inner": -2, "lid": 1, "mouth": ("frown", 1), "extra": "tear"},
    "Scared":      {"brow": -2, "brow_inner": -1, "lid": 0, "mouth": ("open_o", 1), "extra": "sweat"},
    "Serious":     {"brow": 1, "brow_inner": 1, "lid": 1, "mouth": ("flat", 1), "extra": "none"},
    "Sleepy":      {"brow": 0, "brow_inner": 0, "lid": 2, "mouth": ("open_o", 1), "extra": "none"},
    "Smug":        {"brow": 0, "brow_inner": 0, "brow_asym": -1, "lid": 1, "mouth": ("smirk", 1), "extra": "none"},
    "Surprised":   {"brow": -2, "brow_inner": 0, "lid": 0, "mouth": ("open_o", 1), "extra": "none"},
    "Tearful":     {"brow": -1, "brow_inner": -1, "lid": 1, "mouth": ("wobbly", 1), "extra": "tear"},
    "Wink":        {"brow": 0, "brow_inner": 0, "brow_asym": -1, "lid": 0, "lid_asym": 2, "mouth": ("smile", 2), "extra": "none"},
    "Worried":     {"brow": -1, "brow_inner": -1, "lid": 0, "mouth": ("wobbly", 1), "extra": "sweat"},
}


def mock_spec(name: str) -> dict | None:
    """The vector-drawing spec for a preset expression (None for typed/custom expressions)."""
    spec = MOCK_SPECS.get(name)
    return dict(spec) if spec else None


# --------------------------------------------------------------------------
# head position options (Expression tab): what may move beyond brows/eyes/lips.
# Wording is viewer's-left/right throughout, and every option says the new position
# must be shown consistently in every frame of the sheet.
# --------------------------------------------------------------------------
HEAD_TURNS: dict[str, str] = {
    "As original": "",
    "Slight turn to viewer's left": (
        "Turn the head slightly toward the viewer's left (a small three-quarter turn): the far cheek "
        "narrows, the near cheek widens, the nose shifts one or two pixels toward the viewer's left, "
        "and both eyes shift with the head while staying on the face. Redraw the hair, neck and outline "
        "to follow the turn and fill the background where the head has moved away; shoulders and clothing "
        "stay put, and the gaze follows the turn."),
    "Slight turn to viewer's right": (
        "Turn the head slightly toward the viewer's right (a small three-quarter turn): the far cheek "
        "narrows, the near cheek widens, the nose shifts one or two pixels toward the viewer's right, "
        "and both eyes shift with the head while staying on the face. Redraw the hair, neck and outline "
        "to follow the turn and fill the background where the head has moved away; shoulders and clothing "
        "stay put, and the gaze follows the turn."),
    "Clearer turn to viewer's left": (
        "Turn the head clearly toward the viewer's left (a three-quarter turn about twice as far as a "
        "slight turn): the far cheek narrows a lot, the far eye sits closer to the nose and a little "
        "narrower, the nose shifts several pixels toward the viewer's left, and the hair sweeps behind "
        "the turned face. Redraw the hair, neck and outline to follow the turn and fill the background "
        "where the head has moved away; shoulders and clothing stay put, and the gaze follows the turn."),
    "Clearer turn to viewer's right": (
        "Turn the head clearly toward the viewer's right (a three-quarter turn about twice as far as a "
        "slight turn): the far cheek narrows a lot, the far eye sits closer to the nose and a little "
        "narrower, the nose shifts several pixels toward the viewer's right, and the hair sweeps behind "
        "the turned face. Redraw the hair, neck and outline to follow the turn and fill the background "
        "where the head has moved away; shoulders and clothing stay put, and the gaze follows the turn."),
}
HEAD_TILTS: dict[str, str] = {
    "As original": "",
    "Tilted, top toward viewer's left": (
        "Tilt the whole head a few degrees so the top of the head leans toward the viewer's left and the "
        "chin points slightly toward the viewer's right; hair and neck follow the tilt, shoulders stay level, "
        "and the background fills in where the head has moved away."),
    "Tilted, top toward viewer's right": (
        "Tilt the whole head a few degrees so the top of the head leans toward the viewer's right and the "
        "chin points slightly toward the viewer's left; hair and neck follow the tilt, shoulders stay level, "
        "and the background fills in where the head has moved away."),
}
HEAD_PITCHES: dict[str, str] = {
    "As original": "",
    "Chin slightly up": (
        "Raise the chin slightly, as if looking a little upward: the jaw lifts one or two pixels, the eyes "
        "sit a little higher in the face, a little more of the chin and neck shows, and the hairline moves "
        "up slightly. Redraw the outline to follow and fill the background where the head has moved away."),
    "Chin slightly down": (
        "Lower the chin slightly, as if looking a little downward: the jaw drops one or two pixels, the eyes "
        "sit a little lower in the face, less of the chin and neck shows, and the hairline moves down "
        "slightly. Redraw the outline to follow and fill the background where the head has moved away."),
}

HEAD_DEFAULT_TEXT = ("Keep the head exactly as in the GBA Portrait: same angle, facing direction, tilt "
                     "and gaze.")


def head_text(turn: str = "As original", tilt: str = "As original", pitch: str = "As original") -> str:
    """The head-position paragraph for the prompt (the keep-as-is sentence when all are original)."""
    parts = [HEAD_TURNS.get(turn, ""), HEAD_TILTS.get(tilt, ""), HEAD_PITCHES.get(pitch, "")]
    parts = [p for p in parts if p]
    return " ".join(parts) if parts else HEAD_DEFAULT_TEXT


def cues_text(name: str) -> str:
    """The cue lines for a preset, one 'Key: text' line each ('' if the name is not a preset)."""
    preset = EXPRESSIONS.get(name, {})
    return "\n".join(f"{k}: {preset[k]}" for k in CUE_KEYS if k in preset)
