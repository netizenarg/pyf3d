"""Procedural hero mutation (v3).

The hero starts as the original angular humanoid. From level 2 onward every
level-up *refines* the anatomy: limbs get smoother, proportions converge on a
graceful class silhouette and per-character variation narrows. The refinement
progress depends only on the level, so a random class switch never resets or
slows it.

The body plan can be one of five anatomical classes: ``humanoid``, ``beast``,
``aquatic``, ``flying`` and ``golem``. A class can be locked with the
``player_genome_description`` parameter; the value may be a class name or a free-form class
description. Descriptions are mapped to an existing class definition when
possible, otherwise they are parsed into a new deterministic class definition.

Whatever class is selected (explicitly or randomly), each character gets a
narrow, seeded variation in height, build, ears, nose, eyes, mouth, teeth and
similar traits, so two characters of the same class and level differ slightly
while the class remains clearly recognisable.

A genome is a plain JSON-serialisable ``dict`` (no textures, no external
assets), stored in SQLite next to the player. This module intentionally has no
OpenGL dependency so it can be tested headless.
"""

from __future__ import annotations

import colorsys
import copy
import hashlib
import math
import random
import re

GENOME_VERSION = 3
SUPPORTED_GENOME_VERSIONS = (2, 3)
BASE_LEVEL = 1
MUTATION_START_LEVEL = 2

CLASSES = ("humanoid", "beast", "aquatic", "flying", "golem")
CLASS_LABELS = {
    "humanoid": "Humanoid",
    "beast": "Beast",
    "aquatic": "Aquatic",
    "flying": "Flying",
    "golem": "Golem",
}
CLASS_WEIGHTS = {
    "humanoid": 0.28,
    "beast": 0.20,
    "aquatic": 0.17,
    "flying": 0.19,
    "golem": 0.16,
}

#: How often a level-up changes the anatomical class instead of refining it.
DEFAULT_CLASS_SWITCH_CHANCE = 0.35

MAX_TIER = 12

# Refinement is a smooth asymptote towards 1.0. It is strictly increasing for
# every level above 1 and depends only on the level -- never on the class or
# on a random roll -- so class switches cannot regress the polish of a hero.
REFINEMENT_DECAY = 0.65
REFINEMENT_TAU = 5.0
REFINEMENT_START = 0.32
SMOOTHNESS_BASE = 0.38
SMOOTHNESS_RANGE = 0.62


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _clamp(value, low=0.0, high=1.0):
    return max(low, min(high, value))


def _to_float(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _to_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _color(r, g, b):
    return [round(_clamp(r), 4), round(_clamp(g), 4), round(_clamp(b), 4)]


def _stable_hash(*parts):
    """Stable 63-bit hash (SQLite stores signed 64-bit integers)."""
    payload = "|".join(str(part) for part in parts).encode("utf-8", "replace")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, "big") & 0x7FFF_FFFF_FFFF_FFFF


def _description_digest(normalized):
    return hashlib.blake2b(normalized.encode("utf-8"), digest_size=8).hexdigest()


def _shift_color(color, rng, hue=0.01, sat=0.03, val=0.03,
                 sat_floor=0.05, val_floor=0.04):
    r, g, b = color[:3]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = (h + rng.uniform(-hue, hue)) % 1.0
    s = _clamp(s + rng.uniform(-sat, sat), sat_floor, 1.0)
    v = _clamp(v + rng.uniform(-val, val), val_floor, 1.0)
    return _color(*colorsys.hsv_to_rgb(h, s, v))


def _shift_color_values(color, hue, sat, val, sat_floor=0.05, val_floor=0.04):
    r, g, b = color[:3]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = (h + hue) % 1.0
    s = _clamp(s + sat, sat_floor, 1.0)
    v = _clamp(v + val, val_floor, 1.0)
    return _color(*colorsys.hsv_to_rgb(h, s, v))


def _deep_update(target, source):
    for key, value in source.items():
        if key in target and isinstance(target[key], dict) and isinstance(value, dict):
            _deep_update(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
    return target


def _validate_color(value, default):
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return list(default[:3])
    try:
        return _color(float(value[0]), float(value[1]), float(value[2]))
    except (TypeError, ValueError):
        return list(default[:3])


def _one_of(value, choices, fallback=None):
    if value in choices:
        return value
    return fallback if fallback is not None else choices[0]


def _with(base, **overrides):
    result = dict(base)
    result.update(overrides)
    return result


# ---------------------------------------------------------------------------
# Material palettes (flat, per class -- evolution is about anatomy, not paint)
# ---------------------------------------------------------------------------
CLASS_PALETTES = {
    "humanoid": {
        "body": _color(0.72, 0.56, 0.44),
        "secondary": _color(0.16, 0.12, 0.10),   # hair
        "eye": _color(0.30, 0.24, 0.16),
        "mouth": _color(0.42, 0.20, 0.20),
        "claw": _color(0.82, 0.76, 0.62),
        "sclera": _color(0.92, 0.91, 0.87),
    },
    "beast": {
        "body": _color(0.32, 0.24, 0.18),
        "secondary": _color(0.20, 0.14, 0.10),   # mane / tuft
        "eye": _color(0.82, 0.58, 0.20),
        "mouth": _color(0.22, 0.10, 0.10),
        "claw": _color(0.78, 0.72, 0.60),
        "sclera": _color(0.90, 0.84, 0.70),
    },
    "aquatic": {
        "body": _color(0.24, 0.52, 0.52),
        "secondary": _color(0.30, 0.68, 0.66),   # fins
        "eye": _color(0.22, 0.78, 0.76),
        "mouth": _color(0.14, 0.28, 0.30),
        "claw": _color(0.42, 0.62, 0.60),
        "sclera": _color(0.88, 0.96, 0.94),
    },
    "flying": {
        "body": _color(0.68, 0.56, 0.44),
        "secondary": _color(0.40, 0.32, 0.24),   # feathers
        "eye": _color(0.40, 0.30, 0.18),
        "mouth": _color(0.34, 0.20, 0.16),
        "claw": _color(0.82, 0.68, 0.30),
        "sclera": _color(0.94, 0.92, 0.86),
    },
    "golem": {
        "body": _color(0.38, 0.36, 0.33),
        "secondary": _color(0.27, 0.26, 0.24),
        "eye": _color(0.95, 0.62, 0.22),
        "mouth": _color(0.10, 0.09, 0.08),
        "claw": _color(0.44, 0.42, 0.38),
        "sclera": _color(0.12, 0.11, 0.10),
    },
}


# ---------------------------------------------------------------------------
# Anatomy baselines
# ---------------------------------------------------------------------------
_BASE_PROPORTIONS = {
    "height": 1.0,
    "build": 1.0,
    "limb": 1.0,
    "head": 1.0,
    "neck": 1.0,
    "torso": 1.0,
    "shoulder": 1.0,
    "hip": 1.0,
    "waist": 1.0,
    "arm_length": 1.0,
    "leg_length": 1.0,
    "tail_length": 1.0,
    "wing_span": 1.0,
    "stance": 0.0,
}

_BASE_FACE = {
    "eye_size": 1.0,
    "eye_spacing": 1.0,
    "eye_tilt": 0.0,
    "brow": 1.0,
    "nose": 1.0,
    "mouth": 1.0,
    "jaw": 1.0,
    "cheek": 1.0,
    "ear": 1.0,
    "muzzle": 0.0,
    "beak": 0.0,
    "fang": 0.0,
    "teeth": 6,
    "tooth_size": 1.0,
}

_BASE_HEAD = {
    "shape": "oval",
    "crest": "none",
    "crest_size": 1.0,
    "hair": "short",
}

_BASE_BODY = {"chest": 1.0, "belly": 1.0, "hunch": 0.0}
_BASE_LIMBS = {"tail": 0.0, "wings": 0.0, "fins": 0.0, "claws": 0.0}

_HEAD_SHAPES = {
    "humanoid": ("oval", "long", "round", "heart"),
    "beast": ("canine", "feline", "bovine", "draconic"),
    "aquatic": ("mer", "eel", "cetacean"),
    "flying": ("avian", "owl", "harpy"),
    "golem": ("boulder", "monolith", "carved"),
}
_HEAD_CRESTS = {
    "humanoid": ("none", "ears", "horns"),
    "beast": ("ears", "horns", "mane"),
    "aquatic": ("fin", "crest", "none"),
    "flying": ("feathers", "horns", "none"),
    "golem": ("none", "brow", "horns"),
}
_HEAD_HAIR = {
    "humanoid": ("short", "long", "braid", "none"),
    "beast": ("mane", "none"),
    "aquatic": ("none", "crest"),
    "flying": ("feathers", "none"),
    "golem": ("none",),
}


_CLASS_NOUNS = {
    "humanoid": (
        "Warden", "Sentinel", "Oracle", "Duelist", "Guardian", "Knight",
        "Wanderer", "Champion", "Herald", "Templar", "Sovereign", "Vindicator",
        "Ascendant", "Avenger", "Magus", "Prophet",
    ),
    "beast": (
        "Stalker", "Hunter", "Prowler", "Fang", "Behemoth", "Tracker",
        "Ravager", "Howler", "Predator", "Mauler", "Courser", "Devourer",
    ),
    "aquatic": (
        "Tidecaller", "Leviathan", "Naiad", "Current", "Reefkeeper",
        "Waveborn", "Abyss", "Riverwarden", "Pearl", "Depth", "Undertow",
        "Coral",
    ),
    "flying": (
        "Seraph", "Harpy", "Talon", "Skywarden", "Zephyr", "Wing",
        "Falconer", "Aerie", "Gale", "Plume", "Horizon", "Stormwing",
    ),
    "golem": (
        "Colossus", "Monolith", "Bulwark", "Sentinel", "Warden", "Titan",
        "Boulder", "Stoneheart", "Pillar", "Foundry", "Quarry", "Bastion",
    ),
}

CLASS_DESCRIPTIONS = {
    "humanoid": "Balanced biped with weighted torso, smooth limbs and sculpted face.",
    "beast": "Quadruped predator with muzzle, animal ears, fangs, claws and tail.",
    "aquatic": "Merfolk body with a long tail, fluke, fins, gills and large eyes.",
    "flying": "Avian wing-armed anatomy with feathers, talons, beak and crest.",
    "golem": "Bulky construct of rounded stone masses, huge fists and glowing eyes.",
}

CLASS_SPECS = {
    "humanoid": {
        "label": "Humanoid",
        "description": CLASS_DESCRIPTIONS["humanoid"],
        "palette": CLASS_PALETTES["humanoid"],
        "proportions": _with(_BASE_PROPORTIONS),
        "face": _with(_BASE_FACE, teeth=6, tooth_size=1.0),
        "head": _with(_BASE_HEAD, shape="oval", crest="none", hair="short"),
        "body": _with(_BASE_BODY),
        "limbs": _with(_BASE_LIMBS),
    },
    "beast": {
        "label": "Beast",
        "description": CLASS_DESCRIPTIONS["beast"],
        "palette": CLASS_PALETTES["beast"],
        "proportions": _with(_BASE_PROPORTIONS, height=0.98, build=1.02, neck=0.95),
        "face": _with(
            _BASE_FACE, eye_size=1.04, eye_spacing=1.06, eye_tilt=0.03,
            brow=1.08, nose=1.10, mouth=1.04, jaw=1.06, cheek=1.00, ear=1.15,
            muzzle=1.00, beak=0.0, fang=0.55, teeth=6, tooth_size=1.15,
        ),
        "head": _with(_BASE_HEAD, shape="canine", crest="ears", hair="mane"),
        "body": _with(_BASE_BODY, chest=1.06, belly=1.00, hunch=0.35),
        "limbs": _with(_BASE_LIMBS, tail=1.0, wings=0.0, fins=0.0, claws=1.0),
    },
    "aquatic": {
        "label": "Aquatic",
        "description": CLASS_DESCRIPTIONS["aquatic"],
        "palette": CLASS_PALETTES["aquatic"],
        "proportions": _with(_BASE_PROPORTIONS, neck=1.0, hip=0.98),
        "face": _with(
            _BASE_FACE, eye_size=1.18, eye_spacing=1.08, eye_tilt=-0.02,
            brow=0.90, nose=0.80, mouth=1.00, jaw=1.00, cheek=1.00, ear=1.05,
            muzzle=0.15, beak=0.0, fang=0.15, teeth=2, tooth_size=0.86,
        ),
        "head": _with(_BASE_HEAD, shape="mer", crest="fin", hair="none"),
        "body": _with(_BASE_BODY, chest=1.00, belly=1.00, hunch=0.05),
        "limbs": _with(_BASE_LIMBS, tail=1.0, wings=0.0, fins=1.0, claws=0.0),
    },
    "flying": {
        "label": "Flying",
        "description": CLASS_DESCRIPTIONS["flying"],
        "palette": CLASS_PALETTES["flying"],
        "proportions": _with(_BASE_PROPORTIONS, height=1.0, build=0.98, waist=0.96),
        "face": _with(
            _BASE_FACE, eye_size=1.08, eye_spacing=1.02, eye_tilt=0.0,
            brow=1.00, nose=0.80, mouth=0.90, jaw=1.00, cheek=0.98, ear=0.85,
            muzzle=0.0, beak=1.0, fang=0.0, teeth=0, tooth_size=1.0,
        ),
        "head": _with(_BASE_HEAD, shape="avian", crest="feathers", hair="none"),
        "body": _with(_BASE_BODY, chest=1.00, belly=0.95, hunch=0.03),
        "limbs": _with(_BASE_LIMBS, tail=0.45, wings=1.0, fins=0.0, claws=1.0),
    },
    "golem": {
        "label": "Golem",
        "description": CLASS_DESCRIPTIONS["golem"],
        "palette": CLASS_PALETTES["golem"],
        "proportions": _with(
            _BASE_PROPORTIONS, height=1.02, build=1.10, neck=0.95,
            torso=1.05, shoulder=1.05, waist=1.05,
        ),
        "face": _with(
            _BASE_FACE, eye_size=0.90, eye_spacing=1.12, eye_tilt=0.0,
            brow=1.25, nose=1.10, mouth=1.00, jaw=1.08, cheek=1.00, ear=0.85,
            muzzle=0.0, beak=0.0, fang=0.0, teeth=0, tooth_size=1.0,
        ),
        "head": _with(_BASE_HEAD, shape="boulder", crest="brow", hair="none"),
        "body": _with(_BASE_BODY, chest=1.18, belly=1.08, hunch=0.15),
        "limbs": _with(_BASE_LIMBS, tail=0.0, wings=0.0, fins=0.0, claws=0.15),
    },
}


def _build_builtin_definition(anatomy):
    spec = CLASS_SPECS[anatomy]
    return {
        "version": GENOME_VERSION,
        "key": anatomy,
        "label": spec["label"],
        "description": spec["description"],
        "anatomy": anatomy,
        "builtin": True,
        "palette": copy.deepcopy(spec["palette"]),
        "proportions": copy.deepcopy(spec["proportions"]),
        "face": copy.deepcopy(spec["face"]),
        "head": copy.deepcopy(spec["head"]),
        "body": copy.deepcopy(spec["body"]),
        "limbs": copy.deepcopy(spec["limbs"]),
        "nouns": list(_CLASS_NOUNS[anatomy]),
    }


BUILTIN_CLASS_DEFINITIONS = {
    anatomy: _build_builtin_definition(anatomy) for anatomy in CLASSES
}


# ---------------------------------------------------------------------------
# Value ranges
# ---------------------------------------------------------------------------
_FACE_RANGES = {
    "eye_size": (0.70, 1.40),
    "eye_spacing": (0.78, 1.30),
    "eye_tilt": (-0.22, 0.22),
    "brow": (0.60, 1.45),
    "nose": (0.65, 1.40),
    "mouth": (0.70, 1.35),
    "jaw": (0.75, 1.25),
    "cheek": (0.75, 1.25),
    "ear": (0.55, 1.65),
    "muzzle": (0.0, 1.40),
    "beak": (0.0, 1.35),
    "fang": (0.0, 1.20),
    "tooth_size": (0.55, 1.50),
}
TEETH_RANGE = (0, 12)

_PROPORTION_RANGES = {
    "height": (0.88, 1.16),
    "build": (0.80, 1.24),
    "limb": (0.82, 1.20),
    "head": (0.82, 1.20),
    "neck": (0.78, 1.22),
    "torso": (0.86, 1.14),
    "shoulder": (0.80, 1.20),
    "hip": (0.82, 1.18),
    "waist": (0.82, 1.18),
    "arm_length": (0.86, 1.14),
    "leg_length": (0.86, 1.14),
    "tail_length": (0.75, 1.30),
    "wing_span": (0.84, 1.18),
    "stance": (-0.12, 0.12),
}

_BODY_RANGES = {
    "chest": (0.70, 1.40),
    "belly": (0.70, 1.40),
    "hunch": (-0.12, 0.60),
}
_LIMB_RANGES = {
    "tail": (0.0, 1.0),
    "wings": (0.0, 1.0),
    "fins": (0.0, 1.0),
    "claws": (0.0, 1.0),
}

# Narrow per-character variation limits. The seed is derived from the player
# and the class key, so two characters of the same class and level differ only
# inside these limits while the class stays clearly recognisable.
_VARIATION_LIMITS = {
    "proportions": {
        "height": 0.020, "build": 0.025, "limb": 0.022, "head": 0.028,
        "neck": 0.025, "torso": 0.022, "shoulder": 0.025, "hip": 0.025,
        "waist": 0.025, "arm_length": 0.022, "leg_length": 0.022,
        "tail_length": 0.040, "wing_span": 0.030, "stance": 0.018,
    },
    "face": {
        "eye_size": 0.055, "eye_spacing": 0.045, "eye_tilt": 0.060,
        "brow": 0.045, "nose": 0.055, "mouth": 0.050, "jaw": 0.040,
        "cheek": 0.040, "ear": 0.080, "muzzle": 0.050, "beak": 0.045,
        "fang": 0.080, "tooth_size": 0.080,
    },
    "body": {"chest": 0.025, "belly": 0.025, "hunch": 0.035},
    "limbs": {"tail": 0.055, "wings": 0.035, "fins": 0.050, "claws": 0.055},
    "palette": {"hue": 0.010, "sat": 0.025, "val": 0.025},
}

# ---------------------------------------------------------------------------
# Base genome
# ---------------------------------------------------------------------------
BASE_GENOME = {
    "version": GENOME_VERSION,
    "level": BASE_LEVEL,
    "seed": 0,
    "tier": 0,
    "class": "humanoid",
    "class_key": "humanoid",
    "class_label": "Humanoid",
    "class_description": CLASS_DESCRIPTIONS["humanoid"],
    "class_definition": None,
    "style": "Base",
    "refinement": 0.0,
    "smoothness": 0.0,
    "palette": dict(CLASS_PALETTES["humanoid"]),
    "proportions": dict(_BASE_PROPORTIONS),
    "face": dict(_BASE_FACE),
    "head": dict(_BASE_HEAD),
    "body": dict(_BASE_BODY),
    "limbs": dict(_BASE_LIMBS),
}


# ---------------------------------------------------------------------------
# Class description parsing
# ---------------------------------------------------------------------------
_ANATOMY_KEYWORDS = {
    "humanoid": (
        "humanoid", "human", "biped", "bipedal", "person", "warrior",
        "knight", "elf", "dwarf", "orc", "goblin", "mage", "wizard",
        "warrior", "guardian", "paladin", "rogue", "ranger", "monk",
    ),
    "beast": (
        "beast", "animal", "wolf", "hound", "dog", "cat", "feline", "lion",
        "tiger", "bear", "fox", "boar", "ram", "goat", "deer", "quadruped",
        "beastlike", "dragon", "drake", "wyvern", "minotaur", "centaur",
        "panther", "leopard", "lynx", "jackal",
    ),
    "aquatic": (
        "aquatic", "water", "fish", "shark", "whale", "dolphin", "mermaid",
        "merman", "merfolk", "mer", "sea", "ocean", "tide", "coral",
        "octopus", "squid", "naga", "crab", "lobster", "gill", "river",
        "lake", "amphibian", "frog", "turtle", "seal",
    ),
    "flying": (
        "flying", "flyer", "bird", "avian", "angel", "harpy", "eagle",
        "hawk", "owl", "phoenix", "griffin", "winged", "wing", "wings",
        "feather", "feathered", "sky", "falcon", "raven", "crow", "bat",
    ),
    "golem": (
        "golem", "stone", "rock", "earth", "construct", "robot", "mech",
        "mechanical", "clay", "crystal", "iron", "metal", "automaton",
        "mineral", "granite", "boulder", "statue", "android", "machine",
    ),
}

_CLASS_ALIASES = {}
for _anatomy, _keywords in _ANATOMY_KEYWORDS.items():
    _CLASS_ALIASES[_anatomy] = _anatomy
    _CLASS_ALIASES[CLASS_LABELS[_anatomy].lower()] = _anatomy
    for _keyword in _keywords:
        _CLASS_ALIASES.setdefault(_keyword, _anatomy)
_CLASS_ALIASES.update({
    "beast like": "beast",
    "beastlike": "beast",
    "golem like": "golem",
    "golemlike": "golem",
    "fish like": "aquatic",
    "bird like": "flying",
    "human like": "humanoid",
    "winged creature": "flying",
    "four legged": "beast",
    "bipedal creature": "humanoid",
})

_GENERIC_DESCRIPTION_WORDS = {
    "a", "an", "the", "of", "with", "and", "or", "like", "class", "type",
    "kind", "creature", "creature", "being", "form", "race", "species",
    "very", "slightly", "has", "have", "having", "that", "is", "are",
    "looks", "looking", "body", "person", "animal",
}

_SIZE_WORDS = {
    "large": 1.22, "big": 1.22, "huge": 1.32, "giant": 1.32,
    "long": 1.16, "tall": 1.10, "small": 0.82, "tiny": 0.74,
    "short": 0.84, "wide": 1.18, "narrow": 0.86, "pointed": 1.16,
    "sharp": 1.10, "round": 1.10, "slender": 0.86, "thin": 0.86,
}

_NUMBER_WORDS = {
    "zero": 0, "none": 0, "no": 0, "one": 1, "two": 2, "three": 3,
    "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "couple": 2, "few": 3, "several": 6, "many": 8,
}

_COLOR_WORDS = {
    "red": (0.64, 0.20, 0.18), "crimson": (0.55, 0.12, 0.14),
    "orange": (0.72, 0.38, 0.14), "yellow": (0.78, 0.66, 0.20),
    "gold": (0.76, 0.60, 0.24), "green": (0.28, 0.52, 0.26),
    "emerald": (0.18, 0.56, 0.36), "blue": (0.24, 0.40, 0.66),
    "azure": (0.22, 0.48, 0.72), "cyan": (0.24, 0.66, 0.68),
    "teal": (0.20, 0.52, 0.52), "purple": (0.42, 0.26, 0.58),
    "violet": (0.48, 0.30, 0.64), "pink": (0.72, 0.44, 0.58),
    "white": (0.82, 0.82, 0.80), "ivory": (0.84, 0.80, 0.70),
    "black": (0.16, 0.16, 0.17), "obsidian": (0.18, 0.17, 0.20),
    "brown": (0.38, 0.28, 0.20), "gray": (0.46, 0.46, 0.45),
    "grey": (0.46, 0.46, 0.45), "silver": (0.62, 0.64, 0.68),
    "frost": (0.48, 0.64, 0.78), "ice": (0.54, 0.72, 0.82),
    "fire": (0.72, 0.32, 0.16), "flame": (0.76, 0.34, 0.14),
    "shadow": (0.22, 0.20, 0.26), "void": (0.24, 0.18, 0.40),
    "toxic": (0.42, 0.62, 0.20), "jade": (0.24, 0.56, 0.42),
}

_ANATOMY_DETECT_ORDER = ("golem", "aquatic", "flying", "beast", "humanoid")


def normalize_class_description(text):
    """Normalise a class name/description for stable mapping and storage."""
    text = str(text or "").strip().lower()
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def class_description_key(text):
    """Key used by the database registry to find a class definition."""
    return normalize_class_description(text)


def _detect_anatomy(normalized):
    tokens = normalized.split()
    token_set = set(tokens)
    if "dragon" in token_set or "drake" in token_set or "wyvern" in token_set:
        return "beast"
    wing_words = {"wing", "wings", "winged"}
    scores = {}
    for anatomy in CLASSES:
        keywords = _ANATOMY_KEYWORDS[anatomy]
        scores[anatomy] = sum(
            1 for keyword in keywords
            if keyword in token_set and not (anatomy == "flying" and keyword in wing_words)
        )
    best = max(scores.values()) if scores else 0
    if best == 0:
        return "flying" if token_set & wing_words else "humanoid"
    for anatomy in _ANATOMY_DETECT_ORDER:
        if scores[anatomy] == best:
            return anatomy
    return "humanoid"


def _size_near(text, noun_pattern):
    for match in re.finditer(noun_pattern, text):
        before = re.findall(r"[a-z]+", text[max(0, match.start() - 32):match.start()])[-2:]
        for index, word in enumerate(before):
            if word in _SIZE_WORDS:
                scale = _SIZE_WORDS[word]
                if index > 0 and before[index - 1] == "very":
                    scale = 1.0 + (scale - 1.0) * 1.35
                return scale
        after = re.findall(r"[a-z]+", text[match.end():match.end() + 24])[:2]
        if len(after) >= 2 and after[0] in ("is", "are") and after[1] in _SIZE_WORDS:
            return _SIZE_WORDS[after[1]]
    return None


def _label_from_description(description, anatomy):
    tokens = re.findall(r"[A-Za-z0-9]+", str(description))
    if not tokens:
        return CLASS_LABELS[anatomy]
    lower = [token.lower() for token in tokens]
    keywords = set(_ANATOMY_KEYWORDS[anatomy]) | {CLASS_LABELS[anatomy].lower()}
    index = next((i for i, token in enumerate(lower) if token in keywords), None)
    if index is not None:
        start = index
        while start > 0 and index - start < 2 and lower[start - 1] not in _GENERIC_DESCRIPTION_WORDS:
            start -= 1
        words = tokens[start:index + 1]
    else:
        words = [token for token in tokens if token.lower() not in _GENERIC_DESCRIPTION_WORDS][:3]
        if not words:
            words = [CLASS_LABELS[anatomy]]
    label = " ".join(word.capitalize() for word in words)
    return label[:48] or CLASS_LABELS[anatomy]


def _apply_description_overrides(definition, normalized, tokens):
    """Map description words onto anatomy targets; returns True if anything changed."""
    changed = False
    token_set = set(tokens)

    def target(section, key, value):
        nonlocal changed
        old = definition[section][key]
        if isinstance(old, float):
            value = float(value)
            if abs(old - value) > 1e-6:
                changed = True
        else:
            if old != value:
                changed = True
        definition[section][key] = value

    # Colour words tint the class palette.
    for token in tokens:
        if token in _COLOR_WORDS:
            base = _COLOR_WORDS[token]
            definition["palette"]["body"] = _color(*base)
            definition["palette"]["secondary"] = _color(base[0] * 0.58, base[1] * 0.58, base[2] * 0.58)
            definition["palette"]["claw"] = _color(0.82, 0.78, 0.68)
            changed = True
            break

    # Global proportions. Size words directly before a body part (e.g. "small
    # eyes", "short hair", "long tail") belong to that part, not to the height.
    body_part = r"(?:ears?|eyes?|nose|mouth|hair|tail|wings?|fangs?|teeth|horns?|antlers?|claws?|beak|snout|muzzle|head)"
    if re.search(r"\b(?:tall|towering|giant|gigantic)\b(?!\s+" + body_part + r")", normalized):
        target("proportions", "height", definition["proportions"]["height"] * 1.05)
    if re.search(r"\b(?:small|tiny|short)\b(?!\s+" + body_part + r")", normalized):
        target("proportions", "height", definition["proportions"]["height"] * 0.95)
    if token_set & {"muscular", "bulky", "heavy", "stout", "massive"}:
        target("proportions", "build", definition["proportions"]["build"] * 1.08)
        target("body", "chest", definition["body"]["chest"] * 1.06)
        target("body", "belly", definition["body"]["belly"] * 1.04)
    if token_set & {"slim", "slender", "lithe", "thin", "graceful"}:
        target("proportions", "build", definition["proportions"]["build"] * 0.94)
        target("proportions", "waist", definition["proportions"]["waist"] * 0.96)
    if token_set & {"hunched", "hunchback", "hunchbacked"}:
        target("body", "hunch", 0.36)

    # Face sizes.
    ears = _size_near(normalized, r"\b(?:ears?|ear)\b")
    if ears is not None:
        target("face", "ear", definition["face"]["ear"] * ears)
    eyes = _size_near(normalized, r"\b(?:eyes?|eye)\b")
    if eyes is not None:
        target("face", "eye_size", definition["face"]["eye_size"] * eyes)
    nose = _size_near(normalized, r"\b(?:nose|snout)\b")
    if nose is not None:
        target("face", "nose", definition["face"]["nose"] * nose)
    mouth = _size_near(normalized, r"\b(?:mouth|mouths)\b")
    if mouth is not None:
        target("face", "mouth", definition["face"]["mouth"] * mouth)

    if token_set & {"slit", "slitted"}:
        target("face", "eye_tilt", 0.12)
        target("face", "eye_size", definition["face"]["eye_size"] * 1.05)
    if token_set & {"wide"} and "eyes" in token_set:
        target("face", "eye_spacing", definition["face"]["eye_spacing"] * 1.10)

    # Teeth / fangs.
    teeth_match = re.search(
        r"\b(no|zero|none|one|two|three|four|five|six|seven|eight|nine|ten|"
        r"eleven|twelve|many|several|few|couple|\d+)\s+"
        r"(?:sharp\s+|tiny\s+|large\s+|long\s+)?(?:teeth|tooth|fangs?)\b",
        normalized,
    )
    if teeth_match:
        word = teeth_match.group(1)
        count = int(word) if word.isdigit() else _NUMBER_WORDS.get(word, definition["face"]["teeth"])
        target("face", "teeth", max(0, min(TEETH_RANGE[1], count)))
        if "fang" in teeth_match.group(0):
            target("face", "fang", max(0.35, definition["face"]["fang"]))
    elif "teeth" in token_set or "tooth" in token_set:
        target("face", "teeth", max(4, definition["face"]["teeth"]))
    if "fangs" in token_set or "fang" in token_set or "tusks" in token_set:
        target("face", "fang", max(0.45, definition["face"]["fang"]))
    if (token_set & {"sharp", "pointed"}) and ("teeth" in token_set or "tooth" in token_set):
        target("face", "tooth_size", definition["face"]["tooth_size"] * 1.15)

    # Head features.
    if token_set & {"horns", "horn", "horned", "antler", "antlers", "antlered"}:
        target("head", "crest", "horns")
        if token_set & {"antler", "antlers", "antlered"}:
            target("head", "crest_size", definition["head"]["crest_size"] * 1.15)
    if token_set & {"wings", "wing", "winged"}:
        target("limbs", "wings", max(0.65, definition["limbs"]["wings"]))
        if (token_set & {"large", "big"}) and "wings" in token_set:
            target("proportions", "wing_span", definition["proportions"]["wing_span"] * 1.08)
    if "no tail" in normalized or "tailless" in token_set:
        target("limbs", "tail", 0.0)
    elif token_set & {"tail", "tailed"}:
        target("limbs", "tail", max(0.65, definition["limbs"]["tail"]))
        if (token_set & {"long"}) and "tail" in token_set:
            target("proportions", "tail_length", definition["proportions"]["tail_length"] * 1.10)
        if (token_set & {"short"}) and "tail" in token_set:
            target("proportions", "tail_length", definition["proportions"]["tail_length"] * 0.90)
    if token_set & {"fins", "fin", "gills", "gill"}:
        target("limbs", "fins", max(0.65, definition["limbs"]["fins"]))
    if token_set & {"claws", "claw", "talons", "talon"}:
        target("limbs", "claws", max(0.65, definition["limbs"]["claws"]))
    if token_set & {"beak", "beaked"}:
        target("face", "beak", max(0.65, definition["face"]["beak"]))
    if token_set & {"muzzle", "snout", "snouted", "wolfish", "canine"}:
        target("face", "muzzle", max(0.65, definition["face"]["muzzle"]))
    if token_set & {"scales", "scaled"}:
        target("body", "chest", definition["body"]["chest"] * 1.03)

    # Hair.
    if "bald" in token_set or "hairless" in token_set:
        target("head", "hair", "none")
    elif "braid" in token_set or "braided" in token_set:
        target("head", "hair", "braid")
    elif "long" in token_set and "hair" in token_set:
        target("head", "hair", "long")
    elif "short" in token_set and "hair" in token_set:
        target("head", "hair", "short")

    # Dragon-like special case: winged, horned, fanged beast.
    if token_set & {"dragon", "drake", "wyvern"}:
        target("limbs", "wings", max(0.75, definition["limbs"]["wings"]))
        target("limbs", "tail", max(0.80, definition["limbs"]["tail"]))
        target("limbs", "claws", max(0.65, definition["limbs"]["claws"]))
        target("face", "muzzle", max(0.75, definition["face"]["muzzle"]))
        target("face", "fang", max(0.60, definition["face"]["fang"]))
        target("head", "crest", "horns")
        target("head", "shape", "draconic")
        target("head", "hair", "none")

    return changed


def _custom_nouns(label, anatomy):
    words = [word for word in re.findall(r"[A-Za-z0-9]+", label) if word.lower() not in _GENERIC_DESCRIPTION_WORDS]
    nouns = []
    if words:
        nouns.append(words[-1])
    for noun in _CLASS_NOUNS[anatomy]:
        if noun not in nouns:
            nouns.append(noun)
    return nouns[:14]


def resolve_class_definition(description, anatomy_hint=None):
    """Map a class name or description to a class definition.

    Exact built-in names/aliases return the built-in definition. A descriptive
    string is parsed into feature overrides; if any override applies, a new
    deterministic custom definition is returned, otherwise the closest
    built-in class definition is used.
    """
    original = str(description or "").strip()
    normalized = normalize_class_description(original)
    if not normalized:
        return builtin_class_definition(anatomy_hint or "humanoid")

    canonical = _CLASS_ALIASES.get(normalized)
    if canonical:
        return builtin_class_definition(canonical)

    anatomy = anatomy_hint if anatomy_hint in CLASSES else _detect_anatomy(normalized)
    if normalized in {CLASS_LABELS[anatomy].lower(), "creature"}:
        return builtin_class_definition(anatomy)

    definition = builtin_class_definition(anatomy)
    changed = _apply_description_overrides(definition, normalized, normalized.split())
    if not changed:
        return definition

    definition = _normalise_definition(definition, fallback_anatomy=anatomy)
    definition["builtin"] = False
    definition["key"] = "custom-" + _description_digest(normalized)[:12]
    definition["label"] = _label_from_description(original, anatomy)
    definition["description"] = original
    definition["nouns"] = _custom_nouns(definition["label"], anatomy)
    return _normalise_definition(definition, fallback_anatomy=anatomy)


def parse_class_description(description):
    """Public alias for :func:`resolve_class_definition`."""
    return resolve_class_definition(description)


# ---------------------------------------------------------------------------
# Definitions / validation
# ---------------------------------------------------------------------------
def builtin_class_definition(anatomy):
    anatomy = anatomy if anatomy in CLASSES else "humanoid"
    return copy.deepcopy(BUILTIN_CLASS_DEFINITIONS[anatomy])


def _normalise_definition(data, fallback_anatomy="humanoid"):
    if not isinstance(data, dict):
        data = {}
    anatomy = data.get("anatomy") or data.get("class") or fallback_anatomy
    if anatomy not in CLASSES:
        anatomy = fallback_anatomy if fallback_anatomy in CLASSES else "humanoid"
    defaults = builtin_class_definition(anatomy)

    definition = {
        "version": GENOME_VERSION,
        "key": str(data.get("key") or anatomy),
        "label": str(data.get("label") or defaults["label"]),
        "description": str(data.get("description") or defaults["description"]),
        "anatomy": anatomy,
        "builtin": bool(data.get("builtin", definition_key_is_builtin(data.get("key")))),
    }

    palette = data.get("palette") if isinstance(data.get("palette"), dict) else {}
    definition["palette"] = {
        key: _validate_color(palette.get(key), value)
        for key, value in defaults["palette"].items()
    }

    for section, ranges in (
        ("proportions", _PROPORTION_RANGES),
        ("face", _FACE_RANGES),
        ("body", _BODY_RANGES),
        ("limbs", _LIMB_RANGES),
    ):
        source = data.get(section) if isinstance(data.get(section), dict) else {}
        values = {}
        for key, (low, high) in ranges.items():
            default = defaults[section].get(key, BASE_GENOME[section].get(key, 1.0))
            values[key] = round(_clamp(_to_float(source.get(key), default), low, high), 4)
        definition[section] = values

    definition["face"]["teeth"] = max(
        TEETH_RANGE[0], min(TEETH_RANGE[1], _to_int(data.get("face", {}).get("teeth") if isinstance(data.get("face"), dict) else defaults["face"]["teeth"], defaults["face"]["teeth"]))
    )

    head = data.get("head") if isinstance(data.get("head"), dict) else {}
    default_head = defaults["head"]
    definition["head"] = {
        "shape": _one_of(head.get("shape"), _HEAD_SHAPES[anatomy], default_head["shape"]),
        "crest": _one_of(head.get("crest"), _HEAD_CRESTS[anatomy], default_head["crest"]),
        "hair": _one_of(head.get("hair"), _HEAD_HAIR[anatomy], default_head["hair"]),
        "crest_size": round(_clamp(_to_float(head.get("crest_size"), default_head["crest_size"]), 0.55, 1.75), 4),
    }

    nouns = data.get("nouns")
    if not isinstance(nouns, list) or not nouns:
        nouns = list(defaults["nouns"])
    definition["nouns"] = [str(noun) for noun in nouns if str(noun)][:16] or list(defaults["nouns"])
    return definition


def definition_key_is_builtin(key):
    return key in CLASSES


def normalize_class_definition(data, fallback_anatomy="humanoid"):
    """Validate a stored/embedded class definition."""
    return _normalise_definition(data, fallback_anatomy=fallback_anatomy)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def class_label(genome_or_class):
    if isinstance(genome_or_class, dict):
        label = genome_or_class.get("class_label")
        if label:
            return label
        name = genome_or_class.get("class")
        return CLASS_LABELS.get(name, "Unknown")
    return CLASS_LABELS.get(genome_or_class, "Unknown")


def is_current_genome(data):
    """True if a stored genome belongs to the current anatomy format."""
    if not isinstance(data, dict):
        return False
    try:
        return int(data.get("version", 0)) == GENOME_VERSION and data.get("class") in CLASSES
    except (TypeError, ValueError):
        return False


def is_supported_genome(data):
    """True if a stored genome can be loaded (legacy v2 is upgraded)."""
    if not isinstance(data, dict):
        return False
    try:
        return int(data.get("version", 0)) in SUPPORTED_GENOME_VERSIONS and data.get("class") in CLASSES
    except (TypeError, ValueError):
        return False


def is_mutated(genome):
    return bool(genome) and int(genome.get("level", 0)) >= MUTATION_START_LEVEL


def base_genome(player_name="", level=BASE_LEVEL):
    """Fresh copy of the angular base humanoid."""
    genome = copy.deepcopy(BASE_GENOME)
    genome["level"] = max(BASE_LEVEL, int(level))
    genome["seed"] = _stable_hash(player_name, genome["level"], "base")
    genome["class_definition"] = builtin_class_definition("humanoid")
    return genome


def refinement_for_level(level):
    """Deterministic polish level; strictly increasing with level >= 2."""
    level = max(BASE_LEVEL, int(level))
    if level < MUTATION_START_LEVEL:
        return 0.0
    value = 1.0 - REFINEMENT_DECAY * math.exp(-(level - 1) / REFINEMENT_TAU)
    return round(_clamp(value, 0.0, 1.0), 6)


def smoothness_for_refinement(refinement):
    return round(_clamp(SMOOTHNESS_BASE + SMOOTHNESS_RANGE * refinement, 0.0, 1.0), 6)


def _variation_spread(refinement):
    return max(0.30, 1.0 - 0.65 * refinement)


def _character_variation(player_name, player_id, class_key):
    rng = random.Random(_stable_hash(player_name, player_id, class_key, "character-variation"))
    variation = {
        "proportions": {},
        "face": {},
        "body": {},
        "limbs": {},
        "palette": {},
    }
    for section, limits in _VARIATION_LIMITS.items():
        for key, limit in limits.items():
            variation[section][key] = rng.uniform(-limit, limit)
    variation["face"]["teeth"] = rng.choice((-1, 0, 1))
    return variation


def style_signature(genome):
    """Geometry fingerprint used to guarantee each level looks different."""
    p = genome.get("proportions", {})
    f = genome.get("face", {})
    h = genome.get("head", {})
    b = genome.get("body", {})
    limbs = genome.get("limbs", {})
    return (
        genome.get("class_key", genome.get("class", "humanoid")),
        genome.get("class", "humanoid"),
        round(_to_float(genome.get("refinement"), 0.0), 4),
        round(_to_float(genome.get("smoothness"), 0.0), 4),
        h.get("shape"), h.get("crest"), h.get("hair"),
        round(_to_float(h.get("crest_size"), 1.0), 3),
        round(_to_float(p.get("height"), 1.0), 3),
        round(_to_float(p.get("build"), 1.0), 3),
        round(_to_float(p.get("limb"), 1.0), 3),
        round(_to_float(p.get("head"), 1.0), 3),
        round(_to_float(p.get("neck"), 1.0), 3),
        round(_to_float(p.get("torso"), 1.0), 3),
        round(_to_float(p.get("shoulder"), 1.0), 3),
        round(_to_float(p.get("hip"), 1.0), 3),
        round(_to_float(p.get("waist"), 1.0), 3),
        round(_to_float(p.get("arm_length"), 1.0), 3),
        round(_to_float(p.get("leg_length"), 1.0), 3),
        round(_to_float(p.get("tail_length"), 1.0), 3),
        round(_to_float(p.get("wing_span"), 1.0), 3),
        round(_to_float(p.get("stance"), 0.0), 3),
        round(_to_float(f.get("eye_size"), 1.0), 3),
        round(_to_float(f.get("eye_spacing"), 1.0), 3),
        round(_to_float(f.get("eye_tilt"), 0.0), 3),
        round(_to_float(f.get("brow"), 1.0), 3),
        round(_to_float(f.get("nose"), 1.0), 3),
        round(_to_float(f.get("mouth"), 1.0), 3),
        round(_to_float(f.get("jaw"), 1.0), 3),
        round(_to_float(f.get("cheek"), 1.0), 3),
        round(_to_float(f.get("ear"), 1.0), 3),
        round(_to_float(f.get("muzzle"), 0.0), 3),
        round(_to_float(f.get("beak"), 0.0), 3),
        round(_to_float(f.get("fang"), 0.0), 3),
        int(_to_int(f.get("teeth"), 0)),
        round(_to_float(f.get("tooth_size"), 1.0), 3),
        round(_to_float(b.get("chest"), 1.0), 3),
        round(_to_float(b.get("belly"), 1.0), 3),
        round(_to_float(b.get("hunch"), 0.0), 3),
        round(_to_float(limbs.get("tail"), 0.0), 3),
        round(_to_float(limbs.get("wings"), 0.0), 3),
        round(_to_float(limbs.get("fins"), 0.0), 3),
        round(_to_float(limbs.get("claws"), 0.0), 3),
    )


def _resolve_forced_definition(forced_class, forced_class_definition):
    if isinstance(forced_class_definition, dict):
        return _normalise_definition(forced_class_definition,
                                     fallback_anatomy=forced_class_definition.get("anatomy", "humanoid"))
    if isinstance(forced_class, str) and forced_class.strip():
        if forced_class in CLASSES:
            return builtin_class_definition(forced_class)
        return resolve_class_definition(forced_class)
    return None


def _choose_class_definition(rng, previous_definition, previous_class, switch_chance):
    if previous_definition is None or previous_class not in CLASSES:
        names = list(CLASSES)
        weights = [CLASS_WEIGHTS[name] for name in names]
        chosen = rng.choices(names, weights=weights, k=1)[0]
        return builtin_class_definition(chosen)
    if rng.random() < _clamp(switch_chance, 0.0, 1.0):
        names = [name for name in CLASSES if name != previous_class]
        weights = [CLASS_WEIGHTS[name] for name in names]
        return builtin_class_definition(rng.choices(names, weights=weights, k=1)[0])
    return copy.deepcopy(previous_definition)


def mutate_genome(previous, player_name="", level=MUTATION_START_LEVEL, player_id=-1,
                  class_switch_chance=DEFAULT_CLASS_SWITCH_CHANCE,
                  forced_class=None, forced_class_definition=None):
    """Evolve ``previous`` into the refined anatomy state for ``level``.

    ``forced_class`` may be a canonical class or a class description.
    ``forced_class_definition`` is the resolved definition used by the player
    lock. When a forced class/definition is supplied the class never changes,
    but the per-character variation is still applied.
    """
    level = max(BASE_LEVEL, int(level))
    if level < MUTATION_START_LEVEL:
        return base_genome(player_name, level)

    if is_supported_genome(previous):
        prev = ensure_genome(previous, player_name, previous.get("level", level - 1))
    else:
        prev = base_genome(player_name, level - 1)

    previous_definition = None
    if isinstance(prev.get("class_definition"), dict):
        previous_definition = _normalise_definition(prev["class_definition"],
                                                    fallback_anatomy=prev.get("class", "humanoid"))
    if previous_definition is None and prev.get("class") in CLASSES:
        previous_definition = builtin_class_definition(prev["class"])

    previous_class = prev.get("class") if prev.get("level", 1) >= MUTATION_START_LEVEL else None
    previous_refinement = _to_float(prev.get("refinement"), 0.0)
    previous_smoothness = _to_float(prev.get("smoothness"), 0.0)
    previous_style = prev.get("style", "")

    seed = _stable_hash(player_name, player_id, level, prev.get("seed", 0))
    rng = random.Random(seed)

    forced_definition = _resolve_forced_definition(forced_class, forced_class_definition)
    if forced_definition is not None:
        definition = forced_definition
    else:
        definition = _choose_class_definition(
            rng, previous_definition, previous_class, class_switch_chance
        )
    class_changed = (definition.get("key") != (previous_definition or {}).get("key"))

    refinement = max(previous_refinement, refinement_for_level(level))
    smoothness = max(previous_smoothness, smoothness_for_refinement(refinement))
    spread = _variation_spread(refinement)
    variation = _character_variation(player_name, player_id, definition["key"])

    genome = copy.deepcopy(prev)
    genome["version"] = GENOME_VERSION
    genome["level"] = level
    genome["seed"] = seed
    genome["tier"] = min(max(level - 1, 1), MAX_TIER)
    genome["class"] = definition["anatomy"]
    genome["class_key"] = definition["key"]
    genome["class_label"] = definition["label"]
    genome["class_description"] = definition["description"]
    genome["class_definition"] = definition
    genome["refinement"] = round(refinement, 6)
    genome["smoothness"] = round(smoothness, 6)

    genome["palette"] = _vary_palette(definition["palette"], variation, spread)
    genome["proportions"] = _vary_section(definition["proportions"], variation["proportions"],
                                          _PROPORTION_RANGES, spread, absolute=("stance",))
    genome["face"] = _vary_face(definition["face"], variation, spread)
    genome["head"] = _vary_head(definition["head"], variation, spread)
    genome["body"] = _vary_section(definition["body"], variation["body"],
                                   _BODY_RANGES, spread, absolute=("hunch",))
    genome["limbs"] = _vary_section(definition["limbs"], variation["limbs"],
                                    _LIMB_RANGES, spread, zero_stays_zero=True)

    if style_signature(genome) == style_signature(prev):
        _force_signature_change(genome, rng, definition)

    genome["style"] = _make_style_name(rng, definition, previous_style if not class_changed else "")
    return _finalise(genome)


def _vary_palette(palette, variation, spread):
    result = {}
    for key, value in palette.items():
        result[key] = _shift_color_values(
            value,
            variation["palette"]["hue"] * spread,
            variation["palette"]["sat"] * spread,
            variation["palette"]["val"] * spread,
        )
    return result


def _vary_section(target, variation, ranges, spread, absolute=(), zero_stays_zero=False):
    result = {}
    for key, (low, high) in ranges.items():
        base = _to_float(target.get(key), BASE_GENOME.get(key, 1.0) if key in BASE_GENOME else _default_section_value(key))
        delta = variation.get(key, 0.0) * spread
        if zero_stays_zero and base <= 0.0:
            value = 0.0
        elif key in absolute:
            value = base + delta
        else:
            value = base * (1.0 + delta)
        result[key] = round(_clamp(value, low, high), 4)
    return result


def _default_section_value(key):
    if key in _BASE_PROPORTIONS:
        return _BASE_PROPORTIONS[key]
    if key in _BASE_FACE:
        return _BASE_FACE[key]
    if key in _BASE_BODY:
        return _BASE_BODY[key]
    if key in _BASE_LIMBS:
        return _BASE_LIMBS[key]
    return 1.0


def _vary_face(target, variation, spread):
    result = {}
    for key, (low, high) in _FACE_RANGES.items():
        base = _to_float(target.get(key), _BASE_FACE.get(key, 1.0))
        delta = variation["face"].get(key, 0.0) * spread
        if base <= 0.0 and key in ("muzzle", "beak", "fang"):
            value = 0.0
        elif key == "eye_tilt":
            value = base + delta
        else:
            value = base * (1.0 + delta)
        result[key] = round(_clamp(value, low, high), 4)

    base_teeth = _to_int(target.get("teeth"), 0)
    teeth_delta = int(round(variation["face"].get("teeth", 0) * spread))
    if base_teeth <= 0:
        teeth = 0
    else:
        teeth = max(TEETH_RANGE[0], min(TEETH_RANGE[1], base_teeth + teeth_delta))
    result["teeth"] = teeth
    return result


def _vary_head(target, variation, spread):
    result = copy.deepcopy(target)
    base = _to_float(result.get("crest_size"), 1.0)
    delta = variation["proportions"].get("head", 0.0) * spread
    result["crest_size"] = round(_clamp(base * (1.0 + delta), 0.55, 1.75), 4)
    return result


def _make_style_name(rng, definition, previous_style):
    nouns = definition.get("nouns") or _CLASS_NOUNS.get(definition["anatomy"], ("Wanderer",))
    for _ in range(16):
        name = f"{rng.choice(_ADJECTIVES)} {rng.choice(nouns)}"
        if name != previous_style:
            return name
    return f"{rng.choice(_ADJECTIVES)} {rng.choice(nouns)}"


def _force_signature_change(genome, rng, definition):
    old = style_signature(genome)
    for _ in range(6):
        genome["head"]["crest_size"] = round(
            _clamp(genome["head"].get("crest_size", 1.0) * 1.02, 0.55, 1.75), 4
        )
        genome["face"]["eye_spacing"] = round(
            _clamp(genome["face"].get("eye_spacing", 1.0) * 1.01, 0.78, 1.30), 4
        )
        if genome["face"].get("teeth", 0) > 0:
            genome["face"]["teeth"] = min(TEETH_RANGE[1], genome["face"]["teeth"] + 1)
        genome["head"]["crest"] = genome.get("head", {}).get("crest", "none")
        if style_signature(genome) != old:
            return
    genome["smoothness"] = round(_clamp(genome.get("smoothness", 0.0) + 0.0001, 0.0, 1.0), 6)


def ensure_genome(data, player_name="", level=None):
    """Validate/repair a genome. Legacy v2 genomes are upgraded in memory."""
    if not is_supported_genome(data):
        return base_genome(player_name, level if level is not None else BASE_LEVEL)

    genome = copy.deepcopy(BASE_GENOME)
    _deep_update(genome, data)

    raw_level = level if level is not None else genome.get("level", BASE_LEVEL)
    genome["level"] = max(BASE_LEVEL, _to_int(raw_level, BASE_LEVEL))
    genome["seed"] = _to_int(genome.get("seed"), 0)
    genome["version"] = GENOME_VERSION

    class_anatomy = genome.get("class")
    if class_anatomy not in CLASSES:
        class_anatomy = "humanoid"

    raw_definition = genome.get("class_definition")
    if isinstance(raw_definition, dict) and raw_definition.get("anatomy") in CLASSES:
        definition = _normalise_definition(raw_definition, fallback_anatomy=class_anatomy)
    else:
        definition = builtin_class_definition(class_anatomy)
        raw_key = genome.get("class_key")
        if raw_key and _to_int(data.get("version"), 0) >= GENOME_VERSION and raw_key not in CLASSES:
            definition["key"] = str(raw_key)
            definition["label"] = str(genome.get("class_label") or definition["label"])
            definition["description"] = str(genome.get("class_description") or definition["description"])
            definition["builtin"] = False
            definition["nouns"] = _custom_nouns(definition["label"], definition["anatomy"])
            definition = _normalise_definition(definition, fallback_anatomy=definition["anatomy"])

    genome["class"] = definition["anatomy"]
    genome["class_key"] = definition["key"]
    genome["class_label"] = definition["label"]
    genome["class_description"] = definition["description"]
    genome["class_definition"] = definition

    genome["tier"] = max(0, max(_to_int(genome.get("tier"), max(0, genome["level"] - 1)),
                                min(MAX_TIER, max(0, genome["level"] - 1))))

    refinement = max(_to_float(genome.get("refinement"), 0.0), refinement_for_level(genome["level"]))
    genome["refinement"] = round(_clamp(refinement, 0.0, 1.0), 6)
    if genome["level"] >= MUTATION_START_LEVEL:
        genome["smoothness"] = round(max(
            _to_float(genome.get("smoothness"), 0.0),
            smoothness_for_refinement(genome["refinement"]),
        ), 6)
    else:
        genome["refinement"] = 0.0
        genome["smoothness"] = 0.0

    palette = genome.get("palette") if isinstance(genome.get("palette"), dict) else {}
    genome["palette"] = {
        key: _validate_color(palette.get(key), value)
        for key, value in definition["palette"].items()
    }

    for section, ranges in (
        ("proportions", _PROPORTION_RANGES),
        ("face", _FACE_RANGES),
        ("body", _BODY_RANGES),
        ("limbs", _LIMB_RANGES),
    ):
        if not isinstance(genome.get(section), dict):
            genome[section] = copy.deepcopy(definition[section])
        source = genome[section]
        values = {}
        for key, (low, high) in ranges.items():
            default = definition[section].get(key, _default_section_value(key))
            values[key] = round(_clamp(_to_float(source.get(key), default), low, high), 4)
        genome[section] = values

    face_source = genome["face"]
    face_source["teeth"] = max(
        TEETH_RANGE[0], min(TEETH_RANGE[1], _to_int(
            data.get("face", {}).get("teeth") if isinstance(data.get("face"), dict) else definition["face"]["teeth"],
            definition["face"]["teeth"],
        ))
    )

    head = genome.get("head") if isinstance(genome.get("head"), dict) else {}
    default_head = definition["head"]
    genome["head"] = {
        "shape": _one_of(head.get("shape"), _HEAD_SHAPES[definition["anatomy"]], default_head["shape"]),
        "crest": _one_of(head.get("crest"), _HEAD_CRESTS[definition["anatomy"]], default_head["crest"]),
        "hair": _one_of(head.get("hair"), _HEAD_HAIR[definition["anatomy"]], default_head["hair"]),
        "crest_size": round(_clamp(_to_float(head.get("crest_size"), default_head["crest_size"]), 0.55, 1.75), 4),
    }

    if not isinstance(genome.get("style"), str) or not genome["style"]:
        genome["style"] = "Base" if genome["level"] < MUTATION_START_LEVEL else "Wanderer"
    return _finalise(genome)


# ---------------------------------------------------------------------------
# Finalisation
# ---------------------------------------------------------------------------
_ADJECTIVES = (
    "Astral", "Aurora", "Ancient", "Blazing", "Calm", "Celestial", "Crimson",
    "Crystal", "Dawn", "Deep", "Dread", "Eclipse", "Elder", "Ember", "Ethereal",
    "Forest", "Frost", "Gilded", "Glacial", "Graceful", "Granite", "Hollow",
    "Ivory", "Jade", "Lunar", "Mystic", "Nebula", "Obsidian", "Onyx", "Pale",
    "Phantom", "Primal", "Radiant", "River", "Royal", "Runebound", "Sable",
    "Sapphire", "Shadow", "Silver", "Solar", "Spectral", "Star", "Stone",
    "Storm", "Sunken", "Thunder", "Tidal", "Twilight", "Umbral", "Verdant",
    "Void", "Wild", "Zenith",
)


def _finalise(genome):
    palette = genome.get("palette", {})
    genome["palette"] = {
        key: [round(float(c), 4) for c in value[:3]] for key, value in palette.items()
    }
    for section, keys in (
        ("proportions", tuple(_PROPORTION_RANGES)),
        ("face", tuple(_FACE_RANGES)),
        ("head", ("crest_size",)),
        ("body", ("chest", "belly", "hunch")),
        ("limbs", ("tail", "wings", "fins", "claws")),
    ):
        part = genome.get(section, {})
        for key in keys:
            if key in part:
                part[key] = round(float(part[key]), 4)

    genome["face"]["teeth"] = int(_to_int(genome.get("face", {}).get("teeth"), 0))
    genome["refinement"] = round(float(genome.get("refinement", 0.0)), 6)
    genome["smoothness"] = round(float(genome.get("smoothness", 0.0)), 6)
    genome["level"] = int(genome.get("level", BASE_LEVEL))
    genome["seed"] = int(genome.get("seed", 0))
    genome["tier"] = int(genome.get("tier", 0))
    genome["version"] = int(GENOME_VERSION)

    definition = genome.get("class_definition")
    if isinstance(definition, dict):
        genome["class"] = definition.get("anatomy", genome.get("class", "humanoid"))
        genome["class_key"] = definition.get("key", genome.get("class_key", genome["class"]))
        genome["class_label"] = definition.get("label", CLASS_LABELS.get(genome["class"], "Humanoid"))
        genome["class_description"] = definition.get("description", "")
    else:
        genome["class"] = genome.get("class", "humanoid")
        genome["class_key"] = genome.get("class_key", genome["class"])
        genome["class_label"] = genome.get("class_label") or CLASS_LABELS.get(genome["class"], "Humanoid")
        genome["class_description"] = genome.get("class_description", "")

    genome["style"] = str(genome.get("style", "Base"))
    return genome
