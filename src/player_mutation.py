"""Procedural hero mutation (v2).

The hero is not decorated with floating extras.  Evolution changes the body
itself: limbs become smoother and more graceful, the head is reshaped, a face
is sculpted, and on some level-ups the body plan switches between one of five
anatomical classes:

``humanoid``, ``beast``, ``aquatic``, ``flying`` and ``golem``.

A genome is a plain JSON-serialisable ``dict`` (no textures, no external
assets), stored in SQLite next to the player.  This module intentionally has
no OpenGL dependency so the mutation algorithm can be tested headless.
"""

from __future__ import annotations

import colorsys
import copy
import hashlib
import random

GENOME_VERSION = 2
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


# ---------------------------------------------------------------------------
# Helpers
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


def _shift_color(color, rng, hue=0.01, sat=0.03, val=0.03,
                 sat_floor=0.05, val_floor=0.04):
    r, g, b = color[:3]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = (h + rng.uniform(-hue, hue)) % 1.0
    s = _clamp(s + rng.uniform(-sat, sat), sat_floor, 1.0)
    v = _clamp(v + rng.uniform(-val, val), val_floor, 1.0)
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


def _one_of(value, choices):
    return value if value in choices else choices[0]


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
# Base genome
# ---------------------------------------------------------------------------
BASE_GENOME = {
    "version": GENOME_VERSION,
    "level": BASE_LEVEL,
    "seed": 0,
    "tier": 0,
    "class": "humanoid",
    "class_label": "Humanoid",
    "style": "Base",
    "smoothness": 0.0,
    "palette": dict(CLASS_PALETTES["humanoid"]),
    "proportions": {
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
    },
    "face": {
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
    },
    "head": {
        "shape": "oval",
        "crest": "none",
        "crest_size": 1.0,
        "hair": "short",
    },
    "body": {"chest": 1.0, "belly": 1.0, "hunch": 0.0},
    "limbs": {"tail": 0.0, "wings": 0.0, "fins": 0.0, "claws": 0.0},
}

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
_CLASS_FEATURE_DEFAULTS = {
    "humanoid": {"tail": 0.0, "wings": 0.0, "fins": 0.0, "claws": 0.0, "hunch": 0.0,
                 "muzzle": 0.0, "beak": 0.0, "fang": 0.0},
    "beast": {"tail": 1.0, "wings": 0.0, "fins": 0.0, "claws": 1.0, "hunch": 0.35,
              "muzzle": 1.0, "beak": 0.0, "fang": 0.55},
    "aquatic": {"tail": 1.0, "wings": 0.0, "fins": 1.0, "claws": 0.0, "hunch": 0.05,
                "muzzle": 0.15, "beak": 0.0, "fang": 0.15},
    "flying": {"tail": 0.45, "wings": 1.0, "fins": 0.0, "claws": 1.0, "hunch": 0.05,
               "muzzle": 0.0, "beak": 1.0, "fang": 0.0},
    "golem": {"tail": 0.0, "wings": 0.0, "fins": 0.0, "claws": 0.15, "hunch": 0.15,
              "muzzle": 0.0, "beak": 0.0, "fang": 0.0},
}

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

_FACE_RANGES = {
    "eye_size": (0.82, 1.26),
    "eye_spacing": (0.82, 1.22),
    "eye_tilt": (-0.18, 0.18),
    "brow": (0.65, 1.35),
    "nose": (0.75, 1.25),
    "mouth": (0.78, 1.28),
    "jaw": (0.82, 1.18),
    "cheek": (0.82, 1.18),
    "ear": (0.70, 1.35),
    "muzzle": (0.0, 1.35),
    "beak": (0.0, 1.3),
    "fang": (0.0, 1.1),
}

_PROPORTION_RANGES = {
    "height": (0.90, 1.12),
    "build": (0.84, 1.18),
    "limb": (0.86, 1.16),
    "head": (0.86, 1.16),
    "neck": (0.82, 1.18),
    "torso": (0.90, 1.10),
    "shoulder": (0.84, 1.16),
    "hip": (0.86, 1.14),
    "waist": (0.86, 1.14),
    "arm_length": (0.90, 1.10),
    "leg_length": (0.90, 1.10),
    "tail_length": (0.80, 1.25),
    "wing_span": (0.88, 1.12),
    "stance": (-0.10, 0.10),
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def class_label(genome_or_class):
    name = genome_or_class.get("class") if isinstance(genome_or_class, dict) else genome_or_class
    return CLASS_LABELS.get(name, "Unknown")


def is_current_genome(data):
    """True if a stored genome belongs to the current anatomy format."""
    if not isinstance(data, dict):
        return False
    try:
        return int(data.get("version", 0)) == GENOME_VERSION and data.get("class") in CLASSES
    except (TypeError, ValueError):
        return False


def is_mutated(genome):
    return bool(genome) and int(genome.get("level", 0)) >= MUTATION_START_LEVEL


def base_genome(player_name="", level=BASE_LEVEL):
    """Fresh copy of the angular base humanoid."""
    genome = copy.deepcopy(BASE_GENOME)
    genome["level"] = max(BASE_LEVEL, int(level))
    genome["seed"] = _stable_hash(player_name, genome["level"], "base")
    return genome


def style_signature(genome):
    """Geometry fingerprint used to guarantee each level looks different."""
    p = genome.get("proportions", {})
    f = genome.get("face", {})
    h = genome.get("head", {})
    b = genome.get("body", {})
    limbs = genome.get("limbs", {})
    return (
        genome.get("class", "humanoid"),
        round(_to_float(genome.get("smoothness"), 0.0), 2),
        h.get("shape"), h.get("crest"), h.get("hair"),
        round(_to_float(p.get("height"), 1.0), 2),
        round(_to_float(p.get("build"), 1.0), 2),
        round(_to_float(p.get("limb"), 1.0), 2),
        round(_to_float(p.get("head"), 1.0), 2),
        round(_to_float(p.get("neck"), 1.0), 2),
        round(_to_float(p.get("torso"), 1.0), 2),
        round(_to_float(p.get("shoulder"), 1.0), 2),
        round(_to_float(p.get("hip"), 1.0), 2),
        round(_to_float(p.get("waist"), 1.0), 2),
        round(_to_float(p.get("arm_length"), 1.0), 2),
        round(_to_float(p.get("leg_length"), 1.0), 2),
        round(_to_float(p.get("tail_length"), 1.0), 2),
        round(_to_float(p.get("wing_span"), 1.0), 2),
        round(_to_float(p.get("stance"), 0.0), 2),
        round(_to_float(f.get("eye_size"), 1.0), 2),
        round(_to_float(f.get("eye_spacing"), 1.0), 2),
        round(_to_float(f.get("eye_tilt"), 0.0), 2),
        round(_to_float(f.get("brow"), 1.0), 2),
        round(_to_float(f.get("nose"), 1.0), 2),
        round(_to_float(f.get("mouth"), 1.0), 2),
        round(_to_float(f.get("jaw"), 1.0), 2),
        round(_to_float(f.get("cheek"), 1.0), 2),
        round(_to_float(f.get("ear"), 1.0), 2),
        round(_to_float(f.get("muzzle"), 0.0), 2),
        round(_to_float(f.get("beak"), 0.0), 2),
        round(_to_float(f.get("fang"), 0.0), 2),
        round(_to_float(b.get("chest"), 1.0), 2),
        round(_to_float(b.get("belly"), 1.0), 2),
        round(_to_float(b.get("hunch"), 0.0), 2),
        round(_to_float(limbs.get("tail"), 0.0), 2),
        round(_to_float(limbs.get("wings"), 0.0), 2),
        round(_to_float(limbs.get("fins"), 0.0), 2),
        round(_to_float(limbs.get("claws"), 0.0), 2),
    )


def mutate_genome(previous, player_name="", level=MUTATION_START_LEVEL, player_id=-1,
                  class_switch_chance=DEFAULT_CLASS_SWITCH_CHANCE, forced_class=None):
    """Evolve ``previous`` into the next anatomy state.

    ``forced_class`` is used by the catalog renderer and tests; gameplay leaves
    it ``None`` so the class can switch randomly on each level-up.
    """
    level = max(BASE_LEVEL, int(level))
    if level < MUTATION_START_LEVEL:
        return base_genome(player_name, level)

    prev = previous if is_current_genome(previous) else base_genome(player_name, level - 1)
    prev = ensure_genome(prev, player_name, prev.get("level", level - 1))
    previous_class = prev.get("class") if prev.get("level", 1) >= MUTATION_START_LEVEL else None
    previous_style = prev.get("style", "")

    seed = _stable_hash(player_name, player_id, level, prev.get("seed", 0))
    rng = random.Random(seed)
    class_name = _choose_class(rng, previous_class, class_switch_chance, forced_class)
    class_changed = class_name != previous_class

    genome = copy.deepcopy(prev)
    genome["version"] = GENOME_VERSION
    genome["level"] = level
    genome["seed"] = seed
    genome["tier"] = min(max(level - 1, 1), MAX_TIER)
    genome["class"] = class_name
    genome["class_label"] = CLASS_LABELS[class_name]

    base_smoothness = 0.44 + rng.uniform(0.0, 0.10) if prev.get("level", 1) < MUTATION_START_LEVEL else \
        prev.get("smoothness", 0.0) + rng.uniform(0.035, 0.075)
    genome["smoothness"] = round(_clamp(base_smoothness, 0.42, 1.0), 4)

    genome["palette"] = _mutate_palette(rng, prev.get("palette"), class_name, class_changed)
    genome["proportions"] = _mutate_proportions(rng, prev.get("proportions", {}), class_name,
                                                class_changed, genome["tier"])
    genome["face"] = _mutate_face(rng, prev.get("face", {}), class_name, class_changed)
    genome["head"] = _mutate_head(rng, prev.get("head", {}), class_name, class_changed)
    genome["body"] = _mutate_body(rng, prev.get("body", {}), class_name, class_changed)
    genome["limbs"] = _mutate_limbs(rng, prev.get("limbs", {}), class_name, class_changed)

    if style_signature(genome) == style_signature(prev):
        _force_signature_change(genome, rng, class_name)

    genome["style"] = _make_style_name(rng, class_name, previous_style if not class_changed else "")
    return _finalise(genome)


def ensure_genome(data, player_name="", level=None):
    """Validate/repair a genome. Old-format genomes fall back to the base."""
    if not is_current_genome(data):
        return base_genome(player_name, level if level is not None else BASE_LEVEL)

    genome = copy.deepcopy(BASE_GENOME)
    _deep_update(genome, data)

    raw_level = level if level is not None else genome.get("level", BASE_LEVEL)
    genome["level"] = max(BASE_LEVEL, _to_int(raw_level, BASE_LEVEL))
    genome["seed"] = _to_int(genome.get("seed"), 0)
    genome["tier"] = max(0, _to_int(genome.get("tier"), max(0, genome["level"] - 1)))
    genome["version"] = GENOME_VERSION

    class_name = genome.get("class")
    if class_name not in CLASSES:
        class_name = "humanoid"
    genome["class"] = class_name
    genome["class_label"] = CLASS_LABELS[class_name]
    genome["smoothness"] = round(_clamp(_to_float(genome.get("smoothness"), 0.0), 0.0, 1.0), 4)
    if genome["level"] < MUTATION_START_LEVEL:
        genome["smoothness"] = 0.0

    for section in ("proportions", "face", "head", "body", "limbs"):
        if not isinstance(genome.get(section), dict):
            genome[section] = copy.deepcopy(BASE_GENOME[section])

    palette = genome.get("palette")
    if not isinstance(palette, dict):
        palette = {}
    defaults = CLASS_PALETTES[class_name]
    genome["palette"] = {
        key: _validate_color(palette.get(key), value) for key, value in defaults.items()
    }

    for key, (low, high) in _PROPORTION_RANGES.items():
        default = BASE_GENOME["proportions"][key]
        genome["proportions"][key] = round(
            _clamp(_to_float(genome["proportions"].get(key), default), low, high), 4
        )
    for key, (low, high) in _FACE_RANGES.items():
        default = BASE_GENOME["face"][key]
        genome["face"][key] = round(
            _clamp(_to_float(genome["face"].get(key), default), low, high), 4
        )
    for key in ("chest", "belly"):
        genome["body"][key] = round(_clamp(_to_float(genome["body"].get(key), 1.0), 0.75, 1.30), 4)
    genome["body"]["hunch"] = round(_clamp(_to_float(genome["body"].get("hunch"), 0.0), -0.10, 0.55), 4)
    for key in ("tail", "wings", "fins", "claws"):
        genome["limbs"][key] = round(_clamp(_to_float(genome["limbs"].get(key), 0.0), 0.0, 1.0), 4)

    genome["head"]["shape"] = _one_of(genome["head"].get("shape"), _HEAD_SHAPES[class_name])
    genome["head"]["crest"] = _one_of(genome["head"].get("crest"), _HEAD_CRESTS[class_name])
    genome["head"]["hair"] = _one_of(genome["head"].get("hair"), _HEAD_HAIR[class_name])
    genome["head"]["crest_size"] = round(
        _clamp(_to_float(genome["head"].get("crest_size"), 1.0), 0.6, 1.6), 4
    )

    if not isinstance(genome.get("style"), str) or not genome["style"]:
        genome["style"] = "Base" if genome["level"] < MUTATION_START_LEVEL else "Wanderer"
    return _finalise(genome)


# ---------------------------------------------------------------------------
# Mutation stages
# ---------------------------------------------------------------------------
def _choose_class(rng, previous_class, switch_chance, forced_class):
    if forced_class in CLASSES:
        return forced_class
    if previous_class not in CLASSES:
        names = list(CLASSES)
        weights = [CLASS_WEIGHTS[name] for name in names]
        return rng.choices(names, weights=weights, k=1)[0]
    if rng.random() < _clamp(switch_chance, 0.0, 1.0):
        names = [name for name in CLASSES if name != previous_class]
        weights = [CLASS_WEIGHTS[name] for name in names]
        return rng.choices(names, weights=weights, k=1)[0]
    return previous_class


def _mutate_palette(rng, previous, class_name, class_changed):
    defaults = CLASS_PALETTES[class_name]
    if class_changed or not isinstance(previous, dict):
        return {key: _shift_color(value, rng, hue=0.015, sat=0.03, val=0.04)
                for key, value in defaults.items()}
    palette = {}
    for key, default in defaults.items():
        palette[key] = _shift_color(previous.get(key, default), rng,
                                    hue=0.006, sat=0.022, val=0.022)
    return palette


def _mutate_proportions(rng, previous, class_name, class_changed, tier):
    result = {key: _to_float(previous.get(key), BASE_GENOME["proportions"][key])
              for key in BASE_GENOME["proportions"]}

    if class_changed:
        # A different body plan needs a different baseline silhouette.
        result.update({
            "height": rng.uniform(0.94, 1.04),
            "build": rng.uniform(0.92, 1.10),
            "limb": rng.uniform(0.92, 1.08),
            "head": rng.uniform(0.92, 1.10),
            "neck": rng.uniform(0.88, 1.12),
            "torso": rng.uniform(0.94, 1.06),
            "shoulder": rng.uniform(0.90, 1.10),
            "hip": rng.uniform(0.90, 1.10),
            "waist": rng.uniform(0.90, 1.10),
            "arm_length": rng.uniform(0.94, 1.06),
            "leg_length": rng.uniform(0.92, 1.08),
            "stance": rng.uniform(-0.04, 0.04),
        })

    drifts = {
        "height": (0.975, 1.025), "build": (0.975, 1.025),
        "limb": (0.980, 1.020), "head": (0.980, 1.020),
        "neck": (0.975, 1.025), "torso": (0.985, 1.015),
        "shoulder": (0.975, 1.025), "hip": (0.975, 1.025),
        "waist": (0.975, 1.025), "arm_length": (0.985, 1.015),
        "leg_length": (0.985, 1.015), "tail_length": (0.970, 1.030),
        "wing_span": (0.980, 1.020),
    }
    for key, (low, high) in drifts.items():
        result[key] = result[key] * rng.uniform(low, high)
    result["stance"] = result["stance"] + rng.uniform(-0.012, 0.012)

    # Higher tiers become slightly taller and more balanced, not wider.
    if tier >= 4:
        result["height"] += 0.003 * min(tier - 3, 7)
        result["build"] -= 0.002 * min(tier - 3, 5)

    for key, (low, high) in _PROPORTION_RANGES.items():
        result[key] = round(_clamp(result[key], low, high), 4)
    return result


def _mutate_face(rng, previous, class_name, class_changed):
    result = {key: _to_float(previous.get(key), BASE_GENOME["face"][key])
              for key in BASE_GENOME["face"]}

    feature_defaults = _CLASS_FEATURE_DEFAULTS[class_name]
    if class_changed:
        result["muzzle"] = feature_defaults["muzzle"] * rng.uniform(0.9, 1.1)
        result["beak"] = feature_defaults["beak"] * rng.uniform(0.9, 1.1)
        result["fang"] = feature_defaults["fang"] * rng.uniform(0.8, 1.2)
        if class_name == "golem":
            result["brow"] = rng.uniform(1.15, 1.35)
            result["jaw"] = rng.uniform(1.00, 1.15)
            result["ear"] = 0.0
        if class_name == "aquatic":
            result["eye_size"] = rng.uniform(1.10, 1.28)
            result["eye_spacing"] = rng.uniform(1.02, 1.18)
        if class_name == "beast":
            result["eye_spacing"] = rng.uniform(1.02, 1.18)
            result["ear"] = rng.uniform(1.05, 1.30)
        if class_name == "flying":
            result["beak"] = rng.uniform(0.95, 1.25)
            result["ear"] = rng.uniform(0.70, 1.00)
    else:
        result["muzzle"] = feature_defaults["muzzle"] + rng.uniform(-0.08, 0.08)
        result["beak"] = feature_defaults["beak"] + rng.uniform(-0.05, 0.05)
        result["fang"] = feature_defaults["fang"] + rng.uniform(-0.06, 0.06)

    for key in ("eye_size", "eye_spacing", "brow", "nose", "mouth", "jaw", "cheek", "ear"):
        result[key] = result[key] * rng.uniform(0.975, 1.025)
    result["eye_tilt"] = result["eye_tilt"] + rng.uniform(-0.025, 0.025)

    for key, (low, high) in _FACE_RANGES.items():
        result[key] = round(_clamp(result[key], low, high), 4)
    return result


def _mutate_head(rng, previous, class_name, class_changed):
    result = copy.deepcopy(previous) if isinstance(previous, dict) else {}
    shapes = _HEAD_SHAPES[class_name]
    crests = _HEAD_CRESTS[class_name]
    hairs = _HEAD_HAIR[class_name]

    if class_changed or result.get("shape") not in shapes or rng.random() < 0.30:
        result["shape"] = rng.choice(shapes)
    if class_changed or result.get("crest") not in crests or rng.random() < 0.40:
        result["crest"] = rng.choice(crests)
    if class_changed or result.get("hair") not in hairs or rng.random() < 0.35:
        result["hair"] = rng.choice(hairs)
    result["crest_size"] = _clamp(_to_float(result.get("crest_size"), 1.0) * rng.uniform(0.96, 1.05),
                                  0.7, 1.5)
    return result


def _mutate_body(rng, previous, class_name, class_changed):
    result = {
        "chest": _to_float(previous.get("chest"), 1.0),
        "belly": _to_float(previous.get("belly"), 1.0),
        "hunch": _to_float(previous.get("hunch"), 0.0),
    }
    feature_defaults = _CLASS_FEATURE_DEFAULTS[class_name]
    if class_changed:
        result["hunch"] = feature_defaults["hunch"] + rng.uniform(-0.05, 0.05)
        if class_name == "golem":
            result["chest"] = rng.uniform(1.10, 1.28)
            result["belly"] = rng.uniform(1.02, 1.18)
        elif class_name == "flying":
            result["chest"] = rng.uniform(0.94, 1.04)
            result["belly"] = rng.uniform(0.88, 1.00)
        elif class_name == "beast":
            result["chest"] = rng.uniform(1.05, 1.18)
            result["belly"] = rng.uniform(0.98, 1.10)
    else:
        result["chest"] *= rng.uniform(0.985, 1.015)
        result["belly"] *= rng.uniform(0.985, 1.015)
        result["hunch"] += rng.uniform(-0.02, 0.02)
    result["chest"] = round(_clamp(result["chest"], 0.75, 1.30), 4)
    result["belly"] = round(_clamp(result["belly"], 0.75, 1.30), 4)
    result["hunch"] = round(_clamp(result["hunch"], -0.10, 0.55), 4)
    return result


def _mutate_limbs(rng, previous, class_name, class_changed):
    defaults = _CLASS_FEATURE_DEFAULTS[class_name]
    result = {
        "tail": _clamp(_to_float(previous.get("tail"), 0.0), 0.0, 1.0),
        "wings": _clamp(_to_float(previous.get("wings"), 0.0), 0.0, 1.0),
        "fins": _clamp(_to_float(previous.get("fins"), 0.0), 0.0, 1.0),
        "claws": _clamp(_to_float(previous.get("claws"), 0.0), 0.0, 1.0),
    }
    if class_changed:
        result["tail"] = defaults["tail"] * rng.uniform(0.94, 1.06)
        result["wings"] = defaults["wings"]
        result["fins"] = defaults["fins"]
        result["claws"] = defaults["claws"] * rng.uniform(0.85, 1.15)
    else:
        result["tail"] = defaults["tail"] + (result["tail"] - defaults["tail"]) * 0.7 + rng.uniform(-0.03, 0.03)
        result["claws"] = defaults["claws"] + (result["claws"] - defaults["claws"]) * 0.7 + rng.uniform(-0.03, 0.03)
        result["wings"] = defaults["wings"]
        result["fins"] = defaults["fins"]
    for key in result:
        result[key] = round(_clamp(result[key], 0.0, 1.0), 4)
    return result


def _force_signature_change(genome, rng, class_name):
    old = style_signature(genome)
    # Smoothness, eyes and head shape are the least destructive knobs.
    genome["smoothness"] = round(_clamp(genome["smoothness"] + 0.03, 0.0, 1.0), 4)
    genome["face"]["eye_spacing"] = round(_clamp(genome["face"]["eye_spacing"] * 1.06, 0.82, 1.22), 4)
    genome["face"]["mouth"] = round(_clamp(genome["face"]["mouth"] * 1.05, 0.78, 1.28), 4)
    shapes = [shape for shape in _HEAD_SHAPES[class_name] if shape != genome["head"].get("shape")]
    if shapes:
        genome["head"]["shape"] = rng.choice(shapes)
    if style_signature(genome) == old:
        genome["proportions"]["height"] = round(
            _clamp(genome["proportions"]["height"] * 1.025, 0.90, 1.12), 4
        )


def _make_style_name(rng, class_name, previous_style):
    nouns = _CLASS_NOUNS[class_name]
    for _ in range(16):
        name = f"{rng.choice(_ADJECTIVES)} {rng.choice(nouns)}"
        if name != previous_style:
            return name
    return f"{rng.choice(_ADJECTIVES)} {rng.choice(nouns)}"


# ---------------------------------------------------------------------------
# Finalisation
# ---------------------------------------------------------------------------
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

    genome["smoothness"] = round(float(genome.get("smoothness", 0.0)), 4)
    genome["level"] = int(genome.get("level", BASE_LEVEL))
    genome["seed"] = int(genome.get("seed", 0))
    genome["tier"] = int(genome.get("tier", 0))
    genome["version"] = int(GENOME_VERSION)
    genome["class"] = genome.get("class", "humanoid")
    genome["class_label"] = CLASS_LABELS.get(genome["class"], "Humanoid")
    genome["style"] = str(genome.get("style", "Base"))
    return genome
