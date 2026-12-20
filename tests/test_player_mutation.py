"""Headless tests for anatomy-driven hero mutation and persistence."""

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from player_mutation import (  # noqa: E402
    BASE_LEVEL,
    CLASSES,
    MUTATION_START_LEVEL,
    base_genome,
    class_description_key,
    ensure_genome,
    is_current_genome,
    is_supported_genome,
    mutate_genome,
    normalize_class_description,
    refinement_for_level,
    resolve_class_definition,
    smoothness_for_refinement,
    style_signature,
)
from serializer import Serializer  # noqa: E402

try:  # Player pulls in glfw/OpenGL through the camera; skip if unavailable.
    import player as player_module  # noqa: E402
except Exception:  # pragma: no cover - depends on the test environment
    player_module = None


class MutationAlgorithmTests(unittest.TestCase):
    def test_base_is_the_plain_angular_humanoid(self):
        genome = base_genome("hero", 1)
        self.assertEqual(genome["level"], BASE_LEVEL)
        self.assertEqual(genome["class"], "humanoid")
        self.assertEqual(genome["smoothness"], 0.0)
        self.assertEqual(genome["head"]["crest"], "none")
        self.assertNotIn("aura", genome)
        self.assertNotIn("shoulders", genome)
        self.assertEqual(genome["limbs"]["wings"], 0.0)
        self.assertIn("eye_size", genome["face"])

    def test_level_below_threshold_stays_base(self):
        previous = base_genome("hero", 1)
        genome = mutate_genome(previous, "hero", 1)
        self.assertEqual(style_signature(genome), style_signature(previous))
        self.assertEqual(genome["smoothness"], 0.0)

    def test_first_mutation_switches_to_smooth_anatomy_with_a_face(self):
        base = base_genome("hero", 1)
        mutated = mutate_genome(base, "hero", MUTATION_START_LEVEL)
        self.assertEqual(mutated["level"], MUTATION_START_LEVEL)
        self.assertIn(mutated["class"], CLASSES)
        self.assertGreater(mutated["smoothness"], base["smoothness"])
        self.assertNotEqual(style_signature(mutated), style_signature(base))
        self.assertGreater(mutated["face"]["eye_size"], 0.0)
        self.assertGreater(mutated["face"]["mouth"], 0.0)
        self.assertTrue(mutated["style"])
        self.assertEqual(mutated["version"], 3)
        self.assertGreater(mutated["refinement"], 0.0)
        self.assertNotIn("aura", mutated)
        self.assertTrue(mutated["class_definition"])

    def test_every_level_mutates_the_visual_fingerprint(self):
        genome = base_genome("hero", 1)
        previous_signature = style_signature(genome)
        signatures = {previous_signature}
        smoothness = genome["smoothness"]
        previous_signature_refinement = genome["refinement"]
        for level in range(MUTATION_START_LEVEL, MUTATION_START_LEVEL + 24):
            genome = mutate_genome(genome, "hero", level)
            signature = style_signature(genome)
            self.assertEqual(genome["level"], level)
            self.assertNotEqual(signature, previous_signature,
                                f"level {level} produced the previous style")
            self.assertGreater(genome["smoothness"], smoothness)
            self.assertGreater(genome["refinement"], previous_signature_refinement)
            smoothness = genome["smoothness"]
            previous_signature_refinement = genome["refinement"]
            signatures.add(signature)
            previous_signature = signature
        self.assertEqual(len(signatures), 25)

    def test_all_five_classes_are_renderable_shapes(self):
        seen = set()
        for anatomy_name in CLASSES:
            genome = base_genome("hero", 1)
            for level in range(2, 6):
                genome = mutate_genome(genome, "hero", level, forced_class=anatomy_name)
            self.assertEqual(genome["class"], anatomy_name)
            self.assertIn(anatomy_name, genome["class_label"].lower())
            seen.add(genome["class"])
            self.assertNotIn("aura", genome)
        self.assertEqual(seen, set(CLASSES))

    def test_class_switch_chance_zero_keeps_the_class(self):
        genome = mutate_genome(base_genome("hero", 1), "hero", 2, forced_class="beast")
        start_class = genome["class"]
        for level in range(3, 12):
            genome = mutate_genome(genome, "hero", level, class_switch_chance=0.0)
            self.assertEqual(genome["class"], start_class)

    def test_class_switch_chance_one_always_changes_the_class(self):
        genome = mutate_genome(base_genome("hero", 1), "hero", 2, forced_class="beast")
        previous = genome["class"]
        for level in range(3, 12):
            genome = mutate_genome(genome, "hero", level, class_switch_chance=1.0)
            self.assertNotEqual(genome["class"], previous)
            previous = genome["class"]

    def test_random_evolution_can_switch_class(self):
        genome = base_genome("hero", 1)
        classes = set()
        for level in range(2, 40):
            genome = mutate_genome(genome, "hero", level)
            classes.add(genome["class"])
        self.assertGreater(len(classes), 1)

    def test_mutation_is_deterministic(self):
        first = mutate_genome(base_genome("hero", 1), "hero", 2)
        second = mutate_genome(base_genome("hero", 1), "hero", 2)
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))

    def test_different_players_get_different_heroes(self):
        first = mutate_genome(base_genome("alice", 1), "alice", 4, player_id=11)
        second = mutate_genome(None, "bob", 4, player_id=22)
        self.assertNotEqual(style_signature(first), style_signature(second))

    def test_genome_is_json_serialisable_and_repairable(self):
        genome = base_genome("hero", 1)
        for level in range(2, 9):
            genome = mutate_genome(genome, "hero", level)
        raw = json.dumps(genome)
        decoded = json.loads(raw)
        self.assertTrue(is_current_genome(decoded))
        repaired = ensure_genome(decoded, "hero", decoded["level"])
        self.assertEqual(style_signature(repaired), style_signature(genome))
        self.assertEqual(repaired["level"], genome["level"])

    def test_old_v1_genome_is_rejected(self):
        old = {"version": 1, "class": "humanoid", "level": 7, "aura": {"type": "ring"}}
        self.assertFalse(is_current_genome(old))
        repaired = ensure_genome(old, "hero", 7)
        self.assertEqual(repaired["version"], 3)
        self.assertEqual(repaired["smoothness"], 0.0)  # base fallback

    def test_ensure_genome_survives_broken_v2_data(self):
        repaired = ensure_genome(
            {"version": 2, "class": "golem", "level": 9,
             "face": {"eye_size": "wide", "muzzle": 99, "beak": -4},
             "head": {"shape": "unknown", "crest": "aura"},
             "body": "broken", "limbs": {"wings": 99, "tail": "x"},
             "proportions": {"height": 5, "build": -2}},
            "hero", 9,
        )
        self.assertEqual(repaired["level"], 9)
        self.assertEqual(repaired["class"], "golem")
        self.assertEqual(repaired["head"]["shape"], "boulder")
        self.assertLessEqual(repaired["proportions"]["height"], 1.16)
        self.assertGreaterEqual(repaired["proportions"]["build"], 0.80)
        self.assertLessEqual(repaired["limbs"]["wings"], 1.0)
        self.assertLessEqual(repaired["face"]["muzzle"], 1.40)
        self.assertGreaterEqual(repaired["face"]["beak"], 0.0)


    def test_refinement_is_monotonic_and_never_reset_by_class_switches(self):
        genome = base_genome("hero", 1)
        classes = set()
        previous_refinement = 0.0
        previous_smoothness = 0.0
        for level in range(MUTATION_START_LEVEL, 18):
            genome = mutate_genome(genome, "hero", level, class_switch_chance=1.0)
            classes.add(genome["class"])
            self.assertGreater(genome["refinement"], previous_refinement)
            self.assertGreater(genome["smoothness"], previous_smoothness)
            self.assertEqual(genome["refinement"], refinement_for_level(level))
            self.assertEqual(genome["smoothness"], smoothness_for_refinement(genome["refinement"]))
            previous_refinement = genome["refinement"]
            previous_smoothness = genome["smoothness"]
        self.assertGreater(len(classes), 1)

    def test_forced_class_definition_locks_the_class(self):
        custom = resolve_class_definition("frost dragon with big ears and four teeth")
        genome = base_genome("hero", 1)
        for level in range(2, 10):
            genome = mutate_genome(
                genome, "hero", level, forced_class_definition=custom,
                class_switch_chance=1.0,
            )
            self.assertEqual(genome["class_key"], custom["key"])
            self.assertEqual(genome["class_label"], custom["label"])
            self.assertEqual(genome["class"], "beast")
        self.assertGreaterEqual(genome["limbs"]["wings"], 0.70)
        self.assertLessEqual(genome["limbs"]["wings"], 0.85)

    def test_forced_anatomy_name_locks_builtin_class(self):
        genome = base_genome("hero", 1)
        for level in range(2, 8):
            genome = mutate_genome(genome, "hero", level, forced_class="flying")
            self.assertEqual(genome["class_key"], "flying")
            self.assertEqual(genome["class"], "flying")

    def test_variation_is_same_for_same_character(self):
        first = mutate_genome(base_genome("alice", 1), "alice", 7, player_id=11,
                              forced_class="beast")
        second = mutate_genome(base_genome("alice", 1), "alice", 7, player_id=11,
                               forced_class="beast")
        self.assertEqual(first, second)

    def test_variation_is_narrow_but_visible_between_characters(self):
        alice = mutate_genome(base_genome("alice", 1), "alice", 7, player_id=11,
                              forced_class="beast")
        bob = mutate_genome(base_genome("bob", 1), "bob", 7, player_id=22,
                            forced_class="beast")
        self.assertEqual(alice["class_key"], bob["class_key"])
        self.assertEqual(alice["refinement"], bob["refinement"])
        self.assertEqual(alice["class_definition"]["key"], bob["class_definition"]["key"])
        self.assertNotEqual(style_signature(alice), style_signature(bob))

        limits = {
            "height": 0.030, "build": 0.036, "limb": 0.032, "head": 0.040,
        }
        for key, limit in limits.items():
            a = alice["proportions"][key]
            b = bob["proportions"][key]
            self.assertLessEqual(abs(a - b) / max(a, b), limit,
                                 f"{key} differs too much: {a} vs {b}")
        for key, limit in (("ear", 0.13), ("nose", 0.09), ("eye_size", 0.09),
                           ("mouth", 0.09)):
            a = alice["face"][key]
            b = bob["face"][key]
            self.assertLessEqual(abs(a - b) / max(a, b), limit,
                                 f"{key} differs too much: {a} vs {b}")

    def test_teeth_count_is_part_of_the_genome_and_varies(self):
        base = resolve_class_definition("beast")
        self.assertEqual(base["face"]["teeth"], 6)
        seen = set()
        for index in range(30):
            genome = mutate_genome(base_genome(f"hero{index}", 1), f"hero{index}", 4,
                                   player_id=index, forced_class="beast")
            seen.add(genome["face"]["teeth"])
        self.assertGreater(len(seen), 1)
        self.assertTrue(all(0 <= teeth <= 12 for teeth in seen))

    def test_class_description_maps_to_builtin_when_it_names_a_class(self):
        for description, anatomy in (
            ("beast", "beast"),
            ("aquatic creature", "aquatic"),
            ("winged creature", "flying"),
            ("robot", "golem"),
        ):
            definition = resolve_class_definition(description)
            self.assertEqual(definition["anatomy"], anatomy)
            if description in ("beast", "robot"):
                self.assertTrue(definition["builtin"])

    def test_custom_class_description_creates_a_stable_definition(self):
        description = "a tall frost dragon with big ears, four teeth and long tail"
        first = resolve_class_definition(description)
        second = resolve_class_definition(description)
        other = resolve_class_definition("small aquatic with small eyes")

        self.assertTrue(first["key"].startswith("custom-"))
        self.assertEqual(first["key"], second["key"])
        self.assertEqual(first, second)
        self.assertNotEqual(first["key"], other["key"])
        self.assertEqual(first["anatomy"], "beast")
        self.assertEqual(first["label"], "Tall Frost Dragon")
        self.assertEqual(first["face"]["teeth"], 4)
        self.assertGreater(first["face"]["ear"], 1.15)
        self.assertGreater(first["limbs"]["wings"], 0.0)
        self.assertEqual(first["head"]["shape"], "draconic")
        self.assertLess(first["proportions"]["height"], 1.16)
        self.assertEqual(other["anatomy"], "aquatic")
        self.assertEqual(other["face"]["teeth"], 2)

    def test_description_limits_stay_inside_validation_ranges(self):
        definition = resolve_class_definition(
            "huge muscular dragon with giant eyes, tiny ears, twelve teeth, "
            "long wings and huge tail"
        )
        genome = mutate_genome(base_genome("hero", 1), "hero", 4,
                               forced_class_definition=definition)
        self.assertGreaterEqual(genome["proportions"]["height"], 0.88)
        self.assertLessEqual(genome["proportions"]["height"], 1.16)
        self.assertGreaterEqual(genome["proportions"]["build"], 0.80)
        self.assertLessEqual(genome["proportions"]["build"], 1.24)
        self.assertGreaterEqual(genome["face"]["ear"], 0.55)
        self.assertLessEqual(genome["face"]["ear"], 1.65)
        self.assertTrue(0 <= genome["face"]["teeth"] <= 12)

    def test_v2_genome_is_upgraded_preserving_class(self):
        legacy = {"version": 2, "class": "golem", "level": 9, "smoothness": 0.7,
                  "face": {"eye_size": 1.1}}
        self.assertTrue(is_supported_genome(legacy))
        self.assertFalse(is_current_genome(legacy))
        upgraded = ensure_genome(legacy, "hero", 9)
        self.assertEqual(upgraded["version"], 3)
        self.assertEqual(upgraded["class"], "golem")
        self.assertEqual(upgraded["class_key"], "golem")
        self.assertEqual(upgraded["class_label"], "Golem")
        self.assertGreater(upgraded["refinement"], 0.0)


class HeroPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test.db")
        self.serializer = Serializer(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_roundtrip_and_history(self):
        genome_2 = mutate_genome(base_genome("hero", 1), "hero", 2)
        genome_3 = mutate_genome(genome_2, "hero", 3)
        self.serializer.save_hero_model("hero", 2, genome_2, player_id=7,
                                        style_name=genome_2["style"])
        self.serializer.save_hero_model("hero", 3, genome_3, player_id=7,
                                        style_name=genome_3["style"])

        loaded = self.serializer.load_hero_model("hero", 3)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["level"], 3)
        self.assertEqual(loaded["genome"], genome_3)
        self.assertEqual(loaded["style_name"], genome_3["style"])

        latest = self.serializer.load_latest_hero_model("hero", 2)
        self.assertEqual(latest["level"], 2)
        self.assertEqual(latest["genome"], genome_2)

        history = self.serializer.load_hero_history("hero")
        self.assertEqual([entry["level"] for entry in history], [2, 3])
        self.assertEqual(history[-1]["genome"], genome_3)

    @staticmethod
    def _player_data():
        return {
            'pos_x': 1.0, 'pos_y': 2.0, 'pos_z': 3.0,
            'portal_x': 0.0, 'portal_y': 0.0, 'portal_z': 0.0,
            'height': 1.5, 'speed': 10.0, 'level': 4, 'life': 100, 'mana': 100,
            'weapon_left': 'rifle', 'weapon_right': 'gun',
            'ammo_left': 0, 'ammo_right': -1, 'killed_mobs': 30,
            'familiar_name': '', 'bag': '{}',
            'hero_level': 1, 'hero_seed': None, 'hero_name': '',
            'hero_player_name': None, 'hero_genome': None,
        }

    def test_player_row_mirrors_latest_hero(self):
        self.serializer.save_player(self._player_data())
        genome = mutate_genome(base_genome("hero", 1), "hero", 2)
        self.serializer.save_hero_model("hero", 2, genome, player_id=7)

        row = self.serializer.load_player()
        self.assertEqual(row['hero_level'], 2)
        self.assertEqual(row['hero_name'], genome['style'])
        self.assertEqual(row['hero_player_name'], 'hero')
        self.assertEqual(json.loads(row['hero_genome']), genome)

    def test_clear_hero_models(self):
        genome = mutate_genome(base_genome("hero", 1), "hero", 2)
        self.serializer.save_hero_model("hero", 2, genome)
        self.assertIsNotNone(self.serializer.load_hero_model("hero", 2))
        self.serializer.clear_hero_models("hero")
        self.assertIsNone(self.serializer.load_hero_model("hero", 2))
        self.assertEqual(self.serializer.load_hero_history("hero"), [])

    def test_old_database_is_migrated(self):
        old_path = os.path.join(self.temp_dir.name, "old.db")
        with sqlite3.connect(old_path) as conn:
            conn.execute('''
                CREATE TABLE player (
                    id INTEGER PRIMARY KEY, pos_x REAL, pos_y REAL, pos_z REAL,
                    portal_x REAL, portal_y REAL, portal_z REAL,
                    height REAL, speed REAL, level INTEGER, life INTEGER, mana INTEGER,
                    weapon_left INTEGER DEFAULT -1, weapon_right INTEGER DEFAULT 0,
                    ammo_left INTEGER DEFAULT 0, ammo_right INTEGER DEFAULT -1,
                    killed_mobs INTEGER, bag TEXT, familiar_name TEXT
                )
            ''')
            conn.commit()

        migrated = Serializer(old_path)
        with sqlite3.connect(old_path) as conn:
            columns = {row[1] for row in conn.execute("PRAGMA table_info(player)")}
            table = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='player_heroes'"
            ).fetchone()
        self.assertTrue({"hero_level", "hero_seed", "hero_name",
                         "hero_player_name", "hero_genome"} <= columns)
        self.assertIsNotNone(table)

        genome = mutate_genome(base_genome("hero", 1), "hero", 2)
        migrated.save_hero_model("hero", 2, genome)
        self.assertEqual(migrated.load_hero_model("hero", 2)["genome"], genome)


    def test_custom_class_definition_roundtrip(self):
        definition = resolve_class_definition("small aquatic with small eyes and long tail")
        description_key = class_description_key("small aquatic with small eyes and long tail")
        self.assertTrue(self.serializer.save_hero_class(definition, description_key=description_key))
        loaded = self.serializer.load_hero_class_by_description(description_key)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded["definition"], definition)
        self.assertEqual(loaded["class_key"], definition["key"])
        self.assertEqual(loaded["anatomy"], "aquatic")
        by_key = self.serializer.load_hero_class(definition["key"])
        self.assertEqual(by_key["definition"], definition)

        # A repeated description resolves to the same stored definition.
        again = resolve_class_definition("small aquatic with small eyes and long tail")
        self.assertEqual(again["key"], definition["key"])
        self.assertEqual(class_description_key("Small-Aquatic, with small eyes and long tail"),
                         description_key)


@unittest.skipIf(player_module is None, "Player dependencies (glfw/OpenGL) are unavailable")
class PlayerClassLockTests(unittest.TestCase):
    class FakeSound:
        def play(self, *args, **kwargs):
            pass

    class FakeModel:
        def __init__(self):
            self.genome = None

        def set_genome(self, genome):
            self.genome = genome

        def change_model_weapon(self, weapon, hand="right"):
            pass

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "player.db")
        self.patches = [
            mock.patch.object(player_module, "LevelUp", self.FakeSound),
            mock.patch.object(player_module, "BuildingUnlock", self.FakeSound),
        ]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.temp_dir.cleanup()

    def make_player(self, player_genome_description, name="hero"):
        config = {
            "db_path": self.db_path,
            "play_sounds": False,
            "player_genome_description": player_genome_description,
        }
        player = player_module.Player(
            config, name=name, height=1.5, speed=10.0, jump_force=8.0, gravity=20.0,
        )
        player.change_rotation_handler = lambda value: None
        player.set_model(self.FakeModel())
        return player

    def test_player_genome_description_locks_builtin_class(self):
        player = self.make_player("beast")
        for _ in range(40):
            player.add_kill()
        self.assertEqual(player.level, 4)
        player.save()
        history = player.serializer.load_hero_history("hero")
        self.assertEqual([entry["level"] for entry in history], [2, 3, 4])
        self.assertTrue(all(entry["genome"]["class_key"] == "beast" for entry in history))
        self.assertTrue(all(entry["genome"]["refinement"] == refinement_for_level(entry["level"])
                            for entry in history))

        reloaded = self.make_player("beast")
        self.assertEqual(reloaded.hero_class, "Beast")
        self.assertEqual(reloaded.hero_genome["class_key"], "beast")
        self.assertEqual(reloaded.hero_genome["style"], player.hero_genome["style"])

    def test_custom_class_description_is_registered_and_restored(self):
        description = "a tall frost dragon with big ears, four teeth and long tail"
        player = self.make_player(description)
        for _ in range(20):
            player.add_kill()
        self.assertEqual(player.level, 2)
        player.save()
        definition = player.hero_genome["class_definition"]
        self.assertTrue(definition["key"].startswith("custom-"))
        self.assertEqual(player.hero_class, definition["label"])

        registered = player.serializer.load_hero_class(definition["key"])
        self.assertIsNotNone(registered)
        self.assertEqual(registered["definition"]["key"], definition["key"])

        reloaded = self.make_player(description)
        self.assertEqual(reloaded.hero_genome["class_key"], definition["key"])
        self.assertEqual(reloaded.hero_genome["class_label"], definition["label"])
        self.assertEqual(reloaded.hero_genome["class_definition"]["key"], definition["key"])

    def test_player_genome_description_can_be_changed_at_runtime(self):
        player = self.make_player("beast")
        for _ in range(20):
            player.add_kill()
        player.set_player_genome_description("aquatic")
        self.assertEqual(player.hero_genome["class_key"], "aquatic")
        self.assertEqual(player.hero_class, "Aquatic")


if __name__ == "__main__":
    unittest.main()
