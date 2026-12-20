"""Headless tests for mob spawn clearance and player/mob separation."""

import math
import sys
import unittest
from pathlib import Path

import numpy

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mobs import Mob, MobManager  # noqa: E402


class FakePlayer:
    def __init__(self, position=(0.0, 1.5, 0.0)):
        self.position = position
        self.config = {"play_sounds": False}

    def take_damage(self, amount):
        pass


class FakeChunkManager:
    def __init__(self):
        self.chunks = {(0, 0): object()}


def make_manager(player, mobs):
    manager = MobManager.__new__(MobManager)
    manager.player = player
    manager.spawn_position = numpy.array(player.position, dtype=float)
    manager.active_mobs = {(0, 0): list(mobs)}
    manager.loaded_chunks = {(0, 0)}
    manager.pending_mobs = {}
    manager.chunk_manager = FakeChunkManager()
    manager.phys_size = 15.0
    manager.serializer = None
    manager.building_manager = None
    manager.house_manager = None
    manager.loot_manager = None
    manager.particles = []
    manager.dead_parts = []
    manager._spawn_area_cleared = False
    return manager


class SpawnClearanceTests(unittest.TestCase):
    def test_mob_at_spawn_is_relocated_four_sizes_away(self):
        player = FakePlayer()
        mob = Mob((0.0, 0.5, 0.0), 0, 0)
        manager = make_manager(player, [mob])

        moved = manager.clear_spawn_area()

        self.assertEqual(moved, 1)
        distance = math.hypot(mob.position[0], mob.position[2])
        self.assertAlmostEqual(distance, 4.0 * mob.collision_radius, places=6)

    def test_mobs_already_outside_the_spawn_area_are_untouched(self):
        player = FakePlayer()
        mob = Mob((10.0, 0.5, 0.0), 0, 0)
        manager = make_manager(player, [mob])

        moved = manager.clear_spawn_area()

        self.assertEqual(moved, 0)
        self.assertAlmostEqual(mob.position[0], 10.0)
        self.assertAlmostEqual(mob.position[2], 0.0)

    def test_first_update_clears_the_spawn_point(self):
        player = FakePlayer()
        mob = Mob((0.0, 0.5, 0.0), 0, 0)
        manager = make_manager(player, [mob])

        manager.update(1.0 / 60.0)

        distance = math.hypot(mob.position[0] - player.position[0],
                              mob.position[2] - player.position[2])
        self.assertAlmostEqual(distance, 4.0 * mob.collision_radius, places=6)


class PlayerMobSeparationTests(unittest.TestCase):
    def test_coincident_mob_is_pushed_out_of_the_player(self):
        player = FakePlayer(position=(1.0, 1.5, 2.0))
        mob = Mob((1.0, 0.5, 2.0), 0, 0)
        manager = make_manager(player, [mob])

        separated = manager._separate_mob_from_player(mob, player.position)

        self.assertTrue(separated)
        distance = math.hypot(mob.position[0] - player.position[0],
                              mob.position[2] - player.position[2])
        self.assertGreaterEqual(distance, 0.6 + mob.collision_radius - 1e-6)

    def test_mob_update_separates_from_coincident_player(self):
        player_pos = (1.0, 1.5, 2.0)
        mob = Mob((1.0, 0.5, 2.0), 0, 0)

        mob.update(1.0 / 60.0, player_pos, 15.0)

        distance = math.hypot(mob.position[0] - player_pos[0],
                              mob.position[2] - player_pos[2])
        self.assertGreaterEqual(distance, 0.6 + mob.collision_radius - 1e-6)

    def test_mob_mob_overlap_uses_each_collision_radius(self):
        player = FakePlayer()
        basic = Mob((0.0, 0.5, 0.0), 0, 0, collision_radius=0.6)
        elite = Mob((0.0, 0.5, 0.0), 0, 0, collision_radius=1.15)
        manager = make_manager(player, [basic, elite])

        manager._separate_mobs([basic, elite], iterations=3)

        distance = math.hypot(basic.position[0] - elite.position[0],
                              basic.position[2] - elite.position[2])
        self.assertGreaterEqual(distance, 0.6 + 1.15 - 1e-6)


if __name__ == "__main__":
    unittest.main()


class DuplicateMobCleanupTests(unittest.TestCase):
    def test_duplicate_saved_records_are_loaded_once(self):
        class FakeSerializer:
            def load_mobs(self, cx, cz):
                record = {
                    "pos_x": 0.0, "pos_y": 0.5, "pos_z": 0.0,
                    "npc_type": "basic", "health": 50, "max_health": 50,
                }
                return [dict(record) for _ in range(20)]

        player = FakePlayer()
        manager = make_manager(player, [])
        manager.serializer = FakeSerializer()
        manager.max_mobs = 30
        manager.wraith_class = None
        manager.elite_class = None

        mobs = manager._load_mobs_for_chunk(0, 0)

        self.assertEqual(len(mobs), 1)

    def test_cross_chunk_duplicates_are_loaded_once(self):
        class FakeSerializer:
            def load_mobs(self, cx, cz):
                record = {
                    "pos_x": 5.0, "pos_y": 0.5, "pos_z": 5.0,
                    "npc_type": "basic", "health": 50, "max_health": 50,
                }
                return [dict(record)]

        player = FakePlayer()
        manager = make_manager(player, [])
        manager.serializer = FakeSerializer()
        manager.loaded_chunks = set()
        manager.max_mobs = 30

        first = manager._load_mobs_for_chunk(0, 0)
        manager.active_mobs[(0, 0)] = first
        manager.loaded_chunks.add((0, 0))
        second = manager._load_mobs_for_chunk(1, 0)

        self.assertEqual(len(first), 1)
        self.assertEqual(second, [])


class SpawnWallCleanupTests(unittest.TestCase):
    def test_walls_at_spawn_are_removed_and_far_walls_kept(self):
        from building import Wall, WallManager

        player = FakePlayer(position=(0.0, 1.5, 0.0))
        manager = WallManager.__new__(WallManager)
        manager.player = player
        manager.wall_meshes = {}
        manager.walls = [
            Wall(0.0, 0.0, 0.5, 0.0, 20.0, 2.0, 8.0, 30),
            Wall(1.0, 1.0, 0.5, 0.0, 20.0, 2.0, 8.0, 30),
            Wall(80.0, 80.0, 0.5, 0.0, 20.0, 2.0, 8.0, 30),
        ]

        removed = manager.clear_spawn_walls()

        self.assertEqual(len(removed), 2)
        self.assertEqual(len(manager.walls), 1)
        self.assertAlmostEqual(manager.walls[0].x, 80.0)

    def test_loaded_wall_list_is_capped_and_spawn_cluster_removed(self):
        from building import Wall, WallManager

        player = FakePlayer(position=(0.0, 1.5, 0.0))

        class FakeSerializer:
            def load_walls(self):
                return [
                    {"x": 0.0, "z": 0.0, "base_y": 0.5, "yaw": 0.0,
                     "width": 20.0, "thickness": 2.0, "height": 8.0,
                     "level": 30},
                    {"x": 100.0, "z": 100.0, "base_y": 0.5, "yaw": 0.0,
                     "width": 20.0, "thickness": 2.0, "height": 8.0,
                     "level": 30},
                    {"x": 200.0, "z": 200.0, "base_y": 0.5, "yaw": 0.0,
                     "width": 20.0, "thickness": 2.0, "height": 8.0,
                     "level": 30},
                    {"x": 300.0, "z": 300.0, "base_y": 0.5, "yaw": 0.0,
                     "width": 20.0, "thickness": 2.0, "height": 8.0,
                     "level": 30},
                ]

        manager = WallManager.__new__(WallManager)
        manager.player = player
        manager.serializer = FakeSerializer()
        manager.wall_meshes = {}
        manager.walls = []
        manager.max_walls = 3

        manager._load_walls()

        self.assertLessEqual(len(manager.walls), 3)
        self.assertNotIn(0.0, [wall.x for wall in manager.walls])
