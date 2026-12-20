"""Headless tests for the building system, elite loot and wall sizing."""

import math
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from building import (  # noqa: E402
    BUILDING_UNLOCK_LEVEL,
    Wall,
    WallManager,
    compute_wall_dimensions,
    building_skill_available,
)
from bazuka import Bazuka  # noqa: E402
from camera import get_height  # noqa: E402
from config import Config  # noqa: E402
from elite_loot import (  # noqa: E402
    BuildingWeapon,
    PowerWeapon,
    select_elite_loot_kind,
)
from health import HealthManager  # noqa: E402
from loot import LootManager  # noqa: E402
from mob_elite import Elite  # noqa: E402
from player import Player  # noqa: E402
from serializer import Serializer  # noqa: E402
from stones import StoneManager  # noqa: E402
from trees import TreeManager  # noqa: E402
from weapon import Weapon  # noqa: E402


class WallDimensionTests(unittest.TestCase):
    def test_level_30_matches_the_specification(self):
        # elite body: 2.6 wide, 2.0 thick, 3.4 tall
        width, thickness, height = compute_wall_dimensions(30, 2.6, 2.0, 3.4)
        self.assertAlmostEqual(width, 2.6 * 8.0)      # mob width * 8
        self.assertAlmostEqual(thickness, 2.0)         # mob thickness
        self.assertAlmostEqual(height, 3.4 * 2.0)      # mob height * 2

    def test_wall_grows_with_weapon_level(self):
        base = compute_wall_dimensions(30, 2.6, 2.0, 3.4)
        higher = compute_wall_dimensions(60, 2.6, 2.0, 3.4)
        for low, high in zip(base, higher):
            self.assertAlmostEqual(high, low * 2.0)

    def test_dimensions_are_clamped_for_sanity(self):
        width, thickness, height = compute_wall_dimensions(9999, 100.0, 100.0, 100.0)
        self.assertLessEqual(width, 120.0)
        self.assertLessEqual(thickness, 20.0)
        self.assertLessEqual(height, 60.0)


class WallCollisionTests(unittest.TestCase):
    def setUp(self):
        # 20 x 2 x 8 wall centred at the origin, thickness along Z.
        self.wall = Wall(0.0, 0.0, 0.0, 0.0, 20.0, 2.0, 8.0, level=30)

    def test_blocks_movement_through_the_slab(self):
        self.assertTrue(self.wall.collides_with_point((0.0, 4.0, 0.0), 0.5))
        self.assertTrue(self.wall.collides_with_point((0.0, 1.0, 0.9), 0.5))
        self.assertFalse(self.wall.collides_with_point((0.0, 1.0, 2.5), 0.5))
        self.assertFalse(self.wall.collides_with_point((11.5, 1.0, 0.0), 0.5))

    def test_blocks_jumping_over_it_only_above_the_top(self):
        self.assertFalse(self.wall.collides_with_point((0.0, 9.0, 0.0), 0.5))

    def test_resolve_pushes_the_point_out(self):
        resolved = self.wall.resolve_circle((0.0, 4.0, 0.0), 0.5)
        self.assertAlmostEqual(resolved[2], 1.5, places=5)
        self.assertFalse(self.wall.collides_with_point(resolved, 0.5))

    def test_rotated_wall_uses_its_local_axes(self):
        wall = Wall(0.0, 0.0, 0.0, 1.5707963267948966, 20.0, 2.0, 8.0)
        # With yaw=90 degrees the thickness runs along X and the width along Z.
        self.assertTrue(wall.collides_with_point((0.9, 4.0, 0.0), 0.5))
        self.assertFalse(wall.collides_with_point((2.5, 4.0, 0.0), 0.5))
        self.assertTrue(wall.collides_with_point((0.0, 4.0, 2.5), 0.5))

    def test_manager_resolves_all_walls(self):
        manager = WallManager.__new__(WallManager)   # no GL context needed
        manager.walls = [self.wall]
        self.assertTrue(manager.collides_with_point((0.0, 4.0, 0.0), 0.5))
        resolved = manager.resolve_collision((0.0, 4.0, 0.0), 0.5)
        self.assertFalse(manager.collides_with_point(resolved, 0.5))


class EliteAndDropTests(unittest.TestCase):
    def test_elite_level_is_at_least_30(self):
        self.assertGreaterEqual(Elite.MIN_LEVEL, 30)

    def test_elite_dimensions_are_positive(self):
        self.assertGreater(Elite.body_width, 0.0)
        self.assertGreater(Elite.body_thickness, 0.0)
        self.assertGreater(Elite.body_height, 0.0)

    def test_first_eligible_elite_guarantees_the_building_weapon(self):
        self.assertEqual(select_elite_loot_kind(30, False, False), 'builder')
        self.assertEqual(select_elite_loot_kind(45, False, False), 'builder')
        self.assertNotEqual(select_elite_loot_kind(29, False, False), 'builder')

    def test_no_duplicate_building_or_power_weapons(self):
        for _ in range(40):
            kind = select_elite_loot_kind(30, True, True)
            self.assertIn(kind, ('health', 'mana'))

    def test_building_weapon_remembers_the_mob(self):
        weapon = BuildingWeapon(level=30, source_width=2.6,
                                source_thickness=2.0, source_height=3.4)
        self.assertEqual(weapon.level, 30)
        self.assertEqual(weapon.source_width, 2.6)
        data = weapon.to_dict()
        restored = BuildingWeapon.from_dict(data)
        self.assertEqual(restored.level, 30)
        self.assertAlmostEqual(restored.source_height, 3.4)

    def test_power_weapon_level_roundtrip(self):
        weapon = PowerWeapon(level=42)
        restored = PowerWeapon.from_dict(weapon.to_dict())
        self.assertEqual(restored.level, 42)
        self.assertGreater(restored.damage, 55)


class BuildingSkillTests(unittest.TestCase):
    def _make_player(self, tmpdir):
        config = Config.defaults.copy()
        config['db_path'] = os.path.join(tmpdir, 'test.db')
        return Player(config, name='builder-test', height=1.5)

    def test_requires_both_level_30_and_the_elite_drop(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            player = self._make_player(tmpdir)
            self.assertFalse(player.building_skill)

            player.level = 29
            player.bag.add_weapon(BuildingWeapon(level=30))
            self.assertFalse(player.refresh_building_skill(notify=False))

            player.level = BUILDING_UNLOCK_LEVEL
            self.assertTrue(player.refresh_building_skill(notify=False))
            self.assertTrue(player.building_skill)
            self.assertEqual(player.building_level, 30)

    def test_without_the_weapon_the_skill_stays_locked(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            player = self._make_player(tmpdir)
            player.level = 30
            self.assertFalse(player.refresh_building_skill(notify=False))
            self.assertFalse(player.building_skill)

    def test_helper_function(self):
        self.assertFalse(building_skill_available(29, True, 30))
        self.assertTrue(building_skill_available(30, True, 30))
        self.assertFalse(building_skill_available(30, False, 30))

    def test_player_lands_on_wall_top_and_can_jump_from_it(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            player = self._make_player(tmpdir)
            x, z = 2.0, -3.0
            ground = get_height(x, z)
            wall = Wall(x, z, ground, 0.0, 20.8, 2.0, 6.8, 30,
                        direction=(0.4, -0.5, -0.7), impact_y=ground)
            manager = WallManager.__new__(WallManager)
            manager.walls = [wall]
            player.wall_manager = manager
            top = wall.top_height_at(x, z)
            self.assertIsNotNone(top)
            player.position = (x, top + player.height + 0.6, z)
            player.vertical_velocity = -3.0
            for _ in range(180):
                player.update_physics(1.0 / 60.0)
            self.assertTrue(player.grounded)
            self.assertAlmostEqual(
                player.position[1], top + player.height, delta=0.05)
            player.jump()
            for _ in range(180):
                player.update_physics(1.0 / 60.0)
            self.assertTrue(player.grounded)
            self.assertAlmostEqual(
                player.position[1], top + player.height, delta=0.05)

    def test_level_up_to_30_spawns_an_elite_when_the_drop_is_missing(self):
        class FakeMobManager:
            def __init__(self):
                self.spawned = 0

            def spawn_elite_near_player(self):
                self.spawned += 1

        with tempfile.TemporaryDirectory() as tmpdir:
            player = self._make_player(tmpdir)
            player.level = 29
            player.killed_mobs = 299
            mobs = FakeMobManager()
            player.set_mob_manager(mobs)
            player.add_kill()
            self.assertEqual(player.level, 30)
            self.assertEqual(mobs.spawned, 1)
            self.assertFalse(player.building_skill)

    def test_level_up_with_the_drop_unlocks_immediately(self):
        class FakeMobManager:
            def __init__(self):
                self.spawned = 0

            def spawn_elite_near_player(self):
                self.spawned += 1

        with tempfile.TemporaryDirectory() as tmpdir:
            player = self._make_player(tmpdir)
            player.level = 29
            player.killed_mobs = 299
            player.bag.add_weapon(BuildingWeapon(level=30))
            mobs = FakeMobManager()
            player.set_mob_manager(mobs)
            player.add_kill()
            self.assertEqual(player.level, 30)
            self.assertTrue(player.building_skill)
            self.assertEqual(mobs.spawned, 0)


class ConstructionToolAcquisitionTests(unittest.TestCase):
    def _player(self, tmpdir):
        config = Config.defaults.copy()
        config['db_path'] = os.path.join(tmpdir, 'test.db')
        config['play_sounds'] = False
        player = Player(config, name='tool-acquisition', height=1.5)
        player.level = 30
        return player

    def test_identical_hands_put_the_tool_in_the_right_hand(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            player = self._player(tmpdir)
            tool = BuildingWeapon(level=30)
            self.assertTrue(tool.on_pickup(player))
            self.assertEqual(player.weapon_left, 'rifle')
            self.assertEqual(player.weapon_right, 'builder')

    def test_strong_left_weak_right_replaces_the_weak_right_hand(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            player = self._player(tmpdir)
            gun = Weapon()
            bazuka = Bazuka()
            player.bag.add_weapon(gun)
            player.bag.add_weapon(bazuka)
            player.set_weapon(bazuka, 'left')   # stronger
            player.set_weapon(gun, 'right')     # weaker
            tool = BuildingWeapon(level=30)
            self.assertTrue(tool.on_pickup(player))
            self.assertEqual(player.weapon_left, 'bazuka')
            self.assertEqual(player.weapon_right, 'builder')

    def test_weak_left_strong_right_replaces_the_weak_left_hand(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            player = self._player(tmpdir)
            gun = Weapon()
            bazuka = Bazuka()
            player.bag.add_weapon(gun)
            player.bag.add_weapon(bazuka)
            player.set_weapon(gun, 'left')      # weaker
            player.set_weapon(bazuka, 'right')  # stronger
            tool = BuildingWeapon(level=30)
            self.assertTrue(tool.on_pickup(player))
            self.assertEqual(player.weapon_left, 'builder')
            self.assertEqual(player.weapon_right, 'bazuka')


class WallOrientationTests(unittest.TestCase):
    def _wall(self, direction, impact=(1.3, -2.1), **kwargs):
        impact_y = get_height(impact[0], impact[1])
        return Wall(
            impact[0], impact[1], impact_y, 0.0, 20.8, 2.0, 6.8, 30,
            direction=direction, impact_y=impact_y, **kwargs
        )

    def test_sides_stay_vertical_but_yaw_follows_the_shot(self):
        flight = numpy.array([0.35, -0.55, -0.75], dtype=float)
        flight /= numpy.linalg.norm(flight)
        horizontal = numpy.array([flight[0], 0.0, flight[2]], dtype=float)
        horizontal /= numpy.linalg.norm(horizontal)
        wall = self._wall(flight)
        # The slab normal is the horizontal shot direction; the projectile's
        # pitch must not lean the side surfaces.
        self.assertAlmostEqual(float(numpy.dot(wall.n, horizontal)), 1.0, places=6)
        self.assertAlmostEqual(float(wall.n[1]), 0.0, places=6)
        self.assertAlmostEqual(float(numpy.dot(wall.u, wall.n)), 0.0, places=6)
        self.assertAlmostEqual(float(numpy.dot(wall.u, horizontal)), 0.0, places=6)
        self.assertAlmostEqual(float(numpy.linalg.norm(wall.u)), 1.0, places=6)
        # Building-style vertical sides: v is exactly world up.
        self.assertAlmostEqual(float(wall.v[0]), 0.0, places=6)
        self.assertAlmostEqual(float(wall.v[1]), 1.0, places=6)
        self.assertAlmostEqual(float(wall.v[2]), 0.0, places=6)

    def test_yaw_matches_the_horizontal_flight_direction(self):
        for angle in (0.0, 0.7, math.pi / 2, -1.2):
            direction = (math.sin(angle), 0.0, math.cos(angle))
            wall = self._wall(direction, impact=(0.0, 0.0))
            self.assertAlmostEqual(wall.yaw, angle, places=5)
            self.assertAlmostEqual(float(wall.u[1]), 0.0, places=6)

    def test_bottom_centre_is_exactly_the_impact_point(self):
        impact_y = get_height(2.4, -1.7) + 0.07
        wall = Wall(2.4, -1.7, impact_y, 0.0, 20.8, 2.0, 6.8, 30,
                    direction=(0.3, -0.4, -0.5), impact_y=impact_y)
        bottom = wall.bottom_at(0.0)
        self.assertAlmostEqual(float(bottom[0]), 2.4, places=6)
        self.assertAlmostEqual(float(bottom[1]), impact_y, places=6)
        self.assertAlmostEqual(float(bottom[2]), -1.7, places=6)

    def test_bottom_follows_sloped_and_curved_terrain(self):
        wall = self._wall((0.3, -0.4, -0.5), impact=(0.0, 0.0))
        offset = wall.terrain_offset
        top_heights = []
        for fraction in numpy.linspace(-0.5, 0.5, 25):
            s = float(fraction) * wall.width
            bottom = wall.bottom_at(s)
            ground = get_height(float(bottom[0]), float(bottom[2]))
            self.assertAlmostEqual(float(bottom[1]), ground + offset, delta=0.01)
            top = wall.top_at(s)
            self.assertAlmostEqual(
                float(numpy.linalg.norm(top - bottom)), wall.height, delta=0.01)
            top_heights.append(float(top[1]) - ground)
        # The vertical height above the ground is constant everywhere.
        for value in top_heights:
            self.assertAlmostEqual(value, top_heights[0], delta=0.01)

    def test_tilted_wall_collision_uses_the_flight_basis(self):
        wall = self._wall((0.3, -0.4, -0.5), impact=(0.0, 0.0))
        anchor = numpy.array([wall.x, wall.base_y, wall.z], dtype=float)
        inside = anchor + wall.v * (wall.height * 0.5)
        self.assertTrue(wall.collides_with_point(inside, 0.5))
        resolved = wall.resolve_circle(inside, 0.5)
        self.assertFalse(wall.collides_with_point(resolved, 0.5))

    def test_serialization_roundtrip_keeps_flight_and_impact(self):
        flight = numpy.array([0.3, -0.4, -0.5], dtype=float)
        flight /= numpy.linalg.norm(flight)
        wall = self._wall(flight, impact=(2.0, 3.0))
        restored = Wall.from_dict(wall.to_dict())
        self.assertAlmostEqual(float(numpy.dot(restored.n, wall.n)), 1.0, places=5)
        self.assertAlmostEqual(restored.base_y, wall.base_y, places=2)
        self.assertTrue(numpy.allclose(restored.bottom_at(0.0),
                                       wall.bottom_at(0.0), atol=1e-2))

    def test_legacy_wall_records_still_load(self):
        legacy = {
            'x': 1.0, 'z': 2.0, 'base_y': 0.5, 'yaw': math.pi / 2,
            'width': 20.0, 'thickness': 2.0, 'height': 8.0, 'level': 30,
        }
        wall = Wall.from_dict(legacy)
        self.assertAlmostEqual(float(numpy.linalg.norm(wall.n)), 1.0, places=6)
        self.assertAlmostEqual(float(wall.n[1]), 0.0, places=6)
        self.assertAlmostEqual(float(wall.u[1]), 0.0, places=6)


class WallObstacleTests(unittest.TestCase):
    def _manager(self, *walls):
        manager = WallManager.__new__(WallManager)   # no GL context needed
        manager.walls = list(walls)
        manager.tree_manager = None
        manager.stone_manager = None
        manager.health_manager = None
        manager.loot_manager = None
        manager.mob_manager = None
        manager.remote_players_getter = None
        manager.player = None
        manager.wall_meshes = {}
        manager.destroy_damage = 50.0
        manager.crack_hits = 5
        return manager

    def test_rendered_mesh_matches_the_collision_box_when_rotated(self):
        wall = Wall(0.0, 0.0, 0.0, math.radians(60.0), 20.8, 2.0, 6.8, 30)
        matrix = wall.get_model_matrix()
        origin = matrix @ numpy.array([0.0, 0.0, 0.0, 1.0])
        x_edge = matrix @ numpy.array([0.5, 0.0, 0.0, 1.0])
        z_edge = matrix @ numpy.array([0.0, 0.0, 0.5, 1.0])
        # The rendered half-extents must equal the collision half-extents.
        self.assertAlmostEqual(
            float(numpy.linalg.norm(x_edge - origin)), wall.width / 2.0, places=4)
        self.assertAlmostEqual(
            float(numpy.linalg.norm(z_edge - origin)), wall.thickness / 2.0, places=4)
        # Every rendered footprint corner must be inside the collision footprint.
        for local_x in (-0.5, 0.5):
            for local_z in (-0.5, 0.5):
                point = matrix @ numpy.array([local_x, 0.0, local_z, 1.0])
                self.assertTrue(
                    wall.overlaps_footprint(point[0], point[2], margin=0.01))

    def test_swept_movement_cannot_tunnel_through_a_wall(self):
        wall = Wall(0.0, 0.0, 0.0, 0.0, 20.0, 2.0, 8.0, 30)
        manager = self._manager(wall)
        resolved = manager.resolve_movement(
            numpy.array([0.0, 2.0, 4.0]), numpy.array([0.0, 2.0, -4.0]), 0.5)
        self.assertGreaterEqual(resolved[2], 1.5 - 1e-6)
        self.assertFalse(wall.collides_with_point(resolved, 0.5))

    def test_swept_movement_slides_along_the_wall_face(self):
        wall = Wall(0.0, 0.0, 0.0, 0.0, 20.0, 2.0, 8.0, 30)
        manager = self._manager(wall)
        resolved = manager.resolve_movement(
            numpy.array([0.0, 2.0, 3.0]), numpy.array([2.0, 2.0, 0.5]), 0.5)
        self.assertGreater(resolved[0], 0.0)
        self.assertGreaterEqual(resolved[2], 1.5 - 1e-6)

    def test_projectiles_stop_at_the_wall(self):
        wall = Wall(0.0, 0.0, 0.0, 0.0, 20.0, 2.0, 8.0, 30)
        manager = self._manager(wall)
        self.assertTrue(manager.segment_blocked(
            (0.0, 2.0, 3.0), (0.0, 2.0, -3.0), 0.1))
        self.assertFalse(manager.segment_blocked(
            (30.0, 2.0, 3.0), (30.0, 2.0, -3.0), 0.1))

    def test_ejection_pushes_player_and_mobs_off_the_slab(self):
        class FakeMob:
            def __init__(self):
                self.position = numpy.array([0.0, 2.0, 0.2])
                self.collision_radius = 0.6
                self.ground_offset = 0.5

        class FakeMobManager:
            def __init__(self):
                self.active_mobs = {(0, 0): [FakeMob()]}
                self.pending_mobs = {
                    (1, 0): [{'pos_x': 0.0, 'pos_y': 2.0, 'pos_z': 0.3,
                              'npc_type': 'basic'}]
                }

        class FakePlayer:
            def __init__(self):
                self.position = (0.0, 2.0, 0.2)
                self.camera = None

        wall = Wall(0.0, 0.0, 0.0, 0.0, 20.0, 2.0, 8.0, 30)
        manager = self._manager(wall)
        manager.player = FakePlayer()
        manager.mob_manager = FakeMobManager()
        manager._eject_entities(wall)

        self.assertFalse(wall.collides_with_point(manager.player.position, 0.5))
        mob = manager.mob_manager.active_mobs[(0, 0)][0]
        self.assertFalse(wall.collides_with_point(mob.position, mob.collision_radius))
        pending = manager.mob_manager.pending_mobs[(1, 0)][0]
        self.assertFalse(wall.collides_with_point(
            (pending['pos_x'], pending['pos_y'], pending['pos_z']), 0.6))

    def test_wall_stays_at_the_impact_point_and_pushes_the_builder_out(self):
        class FakePlayer:
            def __init__(self):
                self.position = (0.0, 2.0, 0.0)
                self.camera = None

        manager = self._manager()
        manager.max_walls = 32
        manager.player = FakePlayer()
        wall = manager.add_wall(
            (0.0, 5.0, 0.0), (0.0, 0.0, 1.0), 30, 2.6, 2.0, 3.4)
        # The old implementation slid the slab away from the builder; the
        # wall must now appear exactly where the projectile landed.
        self.assertAlmostEqual(wall.x, 0.0)
        self.assertAlmostEqual(wall.z, 0.0)
        self.assertFalse(wall.collides_with_point(manager.player.position, 0.5))

    def test_wall_clears_stationary_objects_when_it_spawns(self):
        class Clearer:
            def __init__(self):
                self.called_with = []

            def remove_in_area(self, wall):
                self.called_with.append(wall)
                return 1

        manager = self._manager()
        manager.max_walls = 32
        manager.player = None
        clearers = {
            'tree_manager': Clearer(),
            'stone_manager': Clearer(),
            'health_manager': Clearer(),
            'loot_manager': Clearer(),
        }
        for name, clearer in clearers.items():
            setattr(manager, name, clearer)
        wall = manager.add_wall(
            (0.0, 5.0, 0.0), (0.0, 0.0, 1.0), 30, 2.6, 2.0, 3.4)
        for name, clearer in clearers.items():
            self.assertEqual(clearer.called_with, [wall], name)

    def test_wall_top_is_a_support_from_above_only(self):
        ground = get_height(0.0, 0.0)
        wall = Wall(0.0, 0.0, ground, 0.0, 20.8, 2.0, 6.8, 30,
                    direction=(0.0, -0.5, -0.8), impact_y=ground)
        manager = self._manager(wall)
        top = wall.top_height_at(0.0, 0.0)
        self.assertIsNotNone(top)
        self.assertAlmostEqual(
            manager.support_height_at(0.0, 0.0, top + 1.0), top, places=5)
        self.assertIsNone(manager.support_height_at(0.0, 0.0, top - 1.0))

    def test_body_cannot_enter_a_wall_until_the_feet_clear_its_top(self):
        ground = get_height(0.0, 0.0)
        wall = Wall(0.0, 0.0, ground, 0.0, 20.8, 2.0, 2.0, 30,
                    direction=(0.0, 0.0, 1.0), impact_y=ground)
        manager = self._manager(wall)
        player_height = 1.5
        radius = 0.5
        eye = ground + player_height
        resolved = manager.resolve_body_movement(
            numpy.array([0.0, eye, 3.0]), numpy.array([0.0, eye, -3.0]),
            radius, player_height)
        self.assertGreaterEqual(resolved[2], wall.thickness * 0.5 + radius - 1e-3)

        top = wall.top_height_at(0.0, 0.0)
        high_eye = top + player_height + 0.5
        resolved = manager.resolve_body_movement(
            numpy.array([0.0, high_eye, 3.0]), numpy.array([0.0, high_eye, -3.0]),
            radius, player_height)
        self.assertLess(resolved[2], 0.0)

    def test_five_weak_hits_crack_then_remove_the_wall(self):
        wall = Wall(0.0, 0.0, get_height(0.0, 0.0), 0.0,
                    20.0, 2.0, 8.0, 30, direction=(0.0, 0.0, 1.0))
        manager = self._manager(wall)
        point = numpy.array([0.0, wall.base_y + 2.0, 0.0])
        for expected in range(1, 5):
            result = manager.damage_wall(wall, point, 25.0)
            self.assertEqual(result, 'cracked')
            self.assertEqual(wall.hits, expected)
            self.assertEqual(len(wall.cracks), expected)
            self.assertIn(wall, manager.walls)
        result = manager.damage_wall(wall, point, 25.0)
        self.assertEqual(result, 'destroyed')
        self.assertNotIn(wall, manager.walls)

    def test_powerful_hit_removes_the_wall_in_one_shot(self):
        wall = Wall(0.0, 0.0, get_height(0.0, 0.0), 0.0,
                    20.0, 2.0, 8.0, 30, direction=(0.0, 0.0, 1.0))
        manager = self._manager(wall)
        point = numpy.array([0.0, wall.base_y + 2.0, 0.0])
        result = manager.damage_wall(wall, point, 55.0)
        self.assertEqual(result, 'destroyed')
        self.assertNotIn(wall, manager.walls)

    def test_combat_projectile_segment_hits_the_wall_where_it_crosses(self):
        ground = get_height(0.0, 0.0)
        wall = Wall(0.0, 0.0, ground, 0.0, 20.0, 2.0, 8.0, 30,
                    direction=(0.0, 0.0, 1.0))
        manager = self._manager(wall)
        hit = manager.projectile_wall_hit(
            (0.0, ground + 2.0, 3.0), (0.0, ground + 2.0, -3.0), 0.1)
        self.assertIsNotNone(hit)
        hit_wall, point = hit
        self.assertIs(hit_wall, wall)
        self.assertGreaterEqual(float(point[2]), wall.thickness * 0.5 - 0.1)

    def test_clear_objects_removes_trees_stones_and_drops(self):
        class FakeSerializer:
            def __init__(self):
                self.saved = []

            def save_chunk(self, portal_name, cx, cz, vertices, indices,
                           stones, trees):
                self.saved.append(((cx, cz), len(stones), len(trees)))

            def save_health(self, cx, cz, data):
                pass

        class FakeChunk:
            def __init__(self):
                self.vertices = numpy.zeros((0, 6), dtype=numpy.float32)
                self.indices = numpy.zeros((0,), dtype=numpy.uint32)
                self.portal = None
                self.trees = [
                    {'x': 0.0, 'z': 0.2, 'foliage_radius': 1.0},
                    {'x': 50.0, 'z': 50.0, 'foliage_radius': 1.0},
                ]
                self.stones = [{'x': 0.0, 'z': 0.2}, {'x': 50.0, 'z': 50.0}]

        class FakeChunkManager:
            def __init__(self):
                self.chunks = {(0, 0): FakeChunk()}
                self.serializer = FakeSerializer()

        chunk_manager = FakeChunkManager()
        tree_manager = TreeManager.__new__(TreeManager)
        tree_manager.chunk_manager = chunk_manager
        tree_manager.trees = {(0, 0): [
            type('Tree', (), {'base_x': 0.0, 'base_z': 0.2, 'foliage_radius': 1.0})(),
            type('Tree', (), {'base_x': 50.0, 'base_z': 50.0, 'foliage_radius': 1.0})(),
        ]}
        stone_manager = StoneManager.__new__(StoneManager)
        stone_manager.chunk_manager = chunk_manager
        stone_manager.stones = {(0, 0): [
            type('Stone', (), {'base_x': 0.0, 'base_z': 0.2,
                               'scale_x': 1.0, 'scale_z': 1.0})(),
            type('Stone', (), {'base_x': 50.0, 'base_z': 50.0,
                               'scale_x': 1.0, 'scale_z': 1.0})(),
        ]}

        loot_manager = LootManager()
        inside = type('Drop', (), {'position': numpy.array([0.0, 1.0, 0.2]),
                                   'size': 0.7})()
        outside = type('Drop', (), {'position': numpy.array([50.0, 1.0, 50.0]),
                                    'size': 0.7})()
        loot_manager.loot_items = [inside, outside]

        health_manager = HealthManager.__new__(HealthManager)
        health_manager.serializer = chunk_manager.serializer
        health_manager.active_items = {
            (0, 0): type('Health', (), {
                'position': numpy.array([0.0, 1.0, 0.2]),
                'size': 0.8,
                'get_world_position': lambda self: self.position})(),
        }
        health_manager.pending_items = {}

        wall = Wall(0.0, 0.0, 0.0, 0.0, 20.0, 2.0, 8.0, 30)
        manager = self._manager(wall)
        manager.tree_manager = tree_manager
        manager.stone_manager = stone_manager
        manager.loot_manager = loot_manager
        manager.health_manager = health_manager

        removed = manager._clear_objects(wall)
        self.assertEqual(removed, 4)   # one tree, one stone, one drop, one box
        self.assertEqual(len(tree_manager.trees[(0, 0)]), 1)
        self.assertEqual(len(stone_manager.stones[(0, 0)]), 1)
        self.assertEqual(len(chunk_manager.chunks[(0, 0)].trees), 1)
        self.assertEqual(len(chunk_manager.chunks[(0, 0)].stones), 1)
        self.assertEqual(loot_manager.loot_items, [outside])
        self.assertEqual(health_manager.active_items, {})
        self.assertIsNone(health_manager.pending_items[(0, 0)])


class WallPersistenceTests(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            serializer = Serializer(os.path.join(tmpdir, 'walls.db'))
            walls = [
                Wall(1.0, 2.0, 0.5, 0.3, 20.8, 2.0, 6.8, 30).to_dict(),
                Wall(-4.0, 8.0, 1.0, -1.2, 30.0, 3.0, 10.0, 45).to_dict(),
            ]
            serializer.save_walls(walls)
            loaded = serializer.load_walls()
            self.assertEqual(len(loaded), 2)
            self.assertEqual(loaded[0]['level'], 30)
            self.assertEqual(loaded[1]['level'], 45)


if __name__ == '__main__':
    unittest.main()
