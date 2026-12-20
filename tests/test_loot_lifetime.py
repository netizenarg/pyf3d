"""Headless tests for mob-drop lifetimes and beauty replacements."""

import math
import sys
import unittest
from pathlib import Path

import numpy

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bazuka import Bazuka  # noqa: E402
from beauty import (  # noqa: E402
    BeautyButterfly,
    BeautyDragonfly,
    BeautyFlower,
    BeautyMushroom,
    BEAUTY_TYPES,
    _build_butterfly_wing,
    _build_dragonfly_forewing,
    _build_dragonfly_hindwing,
    spawn_random_beauty,
)
from camera import get_height  # noqa: E402
from loot import Loot, LootManager  # noqa: E402


class FakePlayer:
    def __init__(self, position=(0.0, 0.0, 0.0)):
        self.position = position

    def pickup_weapon(self, weapon):
        self.picked_up = weapon
        return True


class FakeDrop(Loot):
    def __init__(self, position, paint=False, **kwargs):
        super().__init__(position, pickup_timer=0.0, **kwargs)
        self.paint = paint
        self.beauty_remains = paint
        self.picked_up = False

    def on_pickup(self, player):
        self.picked_up = True
        return True

    def draw(self, view, proj):
        pass


class LootLifetimeTests(unittest.TestCase):
    def test_default_loot_lifetime_is_180_seconds(self):
        drop = FakeDrop((0.0, 0.0, 0.0))
        self.assertEqual(drop.lifetime, 180.0)
        self.assertAlmostEqual(Loot.DEFAULT_LIFETIME, 180.0)

    def test_manager_sets_configured_lifetime_on_new_drops(self):
        manager = LootManager(lifetime=42.0)
        drop = FakeDrop((5.0, 0.0, 5.0))
        manager.add_loot(drop)
        self.assertEqual(drop.lifetime, 42.0)

    def test_custom_lifetime_is_not_overwritten(self):
        manager = LootManager(lifetime=42.0)
        drop = FakeDrop((5.0, 0.0, 5.0), lifetime=7.0)
        manager.add_loot(drop)
        self.assertEqual(drop.lifetime, 7.0)

    def test_timer_decreases_and_drop_enters_damaged_state(self):
        manager = LootManager(lifetime=180.0)
        drop = FakeDrop((50.0, 0.0, 50.0))
        manager.add_loot(drop)
        player = FakePlayer()

        manager.update(player, 100.0)
        self.assertAlmostEqual(drop.lifetime, 80.0)
        self.assertFalse(drop.damaged)

        # Inside the last 15 seconds the item shakes as a damage warning.
        manager.update(player, 66.0)
        self.assertAlmostEqual(drop.lifetime, 14.0)
        self.assertTrue(drop.damaged)
        self.assertGreater(abs(drop.shake_offset[0]) + abs(drop.shake_offset[2]),
                           0.0)

    def test_expired_drop_is_deleted(self):
        manager = LootManager(lifetime=2.0)
        drop = FakeDrop((50.0, 0.0, 50.0))
        manager.add_loot(drop)
        manager.update(FakePlayer(), 2.0)
        self.assertEqual(manager.loot_items, [])
        self.assertTrue(drop.is_expired())

    def test_expired_health_box_spawns_random_beauty_item_in_place(self):
        manager = LootManager(lifetime=2.0)
        drop = FakeDrop((7.0, 4.0, -3.0), paint=True)
        manager.add_loot(drop)

        manager.update(FakePlayer(), 2.0)

        self.assertEqual(len(manager.loot_items), 1)
        beauty = manager.loot_items[0]
        self.assertIsInstance(beauty, BEAUTY_TYPES)
        self.assertEqual(beauty.position[0], 7.0)
        self.assertEqual(beauty.position[2], -3.0)
        # Beauty items are permanent decorations and cannot be picked up.
        self.assertEqual(beauty.lifetime, -1.0)
        self.assertFalse(beauty.pickupable)
        self.assertFalse(beauty.on_pickup(FakePlayer()))

    def test_expired_weapon_drop_does_not_leave_beauty_item(self):
        manager = LootManager(lifetime=2.0)
        drop = FakeDrop((50.0, 0.0, 50.0), paint=False)
        manager.add_loot(drop)
        manager.update(FakePlayer(), 2.0)
        self.assertEqual(manager.loot_items, [])

    def test_successful_pickup_stops_timer_at_minus_one(self):
        manager = LootManager(lifetime=180.0)
        drop = FakeDrop((0.0, 0.0, 0.0))
        manager.add_loot(drop)
        player = FakePlayer()

        manager.update(player, 10.0)

        self.assertTrue(drop.picked_up)
        self.assertEqual(drop.lifetime, -1.0)
        self.assertEqual(manager.loot_items, [])

        # A stopped timer stays stopped even if the object is updated again.
        drop.update(1000.0)
        self.assertEqual(drop.lifetime, -1.0)
        self.assertFalse(drop.is_expired())

    def test_weapon_pickup_stops_timer(self):
        manager = LootManager(lifetime=180.0)
        weapon = Bazuka(position=(0.0, 0.0, 0.0))
        weapon.pickup_timer = 0.0
        manager.add_loot(weapon)
        player = FakePlayer()

        manager.update(player, 1.0)

        self.assertIs(player.picked_up, weapon)
        self.assertEqual(weapon.lifetime, -1.0)
        self.assertEqual(manager.loot_items, [])

    def test_unavailable_pickup_keeps_timer_running(self):
        class FullBagDrop(FakeDrop):
            def on_pickup(self, player):
                return False

        manager = LootManager(lifetime=180.0)
        drop = FullBagDrop((0.0, 0.0, 0.0))
        manager.add_loot(drop)
        manager.update(FakePlayer(), 10.0)
        self.assertAlmostEqual(drop.lifetime, 170.0)
        self.assertEqual(manager.loot_items, [drop])


class BeautyModelTests(unittest.TestCase):
    def test_four_extended_models_exist(self):
        self.assertEqual(len(BEAUTY_TYPES), 4)
        for beauty_class in (BeautyFlower, BeautyMushroom,
                             BeautyButterfly, BeautyDragonfly):
            self.assertTrue(issubclass(beauty_class, Loot))

    def test_random_beauty_uses_all_four_kinds(self):
        kinds = set()
        for _ in range(300):
            beauty = spawn_random_beauty((1.0, 2.0, 3.0))
            kinds.add(beauty.kind)
        self.assertEqual(kinds,
                         {'flower', 'mushroom', 'butterfly', 'dragonfly'})

    def test_flowers_and_mushrooms_spawn_on_surface_and_stay_static(self):
        for beauty_class in (BeautyFlower, BeautyMushroom):
            beauty = beauty_class((4.0, 9.0, -2.0))
            expected_y = get_height(4.0, -2.0)
            self.assertAlmostEqual(beauty.position[1], expected_y)
            position = beauty.position.copy()
            yaw = beauty.yaw
            for _ in range(20):
                beauty.update(0.1)
            numpy.testing.assert_allclose(beauty.position, position, atol=1e-9)
            self.assertEqual(beauty.yaw, yaw)
            self.assertEqual(beauty.bob_offset, 0.0)
            self.assertFalse(beauty.flying)

    def test_butterfly_and_dragonfly_circle_spawn_on_a_closed_loop(self):
        for beauty_class in (BeautyButterfly, BeautyDragonfly):
            beauty = beauty_class((1.0, 2.0, 3.0))
            home = beauty.home_position.copy()
            self.assertTrue(beauty.flying)

            # The crossing point of the infinity loop is the spawn point.
            beauty.flight_phase = 0.0
            beauty.bob_offset = 0.0
            beauty._place_on_path()
            self.assertAlmostEqual(beauty.position[0], home[0], places=6)
            self.assertAlmostEqual(beauty.position[2], home[2], places=6)

            # After a full loop the horizontal position repeats, proving the
            # path is closed instead of drifting or spinning in place.
            beauty.flight_phase = 0.73
            beauty._place_on_path()
            start_position = beauty.position.copy()
            beauty.update(2.0 * math.pi / beauty.PATH_SPEED)
            self.assertAlmostEqual(beauty.position[0], start_position[0],
                                   places=5)
            self.assertAlmostEqual(beauty.position[2], start_position[2],
                                   places=5)

            # Orientation follows the loop tangent rather than an independent
            # self-spin.
            phase = 0.73
            expected_yaw = math.atan2(
                beauty.PATH_AMPLITUDE_X * math.cos(phase),
                beauty.PATH_AMPLITUDE_Z * math.cos(2.0 * phase),
            )
            self.assertAlmostEqual(beauty.yaw, expected_yaw, places=5)

    def test_flying_insects_move_away_from_the_spawn_point_and_bob(self):
        for beauty_class in (BeautyButterfly, BeautyDragonfly):
            beauty = beauty_class((0.0, 2.0, 0.0))
            start = beauty.position.copy()
            beauty.update(0.5)
            self.assertGreater(numpy.linalg.norm(beauty.position - start), 0.05)

    def test_butterfly_and_dragonfly_wings_beat(self):
        for beauty_class in (BeautyButterfly, BeautyDragonfly):
            insect = beauty_class((0.0, 0.0, 0.0))
            angles = set()
            for _ in range(30):
                insect.update(0.02)
                angles.add(round(insect.wing_angle, 6))
            self.assertGreater(len(angles), 2)
            max_angle = (beauty_class.WING_REST_ANGLE
                         + beauty_class.WING_BEAT_AMPLITUDE)
            self.assertLessEqual(abs(insect.wing_angle), max_angle + 1e-9)

    def test_dragonfly_wings_flap_twice_as_fast_as_butterfly(self):
        self.assertAlmostEqual(BeautyDragonfly.WING_BEAT_SPEED,
                               2.0 * BeautyButterfly.WING_BEAT_SPEED)

    def test_insect_wings_are_horizontal_and_dragonfly_wings_are_oval(self):
        for builder in (_build_butterfly_wing(),
                        _build_dragonfly_forewing(),
                        _build_dragonfly_hindwing()):
            vertices = numpy.array(builder.vertices)
            y_spread = vertices[:, 1].max() - vertices[:, 1].min()
            self.assertLess(y_spread, 0.01,
                            "wings must lie parallel to the ground")

        forewing = numpy.array(_build_dragonfly_forewing().vertices)
        x_spread = forewing[:, 0].max() - forewing[:, 0].min()
        z_spread = forewing[:, 2].max() - forewing[:, 2].min()
        self.assertGreater(x_spread, 2.0 * z_spread,
                           "dragonfly wings must be long and oval")

    def test_dragonfly_wings_are_semi_transparent(self):
        self.assertLess(BeautyDragonfly.WING_ALPHA, 1.0)
        self.assertEqual(BeautyButterfly.WING_ALPHA, 1.0)


if __name__ == '__main__':
    unittest.main()
