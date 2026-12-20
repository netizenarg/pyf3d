"""Headless tests for the auto-play agent (no GLFW/OpenGL required).

Run from the repository root:

    python -m unittest discover -s tests -v
"""

import math
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from player_ai import (  # noqa: E402
    AimProfile,
    PlayerAI,
    _slew_angle,
    _wrap_angle,
    COMBAT,
    EXPLORE,
    HEAL,
    IDLE,
    LOOT,
)


# ---------------------------------------------------------------------------
# Minimal game doubles
# ---------------------------------------------------------------------------
class FakeWeapon:
    def __init__(self, name="rifle", rank=0, damage=5, cooldown=0.1,
                 ammo_speed=30.0, ammo_range=50.0, offset=(0.65, 1.5, 0.3)):
        self.name = name
        self.rank = rank
        self.damage = damage
        self.cooldown = cooldown
        self.ammo_speed = ammo_speed
        self.ammo_range = ammo_range
        self.offset = offset
        self.last_shot_time = 0.0


class FakeBag:
    def __init__(self, weapons):
        self.weapons = {weapon.name: weapon for weapon in weapons}
        self.default_weapon = weapons[0]


class FakePlayer:
    def __init__(self, weapons=None, position=(0.0, 1.5, 0.0), yaw=0.0, life=100):
        if weapons is None:
            weapons = [FakeWeapon()]
        self.position = tuple(position)
        self.yaw = yaw
        self.pitch = 0.0
        self.life = life
        self.life_max = 100
        self.height = 1.5
        self.grounded = True
        self.model = object()          # non-None -> set_weapon() path
        self.movement = {"w": False, "a": False, "s": False, "d": False}
        self.ai_move = None
        self.bag = FakeBag(weapons)
        self.weapon_left = "rifle"
        self.weapon_right = "rifle"
        self.shots = []

    @property
    def lweapon(self):
        return self.bag.weapons.get(self.weapon_left, self.bag.default_weapon)

    @property
    def rweapon(self):
        return self.bag.weapons.get(self.weapon_right, self.bag.default_weapon)

    def set_weapon(self, weapon, hand="right"):
        if hand == "right":
            self.weapon_right = weapon.name
        else:
            self.weapon_left = weapon.name

    def shoot(self, hand="right", origin=0, direction=0, current_time=0):
        weapon = self.rweapon if hand == "right" else self.lweapon
        if current_time - weapon.last_shot_time < weapon.cooldown:
            return None
        weapon.last_shot_time = current_time
        self.shots.append((hand, origin, direction, current_time))
        return object()

    def jump(self):
        self.grounded = False


class FakeCamera:
    def __init__(self, mode=0):
        self.mode = mode
        self.yaw = 0.0
        self.pitch = 0.0
        self.vector_updates = 0

    def update_vectors(self):
        self.vector_updates += 1


class FakeMob:
    def __init__(self, position, health=50, max_health=50, damage=10,
                 speed=2.0, collision_radius=0.6):
        self.position = list(position)
        self.health = health
        self.max_health = max_health
        self.damage = damage
        self.speed = speed
        self.collision_radius = collision_radius

    def is_alive(self):
        return self.health > 0


class FakeMobManager:
    def __init__(self, mobs=()):
        self.mobs = list(mobs)

    def get_nearby_mobs(self, center, radius):
        return list(self.mobs)


class FakePickup:
    def __init__(self, position, restore_value=10, collected=False):
        self.position = list(position)
        self.restore_value = restore_value
        self.collected = collected

    def get_world_position(self):
        return list(self.position)


class FakeHouseManager:
    def collides_with_point(self, point, player_radius=0.5):
        return True


class FakeHealthManager:
    def __init__(self):
        self.active_items = {}


class FakeLoot:
    def __init__(self, name, rank, position, pickup_timer=0.0):
        self.name = name
        self.rank = rank
        self.position = list(position)
        self.pickup_timer = pickup_timer
        self.active = True
        self.collected = False


class FakeLootManager:
    def __init__(self):
        self.loot_items = []


def make_ai(mobs=(), weapons=None, life=100, yaw=0.0, mode=0, terrain=None,
            house_manager=None):
    player = FakePlayer(weapons=weapons, life=life, yaw=yaw)
    camera = FakeCamera(mode=mode)
    mob_manager = FakeMobManager(mobs)
    health_manager = FakeHealthManager()
    loot_manager = FakeLootManager()
    ai = PlayerAI(player, camera, mob_manager, health_manager, loot_manager,
                  enabled=True, config={"ai_profile": "professional"},
                  terrain_func=terrain, house_manager=house_manager)
    return ai, player, camera, mob_manager, health_manager, loot_manager


def run(ai, frames=60, dt=1.0 / 60.0, start=0.0):
    now = start
    for _ in range(frames):
        now += dt
        ai.update(dt, now)
    return now


FLAT_TERRAIN = lambda x, z: 0.0  # noqa: E731


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class AimTests(unittest.TestCase):
    def test_agent_turns_to_target_tracks_and_fires(self):
        mob = FakeMob((0.0, 0.5, 10.0))
        ai, player, camera, *_ = make_ai(
            mobs=[mob], yaw=math.radians(100.0), terrain=FLAT_TERRAIN)

        run(ai, frames=180)

        self.assertEqual(ai.state, COMBAT)
        self.assertLess(abs(_wrap_angle(player.yaw)), math.radians(2.0),
                        "yaw should settle on the target")
        self.assertLess(player.pitch, 0.0,
                        "target is lower than the eye, so pitch should look down")
        self.assertGreater(len(player.shots), 0, "agent should have fired")
        self.assertGreater(ai._shots, 0)
        # The first-person camera must look exactly where the player looks.
        expected_camera_yaw = 90.0 - math.degrees(player.yaw)
        self.assertAlmostEqual(camera.yaw, expected_camera_yaw, places=6)
        self.assertAlmostEqual(camera.pitch, math.degrees(player.pitch), places=6)
        self.assertGreater(camera.vector_updates, 0)

    def test_large_turn_is_split_into_small_steps(self):
        mob = FakeMob((0.0, 0.5, 10.0))
        ai, player, camera, *_ = make_ai(
            mobs=[mob], yaw=math.radians(90.0), terrain=FLAT_TERRAIN)
        max_step = math.radians(ai.profile.max_yaw_step_deg)

        previous_yaw = player.yaw
        previous_camera_yaw = camera.yaw
        frames = 0
        now = 0.0
        # 20 FPS is slow enough that the per-second rate alone would turn
        # more than 5 degrees per frame; the per-frame cap must kick in.
        dt = 1.0 / 20.0
        while abs(_wrap_angle(player.yaw)) > math.radians(0.5) and frames < 120:
            now += dt
            ai.update(dt, now)
            step = abs(_wrap_angle(player.yaw - previous_yaw))
            camera_step = abs(_wrap_angle(
                math.radians(camera.yaw - previous_camera_yaw)))
            self.assertLessEqual(step, max_step + 1e-6)
            self.assertLessEqual(camera_step, max_step + 1e-6)
            self.assertGreater(step, 0.0, "the turn must be visible each frame")
            frames += 1
            previous_yaw = player.yaw
            previous_camera_yaw = camera.yaw

        self.assertLess(abs(_wrap_angle(player.yaw)), math.radians(0.5))
        self.assertGreaterEqual(frames, 18,
                                "a 90 degree turn must span many frames")

    def test_predictive_aim_leads_moving_target(self):
        mob = FakeMob((0.0, 0.5, 12.0), speed=3.0)
        ai, player, *_ = make_ai(mobs=[mob], terrain=FLAT_TERRAIN)
        now = run(ai, frames=90)

        target = ai._target
        self.assertIsNotNone(target)
        # Simulate the mob running along +X: velocity estimate and lead should
        # point ahead of the current position.
        old_x = mob.position[0]
        for _ in range(12):
            mob.position[0] += 3.0 * (1.0 / 60.0)
            now += 1.0 / 60.0
            ai.update(1.0 / 60.0, now)
        aim_x = ai._aim_point_for(target, player.rweapon)[0]
        self.assertGreater(aim_x, mob.position[0] + 0.05)
        self.assertGreater(aim_x, old_x)

    def test_no_fire_through_terrain(self):
        ridge = lambda x, z: 6.0 if 4.0 <= z <= 6.0 else 0.0  # noqa: E731
        mob = FakeMob((0.0, 0.5, 10.0))
        ai, player, *_ = make_ai(mobs=[mob], terrain=ridge)

        run(ai, frames=60)

        self.assertEqual(len(player.shots), 0, "shots must respect line of sight")
        self.assertIsNotNone(ai._target)
        self.assertFalse(ai._target.visible)

    def test_slew_is_frame_rate_independent(self):
        target = math.radians(120.0)
        current = 0.0
        for _ in range(60):
            current = _slew_angle(current, target, 1.0 / 60.0,
                                  math.radians(420.0), 0.06)
        fast = 0.0
        for _ in range(144):
            fast = _slew_angle(fast, target, 1.0 / 144.0,
                               math.radians(420.0), 0.06)
        self.assertLess(abs(current - fast), 0.01)

    def test_hit_tracking(self):
        mob = FakeMob((0.0, 0.5, 10.0))
        ai, player, *_ = make_ai(mobs=[mob], terrain=FLAT_TERRAIN)
        run(ai, frames=30)
        hits_before = ai._hits
        mob.health -= 25
        ai.update(1.0 / 60.0, 5.0)
        self.assertEqual(ai._hits, hits_before + 1)


class BehaviourTests(unittest.TestCase):
    def test_explores_when_no_targets(self):
        ai, player, *_ = make_ai(terrain=FLAT_TERRAIN)
        run(ai, frames=30)
        self.assertEqual(ai.state, EXPLORE)
        self.assertIsNotNone(player.ai_move)
        self.assertGreater(math.hypot(*player.ai_move), 0.1)

    def test_heals_when_critical(self):
        ai, player, _, _, health_manager, _ = make_ai(
            life=20, terrain=FLAT_TERRAIN)
        health_manager.active_items[(0, 0)] = FakePickup((3.0, 0.8, 0.0))
        mob = FakeMob((0.0, 0.5, 30.0))
        ai.mob_manager.mobs.append(mob)

        run(ai, frames=10)

        self.assertEqual(ai.state, HEAL)
        self.assertIsNotNone(player.ai_move)
        self.assertGreater(player.ai_move[0], 0.5)

    def test_switches_to_melee_threat_behind(self):
        far_mob = FakeMob((0.0, 0.5, 20.0))
        ai, player, *_ = make_ai(mobs=[far_mob], terrain=FLAT_TERRAIN)
        run(ai, frames=4)
        self.assertIs(ai._target.mob, far_mob)

        melee_mob = FakeMob((1.0, 0.5, -1.73))   # 2 units away, 150 degrees off
        ai.mob_manager.mobs.append(melee_mob)
        run(ai, frames=12)

        self.assertIs(ai._target.mob, melee_mob)

    def test_unreachable_pickup_is_blacklisted(self):
        ai, player, _, _, health_manager, _ = make_ai(
            life=20, terrain=FLAT_TERRAIN, house_manager=FakeHouseManager())
        health_manager.active_items[(0, 0)] = FakePickup((3.0, 0.8, 0.0))

        run(ai, frames=30)

        self.assertEqual(ai.state, EXPLORE)
        self.assertGreaterEqual(len(ai._blacklist), 1)

    def test_collects_weapon_upgrade_loot(self):
        ai, player, *_ = make_ai(
            weapons=[FakeWeapon("rifle"), FakeWeapon("gun", rank=1, damage=25,
                                                     cooldown=0.3, ammo_range=60.0)],
            terrain=FLAT_TERRAIN)
        ai.loot_manager.loot_items.append(FakeLoot("bazuka", 2, (2.0, 0.5, 0.0)))

        run(ai, frames=5)

        self.assertEqual(ai.state, LOOT)
        self.assertGreater(player.ai_move[0], 0.5)

    def test_equips_best_weapons_and_restores_on_disable(self):
        rifle = FakeWeapon("rifle")
        gun = FakeWeapon("gun", rank=1, damage=25, cooldown=0.3, ammo_range=60.0)
        bazuka = FakeWeapon("bazuka", rank=2, damage=50, cooldown=0.5,
                            ammo_range=80.0)
        ai, player, *_ = make_ai(weapons=[rifle, gun, bazuka],
                                 terrain=FLAT_TERRAIN)
        self.assertEqual(player.weapon_right, "bazuka")
        self.assertEqual(player.weapon_left, "gun")

        ai.set_enabled(False)
        self.assertEqual(player.weapon_right, "rifle")
        self.assertEqual(player.weapon_left, "rifle")

    def test_disable_releases_inputs(self):
        ai, player, *_ = make_ai(terrain=FLAT_TERRAIN)
        run(ai, frames=10)
        self.assertIsNotNone(player.ai_move)

        ai.set_enabled(False)
        self.assertEqual(ai.state, IDLE)
        self.assertIsNone(player.ai_move)
        self.assertFalse(any(player.movement.values()))
        self.assertEqual(player.pitch, 0.0)

    def test_set_profile_at_runtime(self):
        ai, *_ = make_ai(terrain=FLAT_TERRAIN)
        self.assertEqual(ai.profile.name, "professional")
        ai.set_profile("inhuman")
        self.assertEqual(ai.profile.name, "inhuman")
        self.assertEqual(ai.profile.aim_error_deg, 0.0)

    def test_profile_names(self):
        self.assertEqual(AimProfile.from_name("inhuman").aim_error_deg, 0.0)
        self.assertEqual(AimProfile.from_name("CASUAL").name, "casual")
        self.assertEqual(AimProfile.from_name("does-not-exist").name, "professional")
        self.assertEqual(AimProfile.from_name(None).name, "professional")


if __name__ == "__main__":
    unittest.main()
