"""Autonomous combat agent ("auto-play") for the local player.

The agent only *reads* game state and writes player input: yaw/pitch, the
world-space analog movement vector ``player.ai_move`` and weapon fire calls.
Rendering, physics and collision stay in the existing game code.

Aim pipeline
------------
1. Perception   - scan nearby mobs, score them and keep a locked target
                  (hysteresis + line-of-sight checks + unreachable blacklist).
2. Prediction   - estimate target velocity and lead it by projectile flight
                  time, using the actual muzzle position of each hand.
3. Control      - frame-rate independent, second order yaw/pitch slew with a
                  small human-like tracking error that decays while the target
                  is tracked.
4. Fire control - only shoot once the crosshair settled inside the angular
                  radius of the target and there is a clear line of sight.

Movement uses the analog vector the camera understands, which gives smooth
orbiting/kiting instead of the old binary W/A/S/D stepping.  The module has no
GUI/OpenGL dependency so it can be unit tested headless.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from logger import logging


# ---------------------------------------------------------------------------
# Tunables
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AimProfile:
    """Skill parameters of the agent.

    Rates are expressed in degrees per second, times in seconds, angles in
    degrees unless the name says otherwise.
    """

    name: str = "professional"
    reaction_time: float = 0.18      # delay before the first shot on a new target
    max_yaw_rate: float = 240.0      # hard angular speed limit (degrees/s)
    max_pitch_rate: float = 180.0
    max_yaw_step_deg: float = 5.0    # max turn per rendered frame (deg)
    max_pitch_step_deg: float = 5.0
    aim_tau: float = 0.06            # exponential smoothing time constant
    aim_error_deg: float = 0.45      # residual tracking wobble (peak)
    lead_factor: float = 0.9         # 1.0 = perfect projectile lead
    fire_cone_scale: float = 0.9     # fraction of the target angular radius
    min_fire_cone_deg: float = 0.25
    aim_pitch_limit: float = 80.0
    scan_interval: float = 0.12      # target re-scan period

    @classmethod
    def from_name(cls, name: str) -> "AimProfile":
        key = str(name or "professional").strip().lower()
        overrides = _PROFILES.get(key)
        if overrides is None:
            key = "professional"
            overrides = _PROFILES[key]
        return cls(name=key, **overrides)


_PROFILES = {
    "casual": dict(
        reaction_time=0.55,
        max_yaw_rate=120.0,
        max_pitch_rate=90.0,
        max_yaw_step_deg=3.0,
        max_pitch_step_deg=3.0,
        aim_tau=0.28,
        aim_error_deg=2.8,
        lead_factor=0.3,
        fire_cone_scale=0.6,
        min_fire_cone_deg=1.0,
    ),
    "assisted": dict(
        reaction_time=0.30,
        max_yaw_rate=180.0,
        max_pitch_rate=140.0,
        max_yaw_step_deg=4.0,
        max_pitch_step_deg=4.0,
        aim_tau=0.16,
        aim_error_deg=1.3,
        lead_factor=0.65,
        fire_cone_scale=0.75,
        min_fire_cone_deg=0.6,
    ),
    "professional": dict(),          # class defaults
    "inhuman": dict(
        reaction_time=0.05,
        max_yaw_rate=420.0,
        max_pitch_rate=320.0,
        max_yaw_step_deg=8.0,
        max_pitch_step_deg=8.0,
        aim_tau=0.03,
        aim_error_deg=0.0,
        lead_factor=1.0,
        fire_cone_scale=1.0,
        min_fire_cone_deg=0.0,
    ),
}


# Behaviour states (strings are also shown in the stats panel / debug log).
IDLE = "IDLE"
EXPLORE = "EXPLORE"
CHASE = "CHASE"
COMBAT = "COMBAT"
RETREAT = "RETREAT"
HEAL = "HEAL"
LOOT = "LOOT"
UNSTUCK = "UNSTUCK"

_TAU = 2.0 * math.pi

# Distances (world units) and thresholds.
ENGAGE_RANGE_DEFAULT = 45.0
SCAN_RANGE_DEFAULT = 60.0
HEALTH_SEARCH_DEFAULT = 40.0
LOOT_SEARCH_DEFAULT = 18.0
COMBAT_BAND = 16.0           # preferred fighting distance (from weapon range)
COMBAT_BAND_MIN = 6.0
COMBAT_BAND_MAX = 22.0
MELEE_DANGER_DISTANCE = 4.5
CLOSE_COMBAT_DISTANCE = 6.0
AIM_EYE_OFFSET = 0.0          # aim ray and first-person shots share one origin
LOS_STEP = 1.0
LOS_MIN_STEPS = 2
LOS_MAX_STEPS = 48
TERRAIN_CLEARANCE = 0.1
LEAD_LIMIT = 2.5
PROBE_DISTANCE = 1.6
STEEP_SLOPE = 1.1
BLACKLIST_SECONDS = 8.0
NO_PROGRESS_SECONDS = 8.0

_SCAN_OFFSETS = (0, 25, -25, 55, -55, 90, -90, 130, -130, 180)


def _clamp(value: float, low: float, high: float) -> float:
    if value < low:
        return low
    if value > high:
        return high
    return value


def _wrap_angle(angle: float) -> float:
    """Wrap an angle to the [-pi, pi] interval."""
    return (angle + math.pi) % _TAU - math.pi


def _rotate2d(vector, degrees):
    """Rotate a 2D (x, z) vector by ``degrees`` around the origin."""
    radians = math.radians(degrees)
    c = math.cos(radians)
    s = math.sin(radians)
    x, z = vector
    return (x * c - z * s, x * s + z * c)


def _slew_angle(current: float, target: float, dt: float, max_rate: float,
                tau: float, max_step: float | None = None) -> float:
    """Exponentially approach ``target`` with an angular speed limit.

    ``tau`` is the time constant: after ``tau`` seconds ~63% of the remaining
    error is consumed.  Frame-rate independent and never overshoots.  When
    ``max_step`` is given, no single update may turn further than that, so
    large target switches are spread over multiple rendered frames even on
    slow hardware.
    """
    delta = _wrap_angle(target - current)
    if abs(delta) < 1e-4:
        return target
    alpha = 1.0 - math.exp(-dt / max(tau, 1e-4))
    step = delta * alpha
    limit = max_rate * dt
    if max_step is not None and max_step > 0.0:
        limit = min(limit, max_step)
    if step > limit:
        step = limit
    elif step < -limit:
        step = -limit
    return current + step


class _TrackedTarget:
    """Per-target memory used for prediction and stuck detection."""

    __slots__ = (
        "mob", "acquired_at", "last_seen", "last_position", "velocity",
        "last_health", "progress_at", "closest_distance",
        "distance", "visible", "los_checked_at",
    )

    def __init__(self, mob, now: float):
        position = mob.position
        self.mob = mob
        self.acquired_at = now
        self.last_seen = now
        self.last_position = (float(position[0]), float(position[1]), float(position[2]))
        self.velocity = (0.0, 0.0, 0.0)
        self.last_health = float(getattr(mob, "health", 1.0))
        self.progress_at = now
        self.closest_distance = float("inf")
        self.distance = 0.0
        self.visible = False
        self.los_checked_at = now - 999.0


class PlayerAI:
    """Perception + aim + movement controller for the local player."""

    def __init__(self, player, camera, mob_manager, health_manager, loot_manager,
                 weapon=None, enabled=False, house_manager=None, config=None,
                 terrain_func=None, wall_manager=None):
        self.player = player
        self.camera = camera
        self.mob_manager = mob_manager
        self.health_manager = health_manager
        self.loot_manager = loot_manager
        self.weapon = weapon
        self.house_manager = house_manager
        self.wall_manager = wall_manager
        self._terrain_func = terrain_func
        self._config = config or {}

        self.profile = AimProfile.from_name(self._config.get("ai_profile", "professional"))
        self.scan_range = float(self._config.get("ai_scan_range", SCAN_RANGE_DEFAULT))
        self.engage_range = float(self._config.get("ai_engage_range", ENGAGE_RANGE_DEFAULT))
        self.health_search_range = float(
            self._config.get("ai_health_range", HEALTH_SEARCH_DEFAULT))
        self.loot_search_range = float(
            self._config.get("ai_loot_range", LOOT_SEARCH_DEFAULT))
        self.heal_threshold = float(self._config.get("ai_heal_threshold", 0.70))
        self.critical_threshold = float(self._config.get("ai_critical_threshold", 0.35))

        self.enabled = False
        self.state = IDLE
        self._now = 0.0
        self._phase = random.uniform(0.0, _TAU)

        # Perception / decision state.
        self._target = None
        self._health_target = None
        self._loot_target = None
        self._blacklist = {}
        self._scan_timer = 0.0

        # Aim state.
        self._aim_position = None
        self._aim_at_target = False
        self._aim_error = math.pi
        self._retreating = False

        # Movement state.
        self._move_dir = (0.0, 0.0)
        self._move_mag = 0.0
        self._strafe_sign = 1.0
        self._strafe_timer = 0.0
        self._wander_heading = float(getattr(player, "yaw", 0.0))
        self._wander_timer = 0.0

        # Stuck detection.
        self._stuck_timer = 0.0
        self._stuck_pos = None
        self._stuck_strikes = 0
        self._unstick_until = -1.0
        self._unstick_dir = (0.0, 0.0)

        # Weapon handling / statistics.
        self._ammo_list = None
        self._original_hands = None
        self._equipped_signature = None
        self._shots = 0
        self._hits = 0
        self._debug_timer = 0.0

        self._reset_controllers()
        if enabled:
            self.set_enabled(True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_ammo_list(self, ammo_list):
        """Register the list new projectiles must be appended to."""
        self._ammo_list = ammo_list

    def toggle(self) -> bool:
        self.set_enabled(not self.enabled)
        return self.enabled

    def set_enabled(self, enabled):
        enabled = bool(enabled)
        if enabled and self.enabled:
            self._equip_best_weapons(force=True)
            return
        if enabled == self.enabled:
            return

        self.enabled = enabled
        if enabled:
            self._original_hands = (
                self._name_of_hand("left"),
                self._name_of_hand("right"),
            )
            self._reset_controllers()
            self._equip_best_weapons(force=True)
            self._transition(IDLE, force=True)
            logging.info("Auto-play enabled (profile=%s)", self.profile.name)
        else:
            self._release_controls()
            self._restore_hands()
            self._transition(IDLE)
            logging.info("Auto-play disabled")

    def set_profile(self, name):
        """Switch the aim skill preset at runtime."""
        profile = AimProfile.from_name(name)
        if profile == self.profile:
            return
        self.profile = profile
        self._aim_error = math.pi
        logging.info("Auto-play profile set to %s", profile.name)

    def status_line(self) -> str:
        """Short human readable state used by the stats panel."""
        if not self.enabled:
            return ""
        target = self._target
        if target is None:
            return self.state
        return f"{self.state} {target.distance:.0f}m {math.degrees(self._aim_error):.1f}d"

    # ------------------------------------------------------------------
    # Main update
    # ------------------------------------------------------------------
    def update(self, dt, current_time):
        if not self.enabled:
            return

        # Clamp dt so a stalled frame cannot make the controllers jump.
        dt = _clamp(float(dt), 1e-4, 0.1)
        self._now = float(current_time)

        self._perceive(dt, self._now)
        self._think(dt, self._now)
        self._aim(dt)
        self._apply_move()
        self._fire(self._now)
        self._update_stuck(dt, self._now)
        self._debug(dt)

    # ------------------------------------------------------------------
    # Perception
    # ------------------------------------------------------------------
    def _perceive(self, dt, now):
        target = self._target
        if target is not None:
            if not target.mob.is_alive():
                self._drop_target("target killed")
                target = None
            else:
                self._track_target(target, now)
                if target.distance > self.engage_range * 1.25:
                    self._drop_target("target escaped")
                    target = None

        self._scan_timer -= dt
        if self._scan_timer <= 0.0:
            self._scan_timer = self.profile.scan_interval
            self._equip_best_weapons()
            self._acquire_target(now)
            self._find_health_candidate(now)
            self._find_loot_candidate(now)
            self._prune_blacklist(now)

        target = self._target
        if target is not None:
            self._update_visibility(target, now)
            self._track_hit(target, now)
            self._check_progress(target, now)

    def _track_target(self, target, now):
        mob = target.mob
        position = mob.position
        x, y, z = float(position[0]), float(position[1]), float(position[2])
        elapsed = now - target.last_seen
        if elapsed > 1e-4:
            vx = (x - target.last_position[0]) / elapsed
            vy = (y - target.last_position[1]) / elapsed
            vz = (z - target.last_position[2]) / elapsed
            speed = math.sqrt(vx * vx + vy * vy + vz * vz)
            max_speed = max(2.0, float(getattr(mob, "speed", 2.0)) * 2.5)
            if speed > max_speed:
                scale = max_speed / speed
                vx *= scale
                vy *= scale
                vz *= scale
            # Exponential smoothing keeps the lead stable when the position
            # jitters (collision resolution pushes mobs around every frame).
            alpha = 0.35
            target.velocity = (
                target.velocity[0] * (1.0 - alpha) + vx * alpha,
                target.velocity[1] * (1.0 - alpha) + vy * alpha,
                target.velocity[2] * (1.0 - alpha) + vz * alpha,
            )
        target.last_position = (x, y, z)
        target.last_seen = now
        target.distance = self._distance_to((x, y, z))
        if target.distance < target.closest_distance - 0.5:
            target.closest_distance = target.distance
            target.progress_at = now

    def _scan_mobs(self):
        getter = getattr(self.mob_manager, "get_nearby_mobs", None)
        if callable(getter):
            try:
                return getter(self.player.position, self.scan_range)
            except AttributeError:
                pass   # spatial grid not built yet (first frame)
        active = getattr(self.mob_manager, "active_mobs", {})
        return [mob for mobs in active.values() for mob in mobs]

    def _acquire_target(self, now):
        enemies = self._scan_mobs()
        current = self._target.mob if self._target is not None else None

        scored = []
        for mob in enemies:
            if not mob.is_alive():
                continue
            if mob is not current and self._is_blacklisted(mob, now):
                continue
            distance = self._distance_to(mob.position)
            if distance > self.engage_range:
                continue
            angle = self._angle_to(mob.position)
            # Peripheral awareness widens for close threats: a mob may flank.
            angle_limit = math.radians(170.0) if distance < 8.0 else math.radians(120.0)
            if angle > angle_limit:
                continue
            score = self._target_score(mob, distance, angle)
            scored.append((score, mob, distance))

        if not scored:
            if self._target is not None:
                self._drop_target("no targets")
            return

        scored.sort(key=lambda item: item[0], reverse=True)

        # Line-of-sight is comparatively expensive: only test the best few.
        best_mob = scored[0][1]
        best_score = scored[0][0]
        visible_score = None
        for score, mob, _distance in scored[:5]:
            if not self._has_line_of_sight(self._body_point(mob.position)):
                continue
            if visible_score is None or score > visible_score:
                visible_score = score
                best_mob = mob
        if visible_score is not None:
            best_score = visible_score

        # A mob already in melee range is more urgent than the current target.
        if current is not None:
            target = self._target
            danger = next((mob for _, mob, dist in scored
                           if mob is not current and dist < MELEE_DANGER_DISTANCE), None)
            if danger is not None and (target is None
                                       or target.distance > MELEE_DANGER_DISTANCE):
                best_mob = danger
                best_score = next(
                    (score for score, mob, _ in scored if mob is danger), best_score)

        # Keep the current target unless the challenger is clearly better.
        if current is not None and current.is_alive() and best_mob is not current:
            target = self._target
            challenger_distance = next(
                (distance for _, mob, distance in scored if mob is best_mob), None)
            in_melee = (challenger_distance is not None
                        and challenger_distance < MELEE_DANGER_DISTANCE)
            if not in_melee:
                if (target is not None and target.distance < CLOSE_COMBAT_DISTANCE
                        and target.visible):
                    return
                current_score = next(
                    (score for score, mob, _ in scored if mob is current), None)
                if current_score is not None and best_score < current_score + 0.6:
                    return

        if self._target is not None and self._target.mob is best_mob:
            return

        self._target = _TrackedTarget(best_mob, now)
        self._target.distance = self._distance_to(best_mob.position)
        self._aim_error = math.pi
        logging.debug("AI: acquired target at %.1f units", self._target.distance)

    def _target_score(self, mob, distance, angle):
        distance_score = 1.0 - distance / max(1.0, self.engage_range)
        angle_score = 1.0 - angle / math.pi
        threat = min(1.0, float(getattr(mob, "damage", 10.0)) / 25.0)
        max_health = max(1.0, float(getattr(mob, "max_health", 1.0)))
        low_health = 1.0 - float(getattr(mob, "health", max_health)) / max_health
        proximity = 1.0 - min(1.0, distance / 10.0)
        return (2.0 * angle_score + 1.8 * distance_score + 0.6 * threat
                + 0.6 * low_health + 0.8 * proximity)

    def _update_visibility(self, target, now):
        if now - target.los_checked_at < self.profile.scan_interval:
            return
        target.los_checked_at = now
        point = self._aim_point_for(target, self._primary_weapon())
        target.visible = self._has_line_of_sight(point)

    def _track_hit(self, target, now):
        health = float(getattr(target.mob, "health", 0.0))
        if health < target.last_health - 0.01:
            self._hits += 1
            target.progress_at = now
        target.last_health = health

    def _check_progress(self, target, now):
        if target.distance <= 3.0:
            return
        if now - target.progress_at <= NO_PROGRESS_SECONDS:
            return
        self._blacklist_object(target.mob, now)
        self._drop_target("unreachable")

    def _drop_target(self, reason=""):
        if self._target is not None and reason:
            logging.debug("AI: dropping target (%s)", reason)
        self._target = None
        self._aim_position = None
        self._aim_at_target = False

    def _blacklist_object(self, obj, now):
        self._blacklist[id(obj)] = now + BLACKLIST_SECONDS

    def _is_blacklisted(self, mob, now):
        until = self._blacklist.get(id(mob))
        if until is None:
            return False
        if until <= now:
            self._blacklist.pop(id(mob), None)
            return False
        return True

    def _prune_blacklist(self, now):
        stale = [key for key, until in self._blacklist.items() if until <= now]
        for key in stale:
            del self._blacklist[key]

    # ------------------------------------------------------------------
    # Decision making
    # ------------------------------------------------------------------
    def _think(self, dt, now):
        self._aim_position = None
        self._aim_at_target = False
        self._retreating = False
        # The current destination (world XZ) lets world collision steer the
        # hero through a hut doorway instead of walking into its wall.
        if hasattr(self.player, "ai_goal"):
            self.player.ai_goal = None

        if self._target_gone(self._health_target):
            self._health_target = None
        if self._target_gone(self._loot_target):
            self._loot_target = None

        if now < self._unstick_until:
            self._transition(UNSTUCK)
            self._set_move(self._unstick_dir, 1.0)
            self._aim_at_current_target()
            return

        ratio = self._health_ratio()
        target = self._target
        threat_distance = target.distance if target is not None else None
        has_health = self._health_target is not None

        # Survival first: grab a pickup when badly hurt, or when nothing is
        # close enough to punish the detour.
        if has_health and ratio < self.heal_threshold:
            if (ratio < self.critical_threshold
                    or threat_distance is None
                    or threat_distance > 8.0):
                self._transition(HEAL)
                if not self._service_pickup(self._health_target, now,
                                            arrive=0.55, collect_radius=1.0):
                    if target is not None and target.visible and target.distance < 14.0:
                        self._aim_at_current_target()
                    return
                self._health_target = None
                has_health = False

        if target is not None:
            self._combat(dt, now, ratio)
            return

        if has_health:
            self._transition(HEAL)
            if not self._service_pickup(self._health_target, now,
                                        arrive=0.55, collect_radius=1.0):
                return
            self._health_target = None

        if self._loot_target is not None:
            self._transition(LOOT)
            if not self._service_pickup(self._loot_target, now,
                                        arrive=0.7, collect_radius=1.0, speed=0.9):
                return
            self._loot_target = None

        self._transition(EXPLORE)
        self._explore(dt)

    def _combat(self, dt, now, health_ratio):
        target = self._target
        mob = target.mob
        if hasattr(self.player, "ai_goal"):
            self.player.ai_goal = (float(mob.position[0]),
                                   float(mob.position[2]))
        weapon = self._primary_weapon()
        distance = target.distance

        self._aim_at_current_target()

        preferred = self._preferred_range(weapon)
        band_low = max(3.0, preferred - 3.0)
        band_high = preferred + 4.0

        if health_ratio < self.critical_threshold:
            self._retreating = True
            self._transition(RETREAT)
        else:
            self._transition(CHASE if distance > preferred + 8.0 else COMBAT)

        radial = 0.0
        if distance > band_high:
            radial = 1.0
        elif distance < band_low:
            radial = -1.0
        if self._retreating or distance < MELEE_DANGER_DISTANCE:
            radial = -1.0

        position = self.player.position
        if distance > 0.01:
            toward_x = (float(mob.position[0]) - float(position[0])) / distance
            toward_z = (float(mob.position[2]) - float(position[2])) / distance
        else:
            toward_x = math.sin(self.player.yaw)
            toward_z = math.cos(self.player.yaw)
        side_x, side_z = -toward_z, toward_x

        self._strafe_timer -= dt
        if self._strafe_timer <= 0.0:
            self._strafe_timer = random.uniform(1.4, 3.2)
            self._strafe_sign = -self._strafe_sign
        strafe = 0.55 * self._strafe_sign
        if self._retreating:
            strafe *= 0.7

        move_x = toward_x * radial * 0.8 + side_x * strafe
        move_z = toward_z * radial * 0.8 + side_z * strafe
        if math.hypot(move_x, move_z) < 1e-3:
            move_x, move_z = side_x, side_z

        if distance > band_high:
            speed = 1.0
        elif self._retreating:
            speed = 1.0
        else:
            speed = 0.8
        self._set_move(self._avoid((move_x, move_z)), speed)

    def _explore(self, dt):
        self._wander_timer -= dt
        if self._wander_timer <= 0.0:
            self._wander_timer = random.uniform(3.0, 6.0)
            delta = random.uniform(-80.0, 80.0)
            self._wander_heading = _wrap_angle(self._wander_heading + math.radians(delta))
        heading = (math.sin(self._wander_heading), math.cos(self._wander_heading))
        if hasattr(self.player, "ai_goal"):
            self.player.ai_goal = (
                float(self.player.position[0]) + heading[0] * 8.0,
                float(self.player.position[2]) + heading[1] * 8.0,
            )
        steer = self._avoid(heading)
        if math.hypot(*steer) < 1e-4:
            self._wander_timer = 0.0
            self._set_move((0.0, 0.0), 0.0)
        else:
            self._set_move(steer, 0.8)

    # ------------------------------------------------------------------
    # Threat / loot selection
    # ------------------------------------------------------------------
    def _find_health_candidate(self, now):
        self._health_target = None
        if self._health_ratio() >= self.heal_threshold:
            return

        best_score = 0.0
        best = None
        health_items = getattr(self.health_manager, "active_items", {})
        for item in list(health_items.values()):
            if getattr(item, "collected", False) or self._is_blacklisted(item, now):
                continue
            position = self._item_position(item)
            if position is None:
                continue
            distance = self._distance_to(position)
            if distance > self.health_search_range:
                continue
            restore = max(1.0, float(getattr(item, "restore_value", 10.0)))
            score = restore * 10.0 / (3.0 + distance)
            if score > best_score:
                best_score = score
                best = (position, item, distance)

        # Big health pickups are dropped as loot, not managed by HealthManager.
        for item in list(getattr(self.loot_manager, "loot_items", ())):
            if getattr(item, "collected", False) or self._is_blacklisted(item, now):
                continue
            if getattr(item, "loot_kind", "") == "mana":
                continue
            if not hasattr(item, "restore_value") or float(getattr(item, "restore_value", 0)) <= 0:
                continue
            position = self._item_position(item)
            if position is None:
                continue
            distance = self._distance_to(position)
            if distance > self.health_search_range:
                continue
            restore = max(1.0, float(getattr(item, "restore_value", 25.0)))
            score = 1.4 * restore * 10.0 / (3.0 + distance)
            if score > best_score:
                best_score = score
                best = (position, item, distance)

        self._health_target = best

    def _find_loot_candidate(self, now):
        self._loot_target = None
        bag = getattr(self.player, "bag", None)
        bag_weapons = getattr(bag, "weapons", {}) if bag is not None else {}
        worst_rank = min(self._hand_rank("left"), self._hand_rank("right"))

        best_score = 0.0
        best = None
        for item in list(getattr(self.loot_manager, "loot_items", ())):
            if getattr(item, "collected", False) or not getattr(item, "active", True):
                continue
            if self._is_blacklisted(item, now):
                continue
            name = getattr(item, "name", None)
            if name not in ("gun", "bazuka", "power"):
                continue
            if getattr(item, "support_only", False):
                continue
            if name in bag_weapons:          # duplicate, cannot be picked up
                continue
            if float(getattr(item, "pickup_timer", 0.0)) > 0.0:
                continue
            rank = float(getattr(item, "rank", 0.0))
            if rank <= worst_rank:
                continue
            distance = self._distance_to(item.position)
            if distance > self.loot_search_range:
                continue
            score = rank * 10.0 / (3.0 + distance)
            if score > best_score:
                best_score = score
                best = (self._item_position(item), item, distance)

        self._loot_target = best

    @staticmethod
    def _target_gone(target):
        if target is None:
            return True
        item = target[1]
        if getattr(item, "collected", False):
            return True
        if hasattr(item, "active") and not item.active:
            return True
        return False

    @staticmethod
    def _item_position(item):
        getter = getattr(item, "get_world_position", None)
        if callable(getter):
            try:
                position = getter()
            except Exception:
                position = None
            if position is not None:
                return (float(position[0]), float(position[1]), float(position[2]))
        position = getattr(item, "position", None)
        if position is None:
            return None
        return (float(position[0]), float(position[1]), float(position[2]))

    # ------------------------------------------------------------------
    # Aiming
    # ------------------------------------------------------------------
    def _aim_at_current_target(self):
        if self._target is None:
            return
        self._aim_position = self._aim_point_for(self._target, self._primary_weapon())
        self._aim_at_target = True

    def _aim(self, dt):
        player = self.player
        target_yaw = None
        target_pitch = 0.0

        if self._aim_position is not None:
            dx = self._aim_position[0] - float(player.position[0])
            dz = self._aim_position[2] - float(player.position[2])
            dy = self._aim_position[1] - (float(player.position[1]) + AIM_EYE_OFFSET)
            horizontal = math.hypot(dx, dz)
            if horizontal < 1e-4 and abs(dy) < 1e-4:
                return
            target_yaw = math.atan2(dx, dz)
            target_pitch = math.atan2(dy, max(horizontal, 1e-4))
            yaw_noise, pitch_noise = self._aim_noise()
            target_yaw += yaw_noise
            target_pitch += pitch_noise
        elif self._move_mag > 0.05:
            # While walking, look where we are going.
            target_yaw = math.atan2(self._move_dir[0], self._move_dir[1])
            target_pitch = 0.0

        if target_yaw is None:
            return

        pitch_limit = math.radians(self.profile.aim_pitch_limit)
        target_pitch = _clamp(target_pitch, -pitch_limit, pitch_limit)

        old_yaw = float(getattr(player, "yaw", 0.0))
        old_pitch = float(getattr(player, "pitch", 0.0))
        player.yaw = _wrap_angle(_slew_angle(
            old_yaw, target_yaw, dt,
            math.radians(self.profile.max_yaw_rate), self.profile.aim_tau,
            math.radians(self.profile.max_yaw_step_deg)))
        player.pitch = _clamp(_slew_angle(
            old_pitch, target_pitch, dt,
            math.radians(self.profile.max_pitch_rate), self.profile.aim_tau,
            math.radians(self.profile.max_pitch_step_deg)),
            -pitch_limit, pitch_limit)

        self._aim_error = max(
            abs(_wrap_angle(target_yaw - float(player.yaw))),
            abs(target_pitch - float(player.pitch)),
        )

        # First person camera follows the aim exactly.  The camera yaw axis is
        # rotated 90 degrees relative to the player model axis.
        if getattr(self.camera, "mode", 0) == 0:
            self.camera.yaw = math.degrees(math.pi / 2.0 - float(player.yaw))
            self.camera.pitch = math.degrees(float(player.pitch))
            update_vectors = getattr(self.camera, "update_vectors", None)
            if callable(update_vectors):
                update_vectors()

    def _aim_noise(self):
        amplitude = math.radians(self.profile.aim_error_deg)
        target = self._target
        if amplitude <= 0.0 or target is None:
            return 0.0, 0.0
        # Freshly acquired targets are tracked worse than settled ones.
        settle = _clamp((self._now - target.acquired_at) / 0.9, 0.0, 1.0)
        amplitude *= 1.5 - 0.5 * settle
        t = self._now
        yaw_noise = amplitude * (
            0.65 * math.sin(t * 2.1 + self._phase)
            + 0.35 * math.sin(t * 5.3 + self._phase * 1.7))
        pitch_noise = amplitude * (
            0.65 * math.sin(t * 1.7 + self._phase * 0.6)
            + 0.35 * math.sin(t * 4.7 + self._phase * 2.3))
        return yaw_noise, pitch_noise

    def _aim_point_for(self, target, weapon):
        """Target point including projectile lead for ``weapon``."""
        position = target.mob.position
        base = (float(position[0]), float(position[1]), float(position[2]))
        speed = max(1.0, float(getattr(weapon, "ammo_speed", 30.0)))
        distance = self._distance_to(base)
        time_of_flight = distance / speed
        lead = float(self.profile.lead_factor)
        vx, vy, vz = target.velocity
        lx = _clamp(vx * time_of_flight * lead, -LEAD_LIMIT, LEAD_LIMIT)
        ly = _clamp(vy * time_of_flight * lead, -LEAD_LIMIT, LEAD_LIMIT)
        lz = _clamp(vz * time_of_flight * lead, -LEAD_LIMIT, LEAD_LIMIT)
        return (base[0] + lx, base[1] + ly, base[2] + lz)

    @staticmethod
    def _body_point(position):
        return (float(position[0]), float(position[1]), float(position[2]))

    # ------------------------------------------------------------------
    # Shooting
    # ------------------------------------------------------------------
    def _fire(self, now):
        target = self._target
        if target is None or not self._aim_at_target:
            return
        if not target.mob.is_alive() or not target.visible:
            return
        if now - target.acquired_at < self.profile.reaction_time:
            return
        if now - target.last_seen > 0.5:
            return
        if self._aim_error > self._fire_tolerance(target):
            return

        right = self.player.rweapon
        left = self.player.lweapon
        self._try_shoot("right", right, target, now)
        if left is not right:
            self._try_shoot("left", left, target, now)

    def _fire_tolerance(self, target):
        distance = max(0.5, target.distance)
        hit_radius = max(0.3, float(getattr(target.mob, "collision_radius", 0.6))) * 0.9
        angular_radius = math.atan2(hit_radius, distance)
        return max(math.radians(self.profile.min_fire_cone_deg),
                   angular_radius * self.profile.fire_cone_scale)

    def _try_shoot(self, hand, weapon, target, now):
        if weapon is None or getattr(weapon, "support_only", False):
            return
        cooldown = max(0.0, float(getattr(weapon, "cooldown", 0.0)))
        if now - float(getattr(weapon, "last_shot_time", 0.0)) < cooldown:
            return
        ammo_range = float(getattr(weapon, "ammo_range", 50.0))
        if target.distance > ammo_range * 0.98:
            return   # projectile would expire before reaching the target

        aim_point = self._aim_point_for(target, weapon)
        origin = self._shot_origin(weapon, hand)
        dx = aim_point[0] - origin[0]
        dy = aim_point[1] - origin[1]
        dz = aim_point[2] - origin[2]
        length = math.sqrt(dx * dx + dy * dy + dz * dz)
        if length < 1e-4:
            return
        direction = (dx / length, dy / length, dz / length)

        shooter = getattr(self.player, "shoot", None)
        if not callable(shooter):
            return
        try:
            ammo = shooter(hand, origin, direction, now)
        except Exception as err:  # pragma: no cover - defensive
            logging.error("AI: shot failed: %s", err)
            return
        if ammo:
            self._shots += 1
            if self._ammo_list is not None:
                self._ammo_list.append(ammo)

    def _shot_origin(self, weapon, hand):
        """Projectiles start at the eye in first person, at the muzzle in third."""
        if getattr(self.camera, "mode", 0) == 0:
            position = self.player.position
            return (float(position[0]), float(position[1]), float(position[2]))

        offset = getattr(weapon, "offset", (0.65, 1.5, 0.3))
        ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])
        if hand == "left":
            ox = -ox
        c = math.cos(self.player.yaw)
        s = math.sin(self.player.yaw)
        position = self.player.position
        return (
            float(position[0]) + ox * c - oz * s,
            float(position[1]) + oy,
            float(position[2]) + ox * s + oz * c,
        )

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------
    def _set_move(self, direction, magnitude):
        x, z = direction
        length = math.hypot(x, z)
        if length > 1e-5:
            self._move_dir = (x / length, z / length)
            self._move_mag = _clamp(magnitude, 0.0, 1.0)
        else:
            self._move_dir = (0.0, 0.0)
            self._move_mag = 0.0

    def _apply_move(self):
        if not hasattr(self.player, "ai_move"):
            return
        x = self._move_dir[0] * self._move_mag
        z = self._move_dir[1] * self._move_mag
        self.player.ai_move = (x, z)

    def _service_pickup(self, entry, now, arrive, collect_radius, speed=1.0):
        """Move to a pickup. Returns True when it should be abandoned."""
        position = entry[0]
        if hasattr(self.player, "ai_goal"):
            self.player.ai_goal = (float(position[0]), float(position[2]))
        distance = self._distance_to(position)
        if distance <= arrive:
            self._set_move((0.0, 0.0), 0.0)      # wait for the pickup radius
            return distance > collect_radius
        self._move_towards(position, arrive=arrive, speed=speed)
        if self._move_mag > 0.0:
            return False
        if distance > collect_radius:
            # No walkable direction towards it: remember and ignore it for a
            # while instead of standing still forever.
            self._blacklist_object(entry[1], now)
            logging.debug("AI: pickup unreachable, ignoring for now")
            return True
        return False

    def _move_towards(self, position, arrive=1.0, speed=1.0):
        if hasattr(self.player, "ai_goal"):
            self.player.ai_goal = (float(position[0]), float(position[2]))
        player_position = self.player.position
        dx = position[0] - float(player_position[0])
        dz = position[2] - float(player_position[2])
        distance = math.hypot(dx, dz)
        if distance <= arrive:
            self._set_move((0.0, 0.0), 0.0)
            return True
        direction = self._avoid((dx / distance, dz / distance))
        if math.hypot(*direction) < 1e-4:
            self._set_move((0.0, 0.0), 0.0)
            return False
        self._set_move(direction, speed)
        return False

    def _avoid(self, desired):
        """Pick the closest non-blocked direction around ``desired``."""
        if math.hypot(*desired) < 1e-5:
            return (0.0, 0.0)
        position = self.player.position
        px = float(position[0])
        pz = float(position[2])
        for offset in _SCAN_OFFSETS:
            direction = desired if offset == 0 else _rotate2d(desired, offset)
            probe_x = px + direction[0] * PROBE_DISTANCE
            probe_z = pz + direction[1] * PROBE_DISTANCE
            if not self._is_blocked(px, pz, probe_x, probe_z):
                return direction
        return (0.0, 0.0)

    def _is_blocked(self, from_x, from_z, to_x, to_z):
        if self.house_manager is not None:
            player_height = float(getattr(self.player, "height", 1.5))
            goal = getattr(self.player, "ai_goal", None)
            probe_height = self._terrain_height(from_x, from_z) + player_height
            nav_check = getattr(
                self.house_manager, "navigation_collides", None)
            if callable(nav_check):
                blocked = nav_check(
                    (to_x, probe_height, to_z),
                    player_radius=0.5,
                    player_height=player_height,
                    start=(from_x, probe_height, from_z),
                    goal=goal,
                )
            else:
                blocked = self.house_manager.collides_with_point(
                    (to_x, probe_height, to_z))
            if blocked:
                return True
        if self.wall_manager is not None:
            player_height = float(getattr(self.player, "height", 1.5))
            checker = getattr(self.wall_manager, "collides_with_body", None)
            if callable(checker):
                ground = self._terrain_height(to_x, to_z)
                if checker(to_x, to_z, ground, player_height, 0.5):
                    return True
            else:
                height = self._terrain_height(from_x, from_z) + player_height
                if self.wall_manager.collides_with_point((to_x, height, to_z)):
                    return True
        if self._terrain_func is not None:
            start = self._terrain_height(from_x, from_z)
            end = self._terrain_height(to_x, to_z)
            if end - start > STEEP_SLOPE:
                return True
        return False

    def _terrain_height(self, x, z):
        if self._terrain_func is None:
            return 0.0
        return float(self._terrain_func(x, z))

    def _update_stuck(self, dt, now):
        self._stuck_timer -= dt
        if self._stuck_timer > 0.0:
            return
        self._stuck_timer = 0.5

        position = self.player.position
        current = (float(position[0]), float(position[2]))
        if self._stuck_pos is not None and self._move_mag > 0.2:
            moved = math.hypot(current[0] - self._stuck_pos[0],
                               current[1] - self._stuck_pos[1])
            if moved < 0.15:
                self._stuck_strikes += 1
            else:
                self._stuck_strikes = 0
        self._stuck_pos = current

        if self._stuck_strikes >= 3 and now >= self._unstick_until:
            self._start_unstick(now)

    def _start_unstick(self, now):
        self._stuck_strikes = 0
        self._unstick_until = now + 0.9
        if self._move_mag > 0.1:
            dx, dz = self._move_dir
            side = 1.0 if random.random() < 0.5 else -1.0
            self._unstick_dir = (-dz * side, dx * side)
        else:
            angle = self._wander_heading + math.pi
            self._unstick_dir = (math.sin(angle), math.cos(angle))
        logging.debug("AI: stuck, performing unstick maneuver")

    # ------------------------------------------------------------------
    # Weapon handling
    # ------------------------------------------------------------------
    @staticmethod
    def _weapon_score(weapon):
        cooldown = max(1e-3, float(getattr(weapon, "cooldown", 0.1)))
        damage = float(getattr(weapon, "damage", 1.0))
        range_bonus = 0.02 * float(getattr(weapon, "ammo_range", 50.0))
        return damage / cooldown + range_bonus

    def _equip_best_weapons(self, force=False):
        bag = getattr(self.player, "bag", None)
        weapons = [weapon for weapon in getattr(bag, "weapons", {}).values()
                   if not getattr(weapon, "support_only", False)]
        if not weapons:
            return
        weapons.sort(key=self._weapon_score, reverse=True)
        best = weapons[0]
        second = weapons[1] if len(weapons) > 1 else best
        signature = (str(best.name), str(second.name))
        if not force and signature == self._equipped_signature:
            return
        self._set_hand("right", best)
        self._set_hand("left", second)
        self._equipped_signature = signature

    def _set_hand(self, hand, weapon):
        model = getattr(self.player, "model", None)
        if model is not None and getattr(self.player, "bag", None) is not None:
            try:
                self.player.set_weapon(weapon, hand)
                return
            except Exception as err:  # pragma: no cover - defensive
                logging.debug("AI: set_weapon(%s) failed: %s", hand, err)
        if hand == "right":
            self.player.weapon_right = weapon.name
        else:
            self.player.weapon_left = weapon.name

    def _restore_hands(self):
        if self._original_hands is None:
            return
        left, right = self._original_hands
        self._set_hand_by_name("right", right)
        self._set_hand_by_name("left", left)
        self._original_hands = None
        self._equipped_signature = None

    def _set_hand_by_name(self, hand, name):
        bag = getattr(self.player, "bag", None)
        weapons = getattr(bag, "weapons", {}) if bag is not None else {}
        if not isinstance(name, str) or not name:
            name = getattr(getattr(bag, "default_weapon", None), "name", "rifle")
        weapon = weapons.get(name)
        if weapon is None:
            weapon = getattr(bag, "default_weapon", None)
        if weapon is not None:
            self._set_hand(hand, weapon)

    def _name_of_hand(self, hand):
        name = getattr(self.player, "weapon_right" if hand == "right" else "weapon_left", "")
        if not isinstance(name, str):
            name = getattr(name, "name", "")
        return name

    def _hand_rank(self, hand):
        weapon = self.player.rweapon if hand == "right" else self.player.lweapon
        return float(getattr(weapon, "rank", 0.0))

    def _primary_weapon(self):
        weapon = getattr(self.player, "rweapon", None)
        return weapon if weapon is not None else self.weapon

    def _preferred_range(self, weapon):
        ammo_range = float(getattr(weapon, "ammo_range", 50.0))
        return _clamp(ammo_range * 0.35, COMBAT_BAND_MIN, COMBAT_BAND_MAX)

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def _distance_to(self, position):
        player = self.player.position
        dx = float(position[0]) - float(player[0])
        dz = float(position[2]) - float(player[2])
        return math.hypot(dx, dz)

    def _angle_to(self, position):
        player = self.player.position
        dx = float(position[0]) - float(player[0])
        dz = float(position[2]) - float(player[2])
        if abs(dx) < 1e-6 and abs(dz) < 1e-6:
            return 0.0
        return abs(_wrap_angle(math.atan2(dx, dz) - float(self.player.yaw)))

    def _health_ratio(self):
        life_max = max(1.0, float(getattr(self.player, "life_max", 100.0)))
        return _clamp(float(getattr(self.player, "life", life_max)) / life_max, 0.0, 1.0)

    def _has_line_of_sight(self, point):
        player = self.player.position
        px = float(player[0])
        py = float(player[1]) + AIM_EYE_OFFSET
        pz = float(player[2])
        dx = point[0] - px
        dy = point[1] - py
        dz = point[2] - pz
        distance = math.sqrt(dx * dx + dy * dy + dz * dz)
        if distance < 0.4:
            return True
        steps = int(distance / LOS_STEP)
        steps = max(LOS_MIN_STEPS, min(steps, LOS_MAX_STEPS))
        for index in range(1, steps):
            t = index / steps
            x = px + dx * t
            y = py + dy * t
            z = pz + dz * t
            if (self._terrain_func is not None
                    and self._terrain_func(x, z) + TERRAIN_CLEARANCE > y):
                return False
            if (self.house_manager is not None
                    and self.house_manager.collides_with_point((x, y, z), 0.05)):
                return False
        return True

    def _reset_controllers(self):
        self._target = None
        self._health_target = None
        self._loot_target = None
        self._blacklist.clear()
        self._scan_timer = 0.0
        self._aim_position = None
        self._aim_at_target = False
        self._aim_error = math.pi
        self._retreating = False
        self._move_dir = (0.0, 0.0)
        self._move_mag = 0.0
        self._strafe_sign = 1.0
        self._strafe_timer = 0.0
        self._wander_heading = float(getattr(self.player, "yaw", 0.0))
        self._wander_timer = 0.0
        self._stuck_timer = 0.0
        self._stuck_pos = None
        self._stuck_strikes = 0
        self._unstick_until = -1.0
        self._unstick_dir = (0.0, 0.0)
        self._shots = 0
        self._hits = 0
        self._debug_timer = 0.0

    def _release_controls(self):
        if hasattr(self.player, "ai_move"):
            self.player.ai_move = None
        if hasattr(self.player, "ai_goal"):
            self.player.ai_goal = None
        movement = getattr(self.player, "movement", None)
        if movement is not None:
            for key in ("w", "a", "s", "d"):
                movement[key] = False
        if hasattr(self.player, "pitch"):
            self.player.pitch = 0.0
        self._move_dir = (0.0, 0.0)
        self._move_mag = 0.0
        self._aim_position = None
        self._aim_at_target = False
        self._target = None

    def _transition(self, state, force=False):
        if state == self.state and not force:
            return
        if not force and self.state != IDLE:
            logging.debug("AI state %s -> %s", self.state, state)
        self.state = state

    def _debug(self, dt):
        self._debug_timer -= dt
        if self._debug_timer > 0.0:
            return
        self._debug_timer = 1.0
        target = self._target
        target_distance = f"{target.distance:.1f}" if target is not None else "-"
        accuracy = (100.0 * self._hits / self._shots) if self._shots else 0.0
        logging.debug(
            "AI %-7s hp=%3.0f/%-3.0f yaw=%4.0f pitch=%+3.0f aim=%4.1f target=%s "
            "mov=%.2f shots=%d hits=%d acc=%.0f%%",
            self.state,
            float(getattr(self.player, "life", 0.0)),
            float(getattr(self.player, "life_max", 100.0)),
            math.degrees(float(getattr(self.player, "yaw", 0.0))),
            math.degrees(float(getattr(self.player, "pitch", 0.0))),
            math.degrees(self._aim_error),
            target_distance,
            self._move_mag,
            self._shots,
            self._hits,
            accuracy,
        )
