"""Building system: the rare building weapon, its projectile and the walls.

The building skill is unlocked at hero level 30 and only after the player has
picked up the rare building weapon that elite mobs drop.  The weapon fires a
projectile which vanishes on the first world impact and leaves a solid,
semi-transparent brick wall at that spot.

A wall is a thick slab (width x thickness x height) whose plane is oriented by
the horizontal direction of the building projectile.  Its width is taken from
the elite mob that dropped the weapon, multiplied by 8, its thickness is the
mob thickness and its height is twice the mob height.  Those values are
captured when the item drops and are scaled by ``weapon_level / 30`` so the
wall grows as the elite mob that dropped it gets stronger.  At level 30 the
factors are exactly the specification: ``width * 8``, ``thickness`` and
``height * 2``.

The wall's side faces stay vertical (like normal building walls); only the
top and bottom edges follow the terrain.  The bottom-centre point is the exact
impact point and the bottom edge is a subdivided terrain-following curve, so
the wall keeps a constant height above sloped, uneven or curved ground.  The
render mesh and the collision volume both use the same cached terrain profile.
"""

import ctypes
import logging
import math

import numpy
from OpenGL.GL import *

from camera import get_height
from shaders.shader import Shader
from shaders.wall_shdr import (
    WALL_AMMO_FRAGMENT_SHADER_SRC,
    WALL_AMMO_VERTEX_SHADER_SRC,
    WALL_FRAGMENT_SHADER_SRC,
    WALL_VERTEX_SHADER_SRC,
)
from weapon import BaseAmmo


#: Level at which the building skill and the reference wall size are defined.
BUILDING_UNLOCK_LEVEL = 30
#: Wall width multiplier at the reference level (elite mob width * 8).
WALL_WIDTH_MULTIPLIER = 8.0
#: Wall height multiplier at the reference level (elite mob height * 2).
WALL_HEIGHT_MULTIPLIER = 2.0
#: Safety clamps; normal level 30..90 walls stay well below these.
MAX_WALL_WIDTH = 120.0
MAX_WALL_HEIGHT = 60.0
MAX_WALL_THICKNESS = 20.0
#: Combat projectiles with at least this damage destroy a wall in one hit.
WALL_DESTROY_DAMAGE = 50.0
#: Weaker projectiles need this many hits; each hit adds a visible crack.
WALL_CRACK_HITS = 5
#: Number of crack positions understood by the wall shader.
WALL_MAX_CRACK_MARKS = 5
#: Restored walls whose slab reaches this close to the player spawn are
#: considered parasitic leftovers and are removed on startup.
SPAWN_WALL_CLEAR_RADIUS = 6.0


def building_skill_available(player_level, has_building_weapon,
                             unlock_level=BUILDING_UNLOCK_LEVEL):
    """Whether the hero may activate the building skill."""
    try:
        level = int(player_level)
        threshold = int(unlock_level)
    except (TypeError, ValueError):
        return False
    return bool(has_building_weapon) and level >= max(1, threshold)


def compute_wall_dimensions(level, source_width, source_thickness, source_height):
    """Return ``(width, thickness, height)`` for a wall.

    ``source_*`` are the dimensions of the elite mob that dropped the weapon.
    At level 30 the result is exactly ``(width * 8, thickness, height * 2)``;
    higher level weapons scale all three axes linearly.
    """
    try:
        level = max(1, int(level))
    except (TypeError, ValueError):
        level = BUILDING_UNLOCK_LEVEL
    factor = max(1.0, level / float(BUILDING_UNLOCK_LEVEL))

    width = float(source_width) * WALL_WIDTH_MULTIPLIER * factor
    thickness = float(source_thickness) * factor
    height = float(source_height) * WALL_HEIGHT_MULTIPLIER * factor

    width = max(1.0, min(MAX_WALL_WIDTH, width))
    thickness = max(0.2, min(MAX_WALL_THICKNESS, thickness))
    height = max(0.5, min(MAX_WALL_HEIGHT, height))
    return width, thickness, height


class Wall:
    """A solid brick wall, yawed across the shot and draped over terrain.

    The wall has an orthonormal basis:

    * ``u`` - horizontal width direction (90 degrees to the shot's horizontal
      direction),
    * ``v`` - world up, so the side faces always stay vertical,
    * ``n`` - horizontal slab normal, derived from the shot's yaw only.

    The bottom edge is a terrain-following curve: at every width sample the
    bottom sits ``terrain_offset`` above the ground, so the wall keeps the
    same height relative to the surface over slopes and curved ground.  The
    point of impact is the bottom-centre point (``s == 0``).  The projectile's
    pitch is intentionally not used for orientation: the top and bottom
    surfaces follow the terrain, while the sides remain plumb.
    """

    __slots__ = ('x', 'z', 'base_y', 'yaw', 'width', 'thickness', 'height',
                 'level', 'age', 'n', 'u', 'v', 'terrain_offset',
                 'segments', 'profile_s', 'profile_y', 'hits', 'cracks',
                 'bound_radius')

    def __init__(self, x, z, base_y, yaw, width, thickness, height, level=30,
                 direction=None, impact_y=None):
        self.x = float(x)
        self.z = float(z)
        # ``base_y``/``impact_y`` is the exact bottom-centre point of the wall.
        self.base_y = float(impact_y if impact_y is not None else base_y)
        self.width = max(0.5, float(width))
        self.thickness = max(0.1, float(thickness))
        self.height = max(0.2, float(height))
        self.level = int(level)
        self.age = 0.0
        self.hits = 0
        self.cracks = []

        fallback_yaw = float(yaw)
        horizontal = None
        if direction is not None:
            try:
                flight = numpy.asarray(direction, dtype=float).reshape(3)
            except (TypeError, ValueError):
                flight = None
            if flight is not None and float(numpy.linalg.norm(flight)) >= 1e-9:
                # The wall's side faces must stay vertical like building
                # walls, so only the horizontal part of the shot direction
                # orients the slab.  The projectile's pitch must not lean it.
                horizontal = numpy.array([flight[0], 0.0, flight[2]], dtype=float)
        if horizontal is None or float(numpy.linalg.norm(horizontal)) < 1e-9:
            # Legacy wall records had only a yaw: derive the horizontal shot.
            horizontal = numpy.array([math.sin(fallback_yaw), 0.0,
                                      math.cos(fallback_yaw)], dtype=float)
        if float(numpy.linalg.norm(horizontal)) < 1e-9:
            horizontal = numpy.array([0.0, 0.0, 1.0], dtype=float)

        self.n = horizontal / float(numpy.linalg.norm(horizontal))
        world_up = numpy.array([0.0, 1.0, 0.0], dtype=float)
        u = numpy.cross(world_up, self.n)
        if float(numpy.linalg.norm(u)) < 1e-7:
            u = numpy.array([math.cos(fallback_yaw), 0.0,
                             -math.sin(fallback_yaw)], dtype=float)
        if float(numpy.linalg.norm(u)) < 1e-7:
            u = numpy.array([1.0, 0.0, 0.0], dtype=float)
        self.u = u / float(numpy.linalg.norm(u))
        # Side surfaces are always vertical (parallel to world buildings);
        # only the bottom/top edges follow the terrain profile.
        self.v = world_up
        self.yaw = math.atan2(float(self.n[0]), float(self.n[2]))
        # Cheap horizontal bounding radius for early collision rejection,
        # which keeps many-wall scenes responsive.
        self.bound_radius = math.hypot(self.width * 0.5, self.thickness * 0.5)
        # The projectile hits the terrain exactly, but preserve any vertical
        # offset (e.g. a hit on a roof) so the bottom edge stays consistently
        # above the ground while the bottom-centre point remains the impact.
        self.terrain_offset = self.base_y - float(get_height(self.x, self.z))

        # Subdivide the width and cache the terrain profile once.  Collision,
        # clearing and the render mesh all use this same profile, so the
        # visible wall and its obstacle volume stay in agreement.
        segments = max(12, min(512, int(math.ceil(self.width / 0.25))))
        if segments % 2:
            segments += 1
        self.segments = segments
        self.profile_s = numpy.linspace(-self.width * 0.5,
                                        self.width * 0.5, segments + 1)
        profile_y = []
        for s in self.profile_s:
            x = self.x + self.u[0] * float(s)
            z = self.z + self.u[2] * float(s)
            profile_y.append(float(get_height(x, z)) + self.terrain_offset)
        self.profile_y = numpy.asarray(profile_y, dtype=float)
        # The centre sample is the exact impact point.
        self.profile_y[segments // 2] = self.base_y

    # ------------------------------------------------------------------ maths
    @property
    def center(self):
        anchor = numpy.array([self.x, self.base_y, self.z], dtype=float)
        return tuple(anchor + self.v * (self.height * 0.5))

    def _horizontal_normal(self):
        horizontal = numpy.array([self.n[0], 0.0, self.n[2]], dtype=float)
        length = float(numpy.linalg.norm(horizontal))
        if length < 1e-8:
            # Derived from the width axis; should only be hit for edge cases.
            horizontal = numpy.array([self.u[2], 0.0, -self.u[0]], dtype=float)
            length = float(numpy.linalg.norm(horizontal))
            if length < 1e-8:
                return numpy.array([0.0, 0.0, 1.0], dtype=float)
        return horizontal / length

    def _to_local(self, point):
        """Horizontal local coordinates: (along width, across thickness)."""
        dx = float(point[0]) - self.x
        dz = float(point[2]) - self.z
        along = self.u[0] * dx + self.u[2] * dz
        across = self._horizontal_normal()[0] * dx + self._horizontal_normal()[2] * dz
        return along, across

    def bottom_at(self, s):
        """World-space point on the terrain-following bottom edge."""
        s = float(s)
        x = self.x + self.u[0] * s
        z = self.z + self.u[2] * s
        y = float(numpy.interp(s, self.profile_s, self.profile_y))
        return numpy.array([x, y, z], dtype=float)

    def top_at(self, s):
        return self.bottom_at(s) + self.v * self.height

    def top_height_at(self, x, z):
        """Walkable top height at ``(x, z)``, or ``None`` outside the top."""
        if not self.overlaps_footprint(x, z):
            return None
        s, _ = self._to_local((float(x), 0.0, float(z)))
        return float(numpy.interp(s, self.profile_s, self.profile_y)) + self.height

    def local_coords(self, point):
        """Return (s, h, t): width, in-plane height and normal/thickness."""
        p = numpy.asarray(point, dtype=float)
        anchor = numpy.array([self.x, self.base_y, self.z], dtype=float)
        rel = p - anchor
        s = float(numpy.dot(rel, self.u))
        base = self.bottom_at(s)
        q = p - base
        h = float(numpy.dot(q, self.v))
        t = float(numpy.dot(q, self.n))
        return s, h, t

    def overlaps_footprint(self, x, z, margin=0.0):
        """True when the horizontal footprint of the vertical slab covers a point.

        Used to remove trees, rocks and pickups that would otherwise be
        inside a freshly built wall.  The wall's sides are vertical, so the
        footprint is simply width x thickness.
        """
        dx = float(x) - self.x
        dz = float(z) - self.z
        limit = self.bound_radius + float(margin)
        if dx * dx + dz * dz > limit * limit:
            return False
        s, across = self._to_local((float(x), 0.0, float(z)))
        return (abs(s) <= self.width * 0.5 + margin
                and abs(across) <= self.thickness * 0.5 + margin)

    def collides_with_point(self, point, radius=0.5):
        """Sphere/circle vs the vertical wall slab, using its cached profile."""
        p = numpy.asarray(point, dtype=float)
        dx = float(p[0]) - self.x
        dz = float(p[2]) - self.z
        limit = self.bound_radius + float(radius)
        if dx * dx + dz * dz > limit * limit:
            return False
        anchor = numpy.array([self.x, self.base_y, self.z], dtype=float)
        s = float(numpy.dot(p - anchor, self.u))
        if s < -self.width * 0.5 - radius or s > self.width * 0.5 + radius:
            return False
        base = self.bottom_at(s)
        q = p - base
        h = float(numpy.dot(q, self.v))
        t = float(numpy.dot(q, self.n))
        if h + radius <= 0.0 or h - radius >= self.height:
            return False
        half_w = self.width * 0.5
        half_t = self.thickness * 0.5
        nearest_s = max(-half_w, min(half_w, s))
        nearest_t = max(-half_t, min(half_t, t))
        ds = s - nearest_s
        dt = t - nearest_t
        return ds * ds + dt * dt < radius * radius

    def collides_with_cylinder(self, x, z, feet_y, height, radius=0.5):
        """Whether a vertical cylinder (player body) overlaps this wall.

        The wall's sides are vertical, so only the horizontal footprint and
        the terrain-following vertical span matter.  Using the full body span
        (instead of a single point at eye height) stops a jumping player from
        sliding through the slab before their feet clear its top.
        """
        if not self.overlaps_footprint(x, z, margin=radius):
            return False
        s, _ = self._to_local((float(x), 0.0, float(z)))
        bottom = float(numpy.interp(s, self.profile_s, self.profile_y))
        top = bottom + self.height
        return float(feet_y) < top and float(feet_y) + float(height) > bottom

    def resolve_horizontal_circle(self, x, z, radius=0.5):
        """Push ``(x, z)`` out of the slab's horizontal footprint."""
        s, across = self._to_local((float(x), 0.0, float(z)))
        half_w = self.width * 0.5
        half_t = self.thickness * 0.5
        nearest_s = max(-half_w, min(half_w, s))
        nearest_t = max(-half_t, min(half_t, across))
        ds = s - nearest_s
        dt = across - nearest_t
        dist_sq = ds * ds + dt * dt
        if dist_sq > 1e-10:
            dist = math.sqrt(dist_sq)
            ns, nt = ds / dist, dt / dist
            push = radius - dist
        else:
            pen_s = (half_w - abs(s)) + radius
            pen_t = (half_t - abs(across)) + radius
            if pen_s < pen_t:
                ns = 1.0 if s >= 0.0 else -1.0
                nt = 0.0
                push = pen_s
            else:
                ns = 0.0
                nt = 1.0 if across >= 0.0 else -1.0
                push = pen_t
        push += 1e-9
        offset = self.u * (ns * push) + self._horizontal_normal() * (nt * push)
        return (float(x) + float(offset[0]), float(z) + float(offset[2]))

    def resolve_circle(self, point, radius=0.5):
        """Push ``point`` out of the wall; returns a new (x, y, z) tuple."""
        p = numpy.asarray(point, dtype=float)
        if not self.collides_with_point(p, radius):
            return (float(p[0]), float(p[1]), float(p[2]))
        x, z = self.resolve_horizontal_circle(float(p[0]), float(p[2]), radius)
        return (x, float(p[1]), z)

    def apply_projectile_hit(self, impact_point, damage, destroy_damage,
                             max_hits):
        """Apply one combat-projectile hit.

        Returns ``'destroyed'`` for a decisive hit, ``'cracked'`` for a
        weaker hit, or ``'ignored'`` for a non-damaging projectile.
        """
        try:
            damage = float(damage)
        except (TypeError, ValueError):
            damage = 0.0
        if damage <= 0.0:
            return 'ignored'
        self.hits += 1
        if damage >= float(destroy_damage):
            return 'destroyed'
        s, h, _ = self.local_coords(impact_point)
        if len(self.cracks) < WALL_MAX_CRACK_MARKS:
            self.cracks.append((float(s), float(h)))
        if self.hits >= int(max_hits):
            return 'destroyed'
        return 'cracked'

    def get_model_matrix(self):
        """Rigid fallback transform for the flat/legacy wall case.

        The live renderer builds a terrain-following mesh instead, but this
        keeps the method useful for callers that only need the wall's basis.
        """
        mat = numpy.eye(4, dtype=numpy.float32)
        mat[:3, 0] = self.u * self.width
        mat[:3, 1] = self.v * self.height
        mat[:3, 2] = self.n * self.thickness
        center = numpy.array([self.x, self.base_y, self.z], dtype=float) \
            + self.v * (self.height * 0.5)
        mat[:3, 3] = center
        return mat

    # ------------------------------------------------------------------ saving
    def to_dict(self):
        return {
            'x': round(self.x, 3),
            'z': round(self.z, 3),
            'base_y': round(self.base_y, 3),
            'impact_y': round(self.base_y, 3),
            'yaw': round(self.yaw, 5),
            'dir_x': round(float(self.n[0]), 6),
            'dir_y': round(float(self.n[1]), 6),
            'dir_z': round(float(self.n[2]), 6),
            'width': round(self.width, 3),
            'thickness': round(self.thickness, 3),
            'height': round(self.height, 3),
            'level': int(self.level),
            'hits': int(self.hits),
            'cracks': [[round(float(s), 3), round(float(h), 3)]
                       for s, h in self.cracks],
        }

    @classmethod
    def from_dict(cls, data):
        direction = None
        if all(key in data for key in ('dir_x', 'dir_y', 'dir_z')):
            direction = (data['dir_x'], data['dir_y'], data['dir_z'])
        impact_y = data.get('impact_y')
        if impact_y is None:
            if direction is not None:
                impact_y = data.get('base_y', 0.0)
            else:
                # Old records stored base_y = terrain - 0.05.
                impact_y = data.get('base_y', 0.0) + 0.05
        wall = cls(
            data.get('x', 0.0),
            data.get('z', 0.0),
            data.get('base_y', impact_y),
            data.get('yaw', 0.0),
            data.get('width', 20.8),
            data.get('thickness', 2.0),
            data.get('height', 6.8),
            data.get('level', BUILDING_UNLOCK_LEVEL),
            direction=direction,
            impact_y=impact_y,
        )
        try:
            wall.hits = max(0, int(data.get('hits', 0)))
        except (TypeError, ValueError):
            wall.hits = 0
        cracks = []
        for entry in data.get('cracks', []) or []:
            try:
                cracks.append((float(entry[0]), float(entry[1])))
            except (TypeError, ValueError, IndexError):
                continue
        wall.cracks = cracks
        return wall


class WallAmmo(BaseAmmo):
    """A glowing brick seed that becomes a wall on its first world impact."""

    support_only = True
    skips_mob_collision = True
    is_wall_projectile = True

    def __init__(self, position, direction, speed=24.0, distance=60.0,
                 level=BUILDING_UNLOCK_LEVEL, source_width=2.6,
                 source_thickness=2.0, source_height=3.2, spawn_sound=None):
        shader = Shader(WALL_AMMO_VERTEX_SHADER_SRC, WALL_AMMO_FRAGMENT_SHADER_SRC)
        super().__init__(position, direction, speed=speed, distance=distance,
                         damage=0, radius=0.3, shader=shader, empty_sounds=True)
        self.level = max(1, int(level))
        self.source_width = float(source_width)
        self.source_thickness = float(source_thickness)
        self.source_height = float(source_height)
        self.size = 0.45
        self.spawn_sound = spawn_sound

    def update(self, dt, world=None):
        if not self.active:
            return
        start = self.position.copy()
        super().update(dt)
        if not self.active:
            # The projectile expired before touching anything.
            return
        if world is None:
            return

        delta = self.position - start
        length = float(numpy.linalg.norm(delta))
        samples = max(1, int(math.ceil(length / 0.2)))
        previous = start
        for index in range(1, samples + 1):
            point = start + delta * (index / samples)
            if world.projectile_hit(point):
                # Refine the exact first contact so the wall's bottom-centre
                # is the true impact point, not merely the next coarse sample.
                low = previous.copy()
                high = point.copy()
                for _ in range(10):
                    middle = (low + high) * 0.5
                    if world.projectile_hit(middle):
                        high = middle
                    else:
                        low = middle
                impact = (low + high) * 0.5
                self.position = impact.copy()
                world.spawn_from_projectile(
                    impact, self.direction, self.level,
                    self.source_width, self.source_thickness, self.source_height,
                )
                if self.spawn_sound is not None:
                    self.spawn_sound.play()
                self.active = False
                return
            previous = point


class WallManager:
    """Owns all built walls: rendering, collision, life-cycle and persistence."""

    def __init__(self, player=None, house_manager=None, config=None):
        self.player = player
        self.house_manager = house_manager
        self.config = config or {}
        try:
            self.max_walls = max(1, int(self.config.get('max_walls', 32)))
        except (TypeError, ValueError):
            self.max_walls = 32
        try:
            self.destroy_damage = float(
                self.config.get('wall_destroy_damage', WALL_DESTROY_DAMAGE))
        except (TypeError, ValueError):
            self.destroy_damage = WALL_DESTROY_DAMAGE
        try:
            self.crack_hits = max(
                1, int(self.config.get('wall_crack_hits', WALL_CRACK_HITS)))
        except (TypeError, ValueError):
            self.crack_hits = WALL_CRACK_HITS
        self.serializer = getattr(player, 'serializer', None)
        self.walls = []
        self.elapsed = 0.0
        # Managers that hold stationary world objects / entities.  They are
        # attached from main.py once everything has been constructed; the
        # wall manager stays usable (in tests) when they are all ``None``.
        self.tree_manager = None
        self.stone_manager = None
        self.shrub_manager = None
        self.grass_manager = None
        self.health_manager = None
        self.loot_manager = None
        self.mob_manager = None
        self.remote_players_getter = None
        self._loaded_areas_cleared = False

        self.shader = Shader(WALL_VERTEX_SHADER_SRC, WALL_FRAGMENT_SHADER_SRC)
        self.wall_meshes = {}
        self._load_walls()

    def set_world_managers(self, tree_manager=None, stone_manager=None,
                           health_manager=None, loot_manager=None,
                           mob_manager=None, remote_players_getter=None,
                           shrub_manager=None, grass_manager=None):
        """Attach the managers used to clear the area of a new wall."""
        if tree_manager is not None:
            self.tree_manager = tree_manager
        if stone_manager is not None:
            self.stone_manager = stone_manager
        if shrub_manager is not None:
            self.shrub_manager = shrub_manager
        if grass_manager is not None:
            self.grass_manager = grass_manager
        if health_manager is not None:
            self.health_manager = health_manager
        if loot_manager is not None:
            self.loot_manager = loot_manager
        if mob_manager is not None:
            self.mob_manager = mob_manager
        if remote_players_getter is not None:
            self.remote_players_getter = remote_players_getter
        # A restored wall may already contain the saved player position.
        if self.walls:
            for wall in self.walls:
                self._eject_entities(wall)

    def clear_spawn_walls(self, position=None, radius=None):
        """Delete restored walls that crowd the player's spawn point.

        A stale save can contain several overlapping walls right where the
        player respawns.  They make the first frame slow and can pin the
        player inside a slab, so every wall whose footprint reaches into the
        spawn clearance area is removed.
        """
        player = getattr(self, 'player', None)
        if position is None:
            if player is None:
                return []
            try:
                spawn = numpy.asarray(player.position, dtype=float)
            except (TypeError, ValueError):
                return []
        else:
            spawn = numpy.asarray(position, dtype=float)
        if radius is None:
            radius = SPAWN_WALL_CLEAR_RADIUS
        removed = []
        kept = []
        for wall in list(getattr(self, 'walls', [])):
            if wall.overlaps_footprint(spawn[0], spawn[2], margin=radius):
                removed.append(wall)
                release = getattr(self, '_release_wall_mesh', None)
                if callable(release):
                    release(wall)
            else:
                kept.append(wall)
        if removed:
            self.walls = kept
            logging.info("Removed %s parasitic walls at the player spawn", len(removed))
        return removed

    def clear_restored_areas(self):
        """One-time clean-up for walls loaded from the save database.

        Called by the main loop after the chunk-backed managers had a chance
        to populate their objects, so old walls also end up with empty
        footprints.
        """
        if self._loaded_areas_cleared:
            return
        self._loaded_areas_cleared = True
        self.clear_spawn_walls()
        if not self.walls:
            return
        for wall in self.walls:
            self._clear_objects(wall)
            self._eject_entities(wall)

    # ------------------------------------------------------------------ walls
    def _build_wall_mesh(self, wall):
        """Build a terrain-following, thick, oriented wall mesh.

        Vertices carry world position, normal and a local (brick_u, brick_v,
        height) triplet so the shader can keep the brick pattern aligned with
        the yawed wall instead of the world axes.
        """
        segments = wall.segments
        half_w = wall.width * 0.5
        half_t = wall.thickness * 0.5
        half_h = wall.height * 0.5
        vertices = []
        indices = []

        def add_quad(points, normal, locals_):
            base = len(vertices) // 9
            for point, local in zip(points, locals_):
                vertices.extend((
                    float(point[0]), float(point[1]), float(point[2]),
                    float(normal[0]), float(normal[1]), float(normal[2]),
                    float(local[0]), float(local[1]), float(local[2]),
                ))
            indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))

        # Sample the terrain-following bottom edge once for this wall.
        samples = []
        for index in range(segments + 1):
            s = float(wall.profile_s[index])
            bottom = numpy.array([
                wall.x + wall.u[0] * s,
                float(wall.profile_y[index]),
                wall.z + wall.u[2] * s,
            ], dtype=float)
            samples.append((s, bottom, bottom + wall.v * wall.height))

        # Front/back brick faces.
        for side in (-1.0, 1.0):
            offset = wall.n * (side * half_t)
            normal = wall.n * side
            for index in range(segments):
                s0, b0, t0 = samples[index]
                s1, b1, t1 = samples[index + 1]
                p0 = b0 + offset
                p1 = b1 + offset
                p2 = t1 + offset
                p3 = t0 + offset
                add_quad(
                    (p0, p1, p2, p3), normal,
                    ((s0, 0.0, -half_h), (s1, 0.0, -half_h),
                     (s1, wall.height, half_h), (s0, wall.height, half_h)),
                )

        # Top and bottom rim faces (thickness x width).
        for is_top, normal_scale in ((True, 1.0), (False, -1.0)):
            normal = wall.v * normal_scale
            height_coord = half_h if is_top else -half_h
            for index in range(segments):
                s0, b0, t0 = samples[index]
                s1, b1, t1 = samples[index + 1]
                base0 = t0 if is_top else b0
                base1 = t1 if is_top else b1
                p0 = base0 - wall.n * half_t
                p1 = base0 + wall.n * half_t
                p2 = base1 + wall.n * half_t
                p3 = base1 - wall.n * half_t
                add_quad(
                    (p0, p1, p2, p3), normal,
                    ((s0, -half_t, height_coord), (s0, half_t, height_coord),
                     (s1, half_t, height_coord), (s1, -half_t, height_coord)),
                )

        # End caps at both ends of the slab.
        for s, normal in ((-half_w, -wall.u), (half_w, wall.u)):
            b = wall.bottom_at(s)
            t = wall.top_at(s)
            p0 = b - wall.n * half_t
            p1 = b + wall.n * half_t
            p2 = t + wall.n * half_t
            p3 = t - wall.n * half_t
            add_quad(
                (p0, p1, p2, p3), normal,
                ((-half_t, 0.0, -half_h), (half_t, 0.0, -half_h),
                 (half_t, wall.height, half_h), (-half_t, wall.height, half_h)),
            )

        vertex_data = numpy.asarray(vertices, dtype=numpy.float32)
        index_data = numpy.asarray(indices, dtype=numpy.uint32)
        vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        ebo = glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertex_data.nbytes, vertex_data, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, index_data.nbytes, index_data, GL_STATIC_DRAW)
        stride = 9 * 4
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(6 * 4))
        glEnableVertexAttribArray(2)
        glBindVertexArray(0)
        return vao, vbo, ebo, len(indices)

    def _get_wall_mesh(self, wall):
        mesh = self.wall_meshes.get(wall)
        if mesh is None:
            mesh = self._build_wall_mesh(wall)
            self.wall_meshes[wall] = mesh
        return mesh

    def _release_wall_mesh(self, wall):
        mesh = self.wall_meshes.pop(wall, None)
        if mesh is None:
            return
        vao, vbo, ebo, _ = mesh
        try:
            glDeleteVertexArrays(1, [vao])
            glDeleteBuffers(1, [vbo])
            glDeleteBuffers(1, [ebo])
        except Exception:
            pass

    def add_wall(self, impact_point, direction, level, source_width,
                 source_thickness, source_height):
        width, thickness, height = compute_wall_dimensions(
            level, source_width, source_thickness, source_height)
        x = float(impact_point[0])
        y = float(impact_point[1])
        z = float(impact_point[2])
        fallback_yaw = float(getattr(self.player, 'yaw', 0.0)) \
            if self.player is not None else 0.0
        try:
            flight = numpy.asarray(direction, dtype=float).reshape(3)
        except (TypeError, ValueError):
            flight = None
        if flight is None or float(numpy.linalg.norm(flight)) < 1e-9:
            flight = numpy.array([math.sin(fallback_yaw), 0.0,
                                  math.cos(fallback_yaw)], dtype=float)
        wall = Wall(x, z, y, fallback_yaw, width, thickness, height, level,
                    direction=flight, impact_y=y)
        self.walls.append(wall)
        while len(self.walls) > self.max_walls:
            removed = self.walls.pop(0)
            self._release_wall_mesh(removed)

        # A wall must not share its volume with anything: decorative objects
        # (trees, rocks, flowers, drops) are removed and every entity that is
        # caught inside the slab is pushed out to the nearest face.
        self._clear_objects(wall)
        self._eject_entities(wall)

        logging.info(
            "Wall built: level=%s size=(%.1f x %.1f x %.1f)",
            wall.level, wall.width, wall.thickness, wall.height,
        )
        return wall

    def spawn_from_projectile(self, point, direction, level, source_width,
                              source_thickness, source_height):
        return self.add_wall(point, direction, level, source_width,
                             source_thickness, source_height)

    # ------------------------------------------------------- clearing the area
    def _clear_objects(self, wall):
        """Remove stationary objects (trees, rocks, flowers, drops) in ``wall``."""
        removed = 0
        for manager in (getattr(self, 'tree_manager', None),
                        getattr(self, 'stone_manager', None),
                        getattr(self, 'shrub_manager', None),
                        getattr(self, 'grass_manager', None),
                        getattr(self, 'health_manager', None),
                        getattr(self, 'loot_manager', None)):
            if manager is None:
                continue
            remover = getattr(manager, 'remove_in_area', None)
            if not callable(remover):
                continue
            try:
                count = remover(wall)
            except Exception as err:  # pragma: no cover - defensive
                logging.error("Failed to clear wall area in %s: %s",
                              type(manager).__name__, err)
                continue
            if count:
                removed += int(count)
        if removed:
            logging.info("Wall area cleared: removed %s stationary objects", removed)
        return removed

    def _sync_player_camera(self):
        """Keep the first-person camera on the player after an ejection."""
        player = self.player
        if player is None:
            return
        camera = getattr(player, 'camera', None)
        if camera is None:
            return
        try:
            position = player.position
            camera.position[0] = position[0]
            camera.position[2] = position[2]
            if getattr(camera, 'mode', 0) == 0:
                camera.position[1] = position[1]
            else:
                camera.adjust_height()
        except (AttributeError, IndexError, TypeError):
            pass

    def _eject_entities(self, wall):
        """Push players and mobs out of the slab that is about to appear."""
        # The local player.
        player = self.player
        if player is not None:
            try:
                position = numpy.array(player.position, dtype=float)
            except (TypeError, ValueError):
                position = None
            if position is not None:
                height = float(getattr(player, 'height', 1.5))
                feet = float(position[1]) - height
                if wall.collides_with_cylinder(position[0], position[2],
                                               feet, height, 0.5):
                    x, z = wall.resolve_horizontal_circle(position[0], position[2], 0.5)
                    x, z = self.resolve_body_collision(x, z, feet, height, 0.5)
                    player.position = (float(x), float(position[1]), float(z))
                    self._sync_player_camera()
                    # Avoid a continuous-collision jump from the old to the new
                    # location collecting pickups along the teleport segment.
                    if self.health_manager is not None:
                        try:
                            self.health_manager.prev_player_pos = numpy.array(
                                player.position, dtype=float)
                        except (AttributeError, TypeError, ValueError):
                            pass

        mob_manager = self.mob_manager
        if mob_manager is None and player is not None:
            mob_manager = getattr(player, 'mob_manager', None)
        if mob_manager is not None:
            active = getattr(mob_manager, 'active_mobs', {}) or {}
            for mobs in list(active.values()):
                for mob in mobs:
                    try:
                        position = numpy.array(mob.position, dtype=float)
                    except (TypeError, ValueError):
                        continue
                    radius = float(getattr(mob, 'collision_radius', 0.6))
                    if not wall.collides_with_point(position, radius):
                        continue
                    resolved = wall.resolve_circle(position, radius)
                    resolved = self.resolve_collision(resolved, radius)
                    mob.position[0] = float(resolved[0])
                    mob.position[2] = float(resolved[2])
                    mob.position[1] = (get_height(mob.position[0], mob.position[2])
                                       + float(getattr(mob, 'ground_offset', 0.5)))

            # Saved mobs that have not been instantiated yet keep their data
            # in ``pending_mobs``; move those records too so they cannot load
            # inside the newly built slab.
            pending = getattr(mob_manager, 'pending_mobs', {}) or {}
            for pending_list in pending.values():
                for data in pending_list:
                    if not isinstance(data, dict):
                        continue
                    x = float(data.get('pos_x', 0.0))
                    z = float(data.get('pos_z', 0.0))
                    y = float(data.get('pos_y', get_height(x, z) + 0.5))
                    if not wall.collides_with_point((x, y, z), 0.6):
                        continue
                    old_ground = get_height(x, z)
                    vertical_offset = max(0.0, y - old_ground)
                    resolved = wall.resolve_circle((x, y, z), 0.6)
                    resolved = self.resolve_collision(resolved, 0.6)
                    data['pos_x'] = float(resolved[0])
                    data['pos_z'] = float(resolved[2])
                    data['pos_y'] = get_height(resolved[0], resolved[2]) + vertical_offset

        # Network players, when the caller supplied a live snapshot provider.
        if callable(self.remote_players_getter):
            try:
                remote = self.remote_players_getter() or {}
                for remote_player in remote.values():
                    position = numpy.array(remote_player.position, dtype=float)
                    if wall.collides_with_point(position, 0.6):
                        resolved = wall.resolve_circle(position, 0.6)
                        remote_player.position[0] = float(resolved[0])
                        remote_player.position[2] = float(resolved[2])
            except Exception:
                pass

    def update(self, dt):
        self.elapsed += dt
        for wall in self.walls:
            wall.age += dt

    # ------------------------------------------------------------------ collision
    def collides_with_point(self, point, radius=0.5):
        for wall in self.walls:
            if wall.collides_with_point(point, radius):
                return True
        return False

    def resolve_collision(self, point, radius=0.5, max_iter=4):
        p = numpy.array(point, dtype=float)
        for _ in range(max_iter):
            collided = False
            for wall in self.walls:
                if wall.collides_with_point(p, radius):
                    new_point = wall.resolve_circle(p, radius)
                    p[0], p[1], p[2] = new_point
                    collided = True
            if not collided:
                break
        return p

    def collides_with_body(self, x, z, feet_y, height, radius=0.5):
        """True when a vertical player-sized cylinder overlaps a wall."""
        for wall in self.walls:
            if wall.collides_with_cylinder(x, z, feet_y, height, radius):
                return True
        return False

    def resolve_body_collision(self, x, z, feet_y, height, radius=0.5,
                               max_iter=4):
        """Push a player-sized cylinder out; returns a horizontal ``(x, z)``."""
        px, pz = float(x), float(z)
        for _ in range(max_iter):
            collided = False
            for wall in self.walls:
                if wall.collides_with_cylinder(px, pz, feet_y, height, radius):
                    px, pz = wall.resolve_horizontal_circle(px, pz, radius)
                    collided = True
            if not collided:
                break
        return px, pz

    def resolve_body_movement(self, start, end, radius=0.5, height=1.5):
        """Swept horizontal movement for a body from feet to head.

        ``start``/``end`` are the entity's position (feet + height, i.e. the
        player eye/body top).  The full vertical body is tested, so a jump
        cannot slip into a wall until the feet clear its top.
        """
        start = numpy.asarray(start, dtype=float).copy()
        end = numpy.asarray(end, dtype=float)

        def blocked(point):
            return self.collides_with_body(
                point[0], point[2], point[1] - height, height, radius)

        delta = end - start
        length = float(numpy.linalg.norm(delta))
        if length < 1e-9:
            x, z = self.resolve_body_collision(
                start[0], start[2], start[1] - height, height, radius)
            return numpy.array([x, start[1], z], dtype=float)
        step = max(0.05, min(0.2, max(float(radius), 0.05)))
        substeps = max(1, int(math.ceil(length / step)))
        stride = delta / substeps
        position = start
        for _ in range(substeps):
            target = position + stride
            if not blocked(target):
                position = target
                continue
            moved = False
            for axis in (0, 2):
                trial = position.copy()
                trial[axis] = target[axis]
                if not blocked(trial):
                    position = trial
                    moved = True
                    break
            if moved:
                continue
            x, z = self.resolve_body_collision(
                target[0], target[2], target[1] - height, height, radius)
            resolved = numpy.array([x, target[1], z], dtype=float)
            if not blocked(resolved):
                travelled = float(numpy.linalg.norm(
                    resolved[[0, 2]] - position[[0, 2]]))
                if travelled <= float(numpy.linalg.norm(stride[[0, 2]])) * 1.6 + 1e-6:
                    position = resolved
        return position

    def projectile_wall_hit(self, start, end, radius=0.1):
        """First wall and exact impact point touched by a projectile segment."""
        if not self.walls:
            return None
        start = numpy.asarray(start, dtype=float)
        end = numpy.asarray(end, dtype=float)
        delta = end - start
        length = float(numpy.linalg.norm(delta))
        if length < 1e-9:
            for wall in self.walls:
                if wall.collides_with_point(end, radius):
                    return wall, end.copy()
            return None
        step = max(0.05, min(0.2, max(float(radius), 0.05)))
        samples = max(1, int(math.ceil(length / step)))
        previous = start
        for index in range(1, samples + 1):
            point = start + delta * (index / samples)
            hit_wall = None
            for wall in self.walls:
                if wall.collides_with_point(point, radius):
                    hit_wall = wall
                    break
            if hit_wall is not None:
                low = previous.copy()
                high = point.copy()
                for _ in range(10):
                    middle = (low + high) * 0.5
                    if hit_wall.collides_with_point(middle, radius):
                        high = middle
                    else:
                        low = middle
                return hit_wall, (low + high) * 0.5
            previous = point
        return None

    def damage_wall(self, wall, impact_point, damage):
        """Damage/remove a wall from a combat projectile hit."""
        if wall not in self.walls:
            return 'ignored'
        threshold = getattr(self, 'destroy_damage', WALL_DESTROY_DAMAGE)
        max_hits = getattr(self, 'crack_hits', WALL_CRACK_HITS)
        result = wall.apply_projectile_hit(
            impact_point, damage, threshold, max_hits)
        if result == 'destroyed':
            try:
                self.walls.remove(wall)
            except ValueError:
                pass
            self._release_wall_mesh(wall)
            logging.info("Wall destroyed by projectile (level=%s)", wall.level)
        return result

    def _segment_hits_wall(self, wall, start, end, radius):
        delta = end - start
        length = float(numpy.linalg.norm(delta))
        if length < 1e-9:
            return wall.collides_with_point(end, radius)
        step = max(0.05, min(0.2, max(float(radius), 0.05)))
        samples = max(1, int(math.ceil(length / step)))
        for index in range(1, samples + 1):
            if wall.collides_with_point(start + delta * (index / samples), radius):
                return True
        return False

    def segment_blocked(self, start, end, radius=0.1):
        """True when the straight segment touches any wall.

        Samples the segment finely enough that a fast projectile or mob cannot
        tunnel through a thin slab between two frames.
        """
        if not self.walls:
            return False
        start = numpy.asarray(start, dtype=float)
        end = numpy.asarray(end, dtype=float)
        return any(self._segment_hits_wall(wall, start, end, radius)
                   for wall in self.walls)

    def find_blocking_wall(self, start, end, radius=0.5):
        """Return the first wall hit by the segment, or ``None``."""
        if not self.walls:
            return None
        start = numpy.asarray(start, dtype=float)
        end = numpy.asarray(end, dtype=float)
        for wall in self.walls:
            if self._segment_hits_wall(wall, start, end, radius):
                return wall
        return None

    def resolve_movement(self, start, end, radius=0.5):
        """Move a circle from ``start`` to ``end`` without entering walls.

        The motion is subdivided, so even a large frame step cannot tunnel.
        When the direct step is blocked the mover slides along the nearest
        free world axis, which lets entities skirt a wall instead of crossing
        it.
        """
        start = numpy.asarray(start, dtype=float).copy()
        end = numpy.asarray(end, dtype=float)
        delta = end - start
        length = float(numpy.linalg.norm(delta))
        if length < 1e-9:
            return self.resolve_collision(start, radius)
        step = max(0.05, min(0.2, max(float(radius), 0.05)))
        substeps = max(1, int(math.ceil(length / step)))
        stride = delta / substeps
        position = start
        for _ in range(substeps):
            target = position + stride
            if not self.collides_with_point(target, radius):
                position = target
                continue
            moved = False
            # Try each horizontal axis separately (slide along the wall).
            for axis in (0, 2):
                trial = position.copy()
                trial[axis] = target[axis]
                if not self.collides_with_point(trial, radius):
                    position = trial
                    moved = True
                    break
            if moved:
                continue
            # Last resort: resolve the blocked point and accept it only when
            # it stays on the same side (prevents snapping through a slab).
            resolved = self.resolve_collision(target, radius)
            if not self.collides_with_point(resolved, radius):
                travelled = numpy.linalg.norm(resolved[[0, 2]] - position[[0, 2]])
                if travelled <= float(numpy.linalg.norm(stride[[0, 2]])) * 1.6 + 1e-6:
                    position = resolved
        return position

    def support_height_at(self, x, z, feet_y=None, tolerance=0.02):
        """Highest walkable wall top at ``(x, z)`` below the given feet.

        ``feet_y`` is the entity's foot height *before* applying this frame's
        vertical step.  Passing it prevents a wall top from teleporting an
        entity upward when it is still beside/below the slab, while still
        catching a fall from above (the usual "jump onto the wall" case).
        """
        best = None
        for wall in self.walls:
            top = wall.top_height_at(x, z)
            if top is None:
                continue
            if feet_y is not None and top > float(feet_y) + tolerance:
                continue
            if best is None or top > best:
                best = top
        return best

    def projectile_hit(self, point, radius=0.15):
        """True when a building projectile touches terrain, a house or a wall."""
        py = float(point[1])
        if py <= get_height(float(point[0]), float(point[2])):
            return True
        if self.house_manager is not None:
            try:
                if self.house_manager.collides_with_point(
                        (float(point[0]), py, float(point[2])), 0.5):
                    return True
            except (TypeError, ValueError):
                pass
        return self.collides_with_point(point, radius)

    # ------------------------------------------------------------------ drawing
    @staticmethod
    def _wall_colors(level):
        t = max(0.0, min(1.0, (float(level) - BUILDING_UNLOCK_LEVEL) / 60.0))
        color = numpy.array([0.24, 0.60, 0.95], dtype=numpy.float32) * (1.0 - t) \
            + numpy.array([0.95, 0.72, 0.30], dtype=numpy.float32) * t
        glow = numpy.array([0.36, 0.90, 1.00], dtype=numpy.float32) * (1.0 - t) \
            + numpy.array([1.00, 0.76, 0.30], dtype=numpy.float32) * t
        mortar = numpy.array([0.035, 0.075, 0.115], dtype=numpy.float32)
        return color, glow, mortar

    def _set_crack_uniforms(self, wall):
        cracks = getattr(wall, 'cracks', ()) or ()
        count = min(len(cracks), WALL_MAX_CRACK_MARKS)
        self.shader.set_int("uCrackCount", count)
        for index in range(WALL_MAX_CRACK_MARKS):
            if index < count:
                s, h = cracks[index]
                value = numpy.array([float(s), float(h)], dtype=numpy.float32)
            else:
                value = numpy.zeros(2, dtype=numpy.float32)
            self.shader.set_vec2(f"uCracks[{index}]", value)

    def draw(self, view, projection, light_dir, light_intensity, camera_pos):
        if not self.walls:
            return

        cull_was_on = glIsEnabled(GL_CULL_FACE)
        try:
            depth_mask = bool(glGetBooleanv(GL_DEPTH_WRITEMASK))
        except Exception:
            depth_mask = True

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        glDisable(GL_CULL_FACE)

        self.shader.use()
        self.shader.set_mat4("uView", view)
        self.shader.set_mat4("uProjection", projection)
        self.shader.set_vec3("uLightDir", numpy.asarray(light_dir, dtype=numpy.float32))
        self.shader.set_float("uLightIntensity", float(light_intensity))
        self.shader.set_vec3("uCameraPos", numpy.asarray(camera_pos, dtype=numpy.float32))
        self.shader.set_float("uTime", self.elapsed)
        self.shader.set_float("uAlpha", 0.78)

        cam = numpy.asarray(camera_pos, dtype=float)
        order = sorted(
            self.walls,
            key=lambda wall: float(numpy.dot(cam - numpy.array(wall.center),
                                             cam - numpy.array(wall.center))),
            reverse=True,
        )
        identity = numpy.eye(4, dtype=numpy.float32)
        self.shader.set_mat4("uModel", identity)
        for wall in order:
            mesh = self._get_wall_mesh(wall)
            vao, _vbo, _ebo, index_count = mesh
            color, glow, mortar = self._wall_colors(wall.level)
            self.shader.set_vec3("uWallSize", numpy.array(
                [wall.width, wall.height, wall.thickness], dtype=numpy.float32))
            self.shader.set_vec3("uColor", color)
            self.shader.set_vec3("uGlowColor", glow)
            self.shader.set_vec3("uMortarColor", mortar)
            self.shader.set_float("uLevel", float(wall.level))
            self._set_crack_uniforms(wall)
            glBindVertexArray(vao)
            glDrawElements(GL_TRIANGLES, index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

        glDepthMask(GL_TRUE if depth_mask else GL_FALSE)
        glDisable(GL_BLEND)
        if cull_was_on:
            glEnable(GL_CULL_FACE)

    # ------------------------------------------------------------------ storage
    def _load_walls(self):
        if self.serializer is None:
            return
        loader = getattr(self.serializer, 'load_walls', None)
        if not callable(loader):
            return
        try:
            saved = loader() or []
        except Exception as err:  # pragma: no cover - defensive
            logging.error("Failed to load walls: %s", err)
            return
        # Work on the newest records only: older entries would be dropped by
        # the wall cap anyway, so there is no need to build their meshes or
        # collision profiles during startup.
        saved = list(saved)[-self.max_walls:]
        seen = set()
        for data in saved:
            try:
                signature = (
                    round(float(data.get('x', 0.0)), 2),
                    round(float(data.get('z', 0.0)), 2),
                    round(float(data.get('yaw', 0.0)), 3),
                    round(float(data.get('width', 0.0)), 2),
                    round(float(data.get('height', 0.0)), 2),
                )
                if signature in seen:
                    continue
                seen.add(signature)
                self.walls.append(Wall.from_dict(data))
            except Exception as err:  # pragma: no cover - defensive
                logging.error("Skipping bad wall record: %s", err)
        if len(self.walls) > self.max_walls:
            self.walls = self.walls[-self.max_walls:]
        self.clear_spawn_walls()
        if self.walls:
            logging.info("Restored %s built walls", len(self.walls))

    def shutdown(self):
        if self.serializer is not None:
            saver = getattr(self.serializer, 'save_walls', None)
            if callable(saver):
                try:
                    saver([wall.to_dict() for wall in self.walls])
                except Exception as err:  # pragma: no cover - defensive
                    logging.error("Failed to save walls: %s", err)
        for wall in list(self.walls):
            self._release_wall_mesh(wall)
        self.walls.clear()
