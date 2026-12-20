import numpy
import math
import random
import ctypes
import logging

from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader

from camera import get_height
from shaders.shader import Shader
from shaders.health_bar_shdr import HEALTH_BAR_VERTEX, HEALTH_BAR_FRAGMENT
from shaders.ammo_shdr import PARTICLE_AMMO_EXPLOSION_VERTEX_SHADER_SRC, PARTICLE_AMMO_EXPLOSION_FRAGMENT_SHADER_SRC
from shaders.mob_shdr import MOB_VERTEX_SHADER_SRC, MOB_FRAGMENT_SHADER_SRC
from loot_types import LOOT_TYPES
from health_bar import HealthBar

from media.sounds import Groan


DEFAULT_PLAYER_RADIUS = 0.6
DEFAULT_MOB_RADIUS = 0.6
#: The player spawn area is cleared out to this many mob radii.
SPAWN_CLEAR_RADIUS_MULTIPLIER = 4.0
#: Hard cap on simultaneously simulated mobs.  Saved chunks can otherwise
#: accumulate huge duplicate populations and stall the first frame.
MAX_ACTIVE_MOBS = 30
GOLDEN_ANGLE = 2.399963229728653


def _mob_collision_radius(mob):
    """Collision radius of a mob, with a safe fallback for custom mobs."""
    try:
        radius = float(getattr(mob, 'collision_radius', DEFAULT_MOB_RADIUS))
    except (TypeError, ValueError):
        radius = DEFAULT_MOB_RADIUS
    if not math.isfinite(radius) or radius < 0.0:
        radius = DEFAULT_MOB_RADIUS
    return radius


def _mob_ground_offset(mob):
    try:
        offset = float(getattr(mob, 'ground_offset', 0.5))
    except (TypeError, ValueError):
        offset = 0.5
    if not math.isfinite(offset):
        offset = 0.5
    return offset


def _place_mob_on_ground(mob):
    """Keep a mob's origin at its configured height above the terrain."""
    mob.position[1] = (get_height(mob.position[0], mob.position[2])
                       + _mob_ground_offset(mob))


def get_aimed_mob(camera, mob_manager, max_distance=50.0):
    """Return the closest mob intersected by the camera's forward ray."""
    origin = camera.position
    direction = camera.front
    best_mob = None
    best_dist = max_distance + 1.0
    for mobs in mob_manager.active_mobs.values():
        for mob in mobs:
            if not mob.is_alive():
                continue
            center = mob.position
            radius = 0.5
            oc = origin - center
            a = numpy.dot(direction, direction)
            b = 2.0 * numpy.dot(oc, direction)
            c = numpy.dot(oc, oc) - radius * radius
            disc = b*b - 4*a*c
            if disc >= 0:
                t = (-b - math.sqrt(disc)) / (2*a)
                if 0 < t < best_dist:
                    best_dist = t
                    best_mob = mob
    return best_mob


class Particle:
    __slots__ = ('position', 'life', 'color')
    def __init__(self, position, color=(1.0, 0.6, 0.2)):
        self.position = numpy.array(position, dtype=float)
        self.life = 1.0
        self.color = numpy.asarray(color, dtype=numpy.float32)


class FlyingPart:
    __slots__ = ('start_pos', 'target_pos', 'mesh_type', 'scale', 'lifetime', 'elapsed', 'position')
    def __init__(self, pos, direction, mesh_type, scale, lifetime=2.0):
        self.start_pos = numpy.array(pos, dtype=float)
        self.position = self.start_pos.copy()
        self.mesh_type = mesh_type
        self.scale = scale
        self.lifetime = lifetime
        self.elapsed = 0.0

        # Guard against zero direction
        if numpy.linalg.norm(direction) < 0.01:
            direction = numpy.array([1.0, 0.0, 0.0])
        else:
            direction = direction / numpy.linalg.norm(direction)

        # Move at most 1.0 units (about the size of the part)
        horiz_distance = min(1.0, max(scale[0], scale[2]) * 0.8)
        horiz_offset = direction * horiz_distance
        target_x = self.start_pos[0] + horiz_offset[0]
        target_z = self.start_pos[2] + horiz_offset[2]
        target_y = get_height(target_x, target_z) + 0.2   # rest on ground
        self.target_pos = numpy.array([target_x, target_y, target_z])

    def update(self, dt, terrain_func=get_height):
        self.elapsed += dt
        if self.elapsed >= self.lifetime:
            return False
        t = self.elapsed / self.lifetime
        # Linear interpolation – smooth enough
        self.position = self.start_pos + (self.target_pos - self.start_pos) * t
        return True

    def get_model_matrix(self):
        mat = numpy.eye(4, dtype=numpy.float32)
        mat[0, 3] = self.position[0]
        mat[1, 3] = self.position[1]
        mat[2, 3] = self.position[2]
        mat[0, 0] = self.scale[0]
        mat[1, 1] = self.scale[1]
        mat[2, 2] = self.scale[2]
        return mat


class Mob:

    # --- extension points -------------------------------------------------
    #: Registry of mob subclasses used by :meth:`from_dict`.
    MOB_TYPES = {}

    #: Height of the mob origin above the terrain.
    ground_offset = 0.5
    #: Offset of the health bar above the mob origin.
    health_bar_offset = 1.2
    #: Logical body size used to derive building-wall dimensions.
    body_width = 1.25
    body_thickness = 1.05
    body_height = 1.05
    #: Mob level; elite mobs are level 30 or higher.
    level = 1

    #: Sounds instantiated per mob (``None`` disables the slot).
    SOUND_DIE_CLASS = Groan
    SOUND_ATTACK_CLASS = None
    SOUND_IDLE_CLASS = None
    #: Generated sound buffers are shared between mobs of the same type.
    SOUND_CACHE = {}

    #: Death effect flags consumed by :meth:`MobManager.dismantle_mob`.
    death_shatters = True
    death_particle_color = (1.0, 0.6, 0.2)
    death_particle_count = 20
    #: Colour of the sparks emitted when the mob is hit.
    hit_particle_color = (1.0, 0.6, 0.2)

    @classmethod
    def register_type(cls, npc_type, mob_class):
        """Register a mob subclass so it can be restored from a save game."""
        Mob.MOB_TYPES[npc_type] = mob_class

    @classmethod
    def _get_sound(cls, npc_type, slot, sound_class):
        if sound_class is None:
            return None
        key = (npc_type, slot, sound_class)
        if key not in Mob.SOUND_CACHE:
            Mob.SOUND_CACHE[key] = sound_class()
        return Mob.SOUND_CACHE[key]

    def __init__(self, position, chunk_cx, chunk_cz, collision_radius = 0.6,
                 speed=1.5, follow_range=8.0, attack_range=2.0, damage=5, npc_type="basic"):
        self.position = numpy.array(position, dtype=float)
        self.chunk_cx = chunk_cx
        self.chunk_cz = chunk_cz
        self.collision_radius = collision_radius
        self.speed = speed
        self.follow_range = follow_range
        self.attack_range = attack_range
        self.damage = damage
        self.npc_type = npc_type
        self.max_health = 50
        self.health = self.max_health
        self.attack_cooldown = 0.0
        self.loot_type = None
        self.age = 0.0
        self.yaw = 0.0
        # Set by MobManager so the mob can steer around houses and walls.
        self.wall_manager = None
        self.house_manager = None

        self.sound_die = self._get_sound(npc_type, 'die', self.SOUND_DIE_CLASS)
        self.sound_attack = self._get_sound(npc_type, 'attack', self.SOUND_ATTACK_CLASS)
        self.sound_idle = self._get_sound(npc_type, 'idle', self.SOUND_IDLE_CLASS)
        self.idle_timer = random.uniform(5.0, 12.0)

    def _blocked_candidate(self, candidate, radius=None):
        """Whether moving from the current position to ``candidate`` hits an obstacle."""
        if radius is None:
            radius = self.collision_radius
        if self.wall_manager is not None:
            checker = getattr(self.wall_manager, 'segment_blocked', None)
            try:
                if callable(checker):
                    if checker(self.position, candidate, radius):
                        return True
                elif self.wall_manager.collides_with_point(candidate, radius):
                    return True
            except (TypeError, ValueError):
                pass
        if self.house_manager is not None:
            try:
                if self.house_manager.collides_with_point(candidate, radius):
                    return True
            except (TypeError, ValueError):
                pass
        return False

    def _wall_detour(self, dx, dz, step):
        """Tangent move toward the nearest open end of a blocking wall."""
        wall_manager = self.wall_manager
        finder = getattr(wall_manager, 'find_blocking_wall', None)
        if not callable(finder):
            return None
        length = math.hypot(dx, dz)
        if length < 1e-6:
            return None
        # Only the next step needs to be tested; that is much cheaper than
        # sampling the full line to the player for every stuck mob.
        direct_candidate = self.position + numpy.array(
            [dx / length, 0.0, dz / length]) * step
        direct_candidate[1] = (get_height(direct_candidate[0], direct_candidate[2])
                               + self.ground_offset)
        try:
            wall = finder(self.position, direct_candidate, self.collision_radius)
        except (TypeError, ValueError):
            return None
        if wall is None:
            return None
        try:
            local_x, _ = wall._to_local(self.position)
        except (AttributeError, TypeError, ValueError):
            return None
        if abs(local_x) < 0.35:
            player_pos = self.position + numpy.array([dx, 0.0, dz])
            try:
                player_local_x, _ = wall._to_local(player_pos)
            except (AttributeError, TypeError, ValueError):
                player_local_x = 0.0
            sign = 1.0 if player_local_x >= 0.0 else -1.0
        else:
            sign = 1.0 if local_x >= 0.0 else -1.0
        # World direction of the wall's width axis, signed toward the nearer
        # end of the slab.
        tangent = numpy.asarray(wall.u, dtype=float) * sign
        move = tangent * step
        candidate = self.position + move
        candidate[1] = get_height(candidate[0], candidate[2]) + self.ground_offset
        if not self._blocked_candidate(candidate):
            return move
        return None

    def _steer_around(self, dx, dz, dt):
        """Pick a clear move toward the player, going around walls if needed."""
        step = self.speed * dt
        if step <= 0.0:
            return numpy.zeros(3)
        base_angle = math.atan2(dx, dz)
        direct = numpy.array([math.sin(base_angle), 0.0,
                              math.cos(base_angle)]) * step
        direct_candidate = self.position + direct
        direct_candidate[1] = (get_height(direct_candidate[0], direct_candidate[2])
                               + self.ground_offset)
        if not self._blocked_candidate(direct_candidate):
            return direct

        # A wall between the mob and the player: follow the wall face toward
        # its closest end instead of pushing into it forever.
        detour = self._wall_detour(dx, dz, step)
        if detour is not None:
            return detour

        # Fallback for houses/other round obstacles: progressively wider
        # detours around the blocked direction.
        angle_offsets = (0.35, -0.35, 0.70, -0.70, 1.05, -1.05,
                         1.45, -1.45, math.pi * 0.5, -math.pi * 0.5)
        for offset in angle_offsets:
            angle = base_angle + offset
            move = numpy.array([math.sin(angle), 0.0, math.cos(angle)]) * step
            candidate = self.position + move
            candidate[1] = (get_height(candidate[0], candidate[2])
                            + self.ground_offset)
            if not self._blocked_candidate(candidate):
                return move
        return numpy.zeros(3)

    def update(self, dt, player_pos, phys_size):
        self.age += dt
        dx = player_pos[0] - self.position[0]
        dz = player_pos[2] - self.position[2]
        dist = math.hypot(dx, dz)
        if dist > 0.01:
            self.yaw = math.atan2(dx, dz)
        # Keep the mob outside the player's collision cylinder even when no
        # manager-level pass has run yet.  The exactly-coincident case gets a
        # defined direction instead of dividing by zero and staying fused.
        min_player_dist = (DEFAULT_PLAYER_RADIUS
                           + _mob_collision_radius(self))
        if dist < min_player_dist:
            if dist > 1e-9:  # push away from player
                push_dir_x = -dx / dist
                push_dir_z = -dz / dist
            else:
                push_dir_x, push_dir_z = 1.0, 0.0
            self.position[0] = player_pos[0] + push_dir_x * min_player_dist
            self.position[2] = player_pos[2] + push_dir_z * min_player_dist
            new_cx = int(self.position[0] // phys_size)
            new_cz = int(self.position[2] // phys_size)
            _place_mob_on_ground(self)
            return new_cx, new_cz
        if dist < (self.follow_range * 1.5) and dist > 0.5:
            move = self._steer_around(dx, dz, dt)
            if numpy.linalg.norm(move) > 1e-9:
                new_pos = self.position + move
                new_pos[1] = get_height(new_pos[0], new_pos[2]) + self.ground_offset
                self.position = new_pos
        new_cx = int(self.position[0] // phys_size)
        new_cz = int(self.position[2] // phys_size)
        return new_cx, new_cz

    def to_dict(self):
        return {
            'pos_x': self.position[0], 'pos_y': self.position[1], 'pos_z': self.position[2],
            'yaw': self.yaw,
            'npc_type': self.npc_type, 'speed': self.speed,
            'follow_range': self.follow_range, 'attack_range': self.attack_range,
            'damage': self.damage, 'health': self.health, 'max_health': self.max_health,
            'level': int(getattr(self, 'level', 1)),
            'collision_radius': float(self.collision_radius),
        }

    @classmethod
    def from_dict(cls, data, chunk_cx, chunk_cz):
        npc_type = data.get('npc_type', 'basic')
        mob_class = Mob.MOB_TYPES.get(npc_type, cls)
        mob_kwargs = {
            'position': (data['pos_x'], data['pos_y'], data['pos_z']),
            'chunk_cx': chunk_cx, 'chunk_cz': chunk_cz,
            'speed': data.get('speed', 2.5),
            'follow_range': data.get('follow_range', 15.0),
            'attack_range': data.get('attack_range', 2.0),
            'damage': data.get('damage', 10),
            'npc_type': npc_type,
        }
        if 'collision_radius' in data:
            mob_kwargs['collision_radius'] = data['collision_radius']
        mob = mob_class(**mob_kwargs)
        mob.health = data.get('health', mob.max_health)
        mob.max_health = data.get('max_health', mob.max_health)
        mob.yaw = data.get('yaw', 0.0)
        mob.level = max(int(getattr(mob_class, 'MIN_LEVEL', 1)),
                        int(data.get('level', getattr(mob, 'level', 1))))
        mob.damage = data.get('damage', mob.damage)
        return mob

    def create_loot(self, position, player=None):
        """Create this mob's loot pickup (``None`` when it has none)."""
        if self.loot_type is None:
            return None
        return self.loot_type(position=position)

    def take_damage(self, amount):
        self.health -= amount
        return self.health <= 0

    def attack_enemy(self, enemy, dt):
        if self.attack_cooldown > 0:
            self.attack_cooldown -= dt
            return False
        dx = enemy.position[0] - self.position[0]
        dz = enemy.position[2] - self.position[2]
        dist_sq = dx*dx + dz*dz
        if dist_sq < self.attack_range * self.attack_range:
            enemy.take_damage(self.damage)
            self.attack_cooldown = 1.0
            return True
        return False

    def is_alive(self):
        return self.health > 0


class MobModel:
    def __init__(self, shader: Shader):
        self.shader = shader
        # Build low‑poly sphere and pyramid VAOs (once)
        self.sphere_vao, self.sphere_index_count = self._build_sphere(radius=0.5, stacks=6, slices=8)
        self.pyramid_vao, self.pyramid_index_count = self._build_pyramid()
        # Simple cube VAO for distant mobs (LOD)
        self.cube_vao, self.cube_index_count = self._build_cube()

    def _build_sphere(self, radius, stacks, slices):
        """Low‑poly UV sphere with normals."""
        vertices = []
        indices = []
        for i in range(stacks + 1):
            theta = math.pi * i / stacks
            sin_theta = math.sin(theta)
            cos_theta = math.cos(theta)
            for j in range(slices + 1):
                phi = 2 * math.pi * j / slices
                x = radius * sin_theta * math.cos(phi)
                y = radius * cos_theta
                z = radius * sin_theta * math.sin(phi)
                nx, ny, nz = x / radius, y / radius, z / radius
                vertices.extend([x, y, z, nx, ny, nz])
        for i in range(stacks):
            for j in range(slices):
                first = i * (slices + 1) + j
                second = first + slices + 1
                indices.extend([first, second, first+1, second, second+1, first+1])
        vertices = numpy.array(vertices, dtype=numpy.float32)
        indices = numpy.array(indices, dtype=numpy.uint32)
        vao, vbo, ebo = glGenVertexArrays(1), glGenBuffers(1), glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6*4, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6*4, ctypes.c_void_p(3*4))
        glEnableVertexAttribArray(1)
        glBindVertexArray(0)
        return vao, len(indices)

    def _build_pyramid(self):
        """Square‑based pyramid (apex at +Y) – unchanged."""
        v = [
            -0.5, 0.0, -0.5,  0.0, -1.0, 0.0,
             0.5, 0.0, -0.5,  0.0, -1.0, 0.0,
             0.5, 0.0,  0.5,  0.0, -1.0, 0.0,
            -0.5, 0.0,  0.5,  0.0, -1.0, 0.0,
             0.0, 0.5,  0.0,  0.0,  1.0, 0.0,
        ]
        indices = [
            0,1,4, 1,2,4, 2,3,4, 3,0,4,
            0,2,1, 0,3,2
        ]
        vertices = numpy.array(v, dtype=numpy.float32)
        indices = numpy.array(indices, dtype=numpy.uint32)
        vao, vbo, ebo = glGenVertexArrays(1), glGenBuffers(1), glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6*4, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6*4, ctypes.c_void_p(3*4))
        glEnableVertexAttribArray(1)
        glBindVertexArray(0)
        return vao, len(indices)

    def _build_cube(self):
        """Simple cube for distant LOD."""
        vertices = numpy.array([
            -0.5,-0.5, 0.5,  0,0,1,
             0.5,-0.5, 0.5,  0,0,1,
             0.5, 0.5, 0.5,  0,0,1,
            -0.5, 0.5, 0.5,  0,0,1,
            -0.5,-0.5,-0.5,  0,0,-1,
             0.5,-0.5,-0.5,  0,0,-1,
             0.5, 0.5,-0.5,  0,0,-1,
            -0.5, 0.5,-0.5,  0,0,-1,
            -0.5,-0.5,-0.5, -1,0,0,
            -0.5,-0.5, 0.5, -1,0,0,
            -0.5, 0.5, 0.5, -1,0,0,
            -0.5, 0.5,-0.5, -1,0,0,
             0.5,-0.5,-0.5,  1,0,0,
             0.5,-0.5, 0.5,  1,0,0,
             0.5, 0.5, 0.5,  1,0,0,
             0.5, 0.5,-0.5,  1,0,0,
            -0.5, 0.5,-0.5,  0,1,0,
             0.5, 0.5,-0.5,  0,1,0,
             0.5, 0.5, 0.5,  0,1,0,
            -0.5, 0.5, 0.5,  0,1,0,
            -0.5,-0.5,-0.5,  0,-1,0,
             0.5,-0.5,-0.5,  0,-1,0,
             0.5,-0.5, 0.5,  0,-1,0,
            -0.5,-0.5, 0.5,  0,-1,0,
        ], dtype=numpy.float32)
        indices = numpy.array([
            0,1,2, 0,2,3, 4,5,6, 4,6,7, 8,9,10, 8,10,11,
            12,13,14, 12,14,15, 16,17,18, 16,18,19, 20,21,22, 20,22,23
        ], dtype=numpy.uint32)
        vao, vbo, ebo = glGenVertexArrays(1), glGenBuffers(1), glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6*4, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6*4, ctypes.c_void_p(3*4))
        glEnableVertexAttribArray(1)
        glBindVertexArray(0)
        return vao, len(indices)

    def draw(self, mob, view, projection, light_dir, light_intensity, camera_pos):
        """Draw mob with LOD and frustum culling."""
        # Frustum culling (simple sphere test)
        center = mob.position
        radius = 0.8  # approximate bounding sphere
        # Get view frustum planes from view-projection matrix (simplified)
        vp = projection @ view
        # Test if sphere is in front of near plane (z < 0 in clip space)
        # For simplicity, just check distance from camera
        dist = numpy.linalg.norm(camera_pos - center)
        if dist > 60:  # beyond draw distance
            return

        # LOD: use cube for distant mobs (>30 units)
        use_cube = dist > 30.0

        glUseProgram(self.shader.program)
        self.shader.set_mat4("uView", view)
        self.shader.set_mat4("uProjection", projection)
        self.shader.set_vec3("uLightDir", light_dir)
        self.shader.set_float("uLightIntensity", light_intensity)

        def build_model(pos, scale, rot_deg=0.0):
            mat = numpy.eye(4, dtype=numpy.float32)
            mat[0,3], mat[1,3], mat[2,3] = pos
            mat[0,0], mat[1,1], mat[2,2] = scale
            if rot_deg != 0.0:
                rad = math.radians(rot_deg)
                c, s = math.cos(rad), math.sin(rad)
                rot = numpy.array([
                    [c, 0, s, 0],
                    [0, 1, 0, 0],
                    [-s, 0, c, 0],
                    [0, 0, 0, 1]
                ], dtype=numpy.float32)
                mat = rot @ mat
            return mat

        if use_cube:
            glBindVertexArray(self.cube_vao)
            self.current_index_count = self.cube_index_count
            # Draw a single cube (body only) for distant mobs
            body_pos = mob.position + numpy.array([0.0, 0.3, 0.0])
            self.shader.set_mat4("uModel", build_model(body_pos, (0.8, 0.8, 0.8)))
            glDrawElements(GL_TRIANGLES, self.current_index_count, GL_UNSIGNED_INT, None)
        else:
            # Full detail: sphere for body/head/legs, pyramid for nose/tail
            glBindVertexArray(self.sphere_vao)
            self.current_index_count = self.sphere_index_count

            # Body
            body_pos = mob.position + numpy.array([0.0, 0.2, 0.0])
            self.shader.set_mat4("uModel", build_model(body_pos, (0.8, 0.6, 0.8)))
            glDrawElements(GL_TRIANGLES, self.current_index_count, GL_UNSIGNED_INT, None)

            # Head
            head_pos = mob.position + numpy.array([0.0, 0.5, 0.5])
            self.shader.set_mat4("uModel", build_model(head_pos, (0.5, 0.5, 0.5)))
            glDrawElements(GL_TRIANGLES, self.current_index_count, GL_UNSIGNED_INT, None)

            # Legs (4 ellipsoids)
            leg_scale = (0.3, 0.2, 0.3)
            leg_offsets = [(-0.4, 0.0, -0.5), (0.4, 0.0, -0.5), (-0.4, 0.0, 0.5), (0.4, 0.0, 0.5)]
            for off in leg_offsets:
                leg_pos = mob.position + numpy.array([off[0], 0.0, off[2]])
                self.shader.set_mat4("uModel", build_model(leg_pos, leg_scale))
                glDrawElements(GL_TRIANGLES, self.current_index_count, GL_UNSIGNED_INT, None)

            # Nose (pyramid)
            glBindVertexArray(self.pyramid_vao)
            self.current_index_count = self.pyramid_index_count
            nose_pos = mob.position + numpy.array([0.0, 0.5, 0.85])
            self.shader.set_mat4("uModel", build_model(nose_pos, (0.2, 0.2, 0.3)))
            glDrawElements(GL_TRIANGLES, self.current_index_count, GL_UNSIGNED_INT, None)

            # Tail (pyramid)
            tail_pos = mob.position + numpy.array([0.0, 0.2, -0.7])
            self.shader.set_mat4("uModel", build_model(tail_pos, (0.2, 0.15, 0.4), rot_deg=180))
            glDrawElements(GL_TRIANGLES, self.current_index_count, GL_UNSIGNED_INT, None)

        glBindVertexArray(0)


class MobManager:
    def __init__(self, player, chunk_manager, chunk_size=32, spacing=1.0, loot_manager=None,
                 house_manager=None, building_manager=None):
        self.player = player
        self.chunk_manager = chunk_manager
        self.serializer = chunk_manager.serializer
        self.chunk_size = chunk_size
        self.spacing = spacing
        self.phys_size = (chunk_size - 1) * spacing
        self.active_mobs = {}
        self.loaded_chunks = set()
        self.pending_mobs = {}
        self.loot_manager = loot_manager
        self.house_manager = house_manager
        self.building_manager = building_manager
        # The spawn point stays fixed for the lifetime of this manager even
        # while the player walks around (and the camera/player position moves).
        try:
                self.spawn_position = numpy.array(player.position, dtype=float)
        except (TypeError, ValueError):
            self.spawn_position = numpy.zeros(3, dtype=float)
        self._spawn_area_cleared = False
        try:
            self.max_mobs = max(1, int(self.player.config.get('max_mobs', MAX_ACTIVE_MOBS)))
        except (AttributeError, TypeError, ValueError):
            self.max_mobs = MAX_ACTIVE_MOBS

        # Mob models, keyed by npc_type.  Importing the wraith/elite modules
        # registers their classes in Mob.MOB_TYPES as a side effect.
        from mob_wraith import Wraith, WraithModel
        from mob_elite import Elite, EliteModel

        self.wraith_class = Wraith
        self.elite_class = Elite
        self.mob_model = MobModel(Shader(MOB_VERTEX_SHADER_SRC, MOB_FRAGMENT_SHADER_SRC))
        self.wraith_model = WraithModel()
        self.elite_model = EliteModel()
        self.mob_models = {
            'basic': self.mob_model,
            'wraith': self.wraith_model,
            'elite': self.elite_model,
        }

        # Expose VAOs for parts drawing
        self.sphere_vao = self.mob_model.sphere_vao
        self.sphere_index_count = self.mob_model.sphere_index_count
        self.pyramid_vao = self.mob_model.pyramid_vao
        self.pyramid_index_count = self.mob_model.pyramid_index_count
        self.dead_parts = [] # list of FlyingPart objects

        # Particle system
        self.particles = []
        self.particle_shader = Shader(PARTICLE_AMMO_EXPLOSION_VERTEX_SHADER_SRC, PARTICLE_AMMO_EXPLOSION_FRAGMENT_SHADER_SRC)
        self.particle_vao = glGenVertexArrays(1)
        self.particle_vbo = glGenBuffers(1)
        glBindVertexArray(self.particle_vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.particle_vbo)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 12, None)
        glEnableVertexAttribArray(0)
        glBindVertexArray(0)

        self.health_bar = HealthBar()

    def draw_health_bars(self, view, proj, camera_pos):
        if not self.active_mobs:
            return
        for mobs in self.active_mobs.values():
            for mob in mobs:
                if not mob.is_alive():
                    continue
                dist = numpy.linalg.norm(camera_pos - mob.position)
                if dist > 40.0:
                    continue
                health_percent = mob.health / mob.max_health
                self.health_bar.draw(mob.position, health_percent, view, proj, camera_pos,
                                     y_offset=getattr(mob, 'health_bar_offset', 1.2))

    def _wraiths_unlocked(self):
        """Whether the player has unlocked free look in all directions.

        The camera becomes fully controllable at level 2, which is reached
        after the first 20 kills (``Player.add_kill`` levels up every 10
        kills).  Wraiths are gated behind that same milestone.
        """
        return getattr(self.player, 'level', 0) >= 2

    def _elites_unlocked(self):
        """Elites only spawn once the hero can learn the building skill."""
        config = getattr(self.player, 'config', {}) or {}
        try:
            gate = int(config.get('elite_spawn_min_player_level', 30))
        except (TypeError, ValueError):
            gate = 30
        return getattr(self.player, 'level', 0) >= gate

    def _filter_locked_mobs(self, mobs):
        """Drop monster types whose unlock milestone has not been reached.

        Spawn generation already checks the milestones, but chunks saved by
        an older build (or by a previous, now-reset player) can still contain
        wraith or elite entries.  Those must not be restored before their
        unlock level either.
        """
        allowed = []
        wraiths = self._wraiths_unlocked()
        elites = self._elites_unlocked()
        for mob in mobs:
            npc_type = getattr(mob, 'npc_type', 'basic')
            if npc_type == 'wraith' and not wraiths:
                continue
            if npc_type == 'elite' and not elites:
                continue
            allowed.append(mob)
        return allowed

    def _generate_mobs_for_chunk(self, cx, cz):
        world_min_x = cx * self.phys_size
        world_min_z = cz * self.phys_size
        world_max_x = world_min_x + self.phys_size
        world_max_z = world_min_z + self.phys_size
        count = random.randint(0, 1)

        config = getattr(self.player, 'config', {}) or {}
        wraith_chance = float(config.get('wraith_spawn_chance', 0.35))
        elite_chance = float(config.get('elite_spawn_chance', 0.30))
        try:
            elite_min_level = max(30, int(config.get('elite_level_min', 30)))
        except (TypeError, ValueError):
            elite_min_level = 30
        wraith_unlocked = self._wraiths_unlocked()
        elite_unlocked = self._elites_unlocked()

        mobs = []
        for _ in range(count):
            x = random.uniform(world_min_x, world_max_x)
            z = random.uniform(world_min_z, world_max_z)
            y = get_height(x, z) + 0.5
            if elite_unlocked and random.random() < elite_chance:
                level = max(elite_min_level, int(getattr(self.player, 'level', 0)))
                mob = self.elite_class((x, y, z), cx, cz, level=level)
                mobs.append(mob)
                continue
            if wraith_unlocked and random.random() < wraith_chance:
                mob = self.wraith_class((x, y, z), cx, cz)
                mob.max_health = random.randint(60, 95)
                mob.health = mob.max_health
                mob.damage = random.randint(12, 22)
            else:
                mob = Mob((x, y, z), cx, cz)
                mob.max_health = random.randint(30, 80)
                mob.health = mob.max_health
                mob.damage = random.randint(8, 20)
            loot_keys = list(LOOT_TYPES.keys())
            if loot_keys:
                mob.loot_type = LOOT_TYPES[random.choice(loot_keys)]
            mobs.append(mob)
        return mobs

    def _get_spawn_position(self):
        """Return the fixed player spawn point of this manager."""
        spawn = getattr(self, 'spawn_position', None)
        if spawn is not None:
            return numpy.asarray(spawn, dtype=float)
        player = getattr(self, 'player', None)
        if player is not None:
            try:
                self.spawn_position = numpy.array(player.position, dtype=float)
                return self.spawn_position
            except (TypeError, ValueError):
                pass
        return numpy.zeros(3, dtype=float)

    @staticmethod
    def _relocate_mob_away_from_point(mob, point, target_distance, fallback_angle=0.0,
                                      direction=None):
        """Move a mob to ``target_distance`` horizontally from ``point``.

        Returns ``True`` only when the mob was inside that distance and had to
        be relocated.  A coincident mob gets a deterministic fallback direction
        instead of being left fused with the player.
        """
        dx = float(mob.position[0]) - float(point[0])
        dz = float(mob.position[2]) - float(point[2])
        dist = math.hypot(dx, dz)
        if dist >= target_distance:
            return False
        if direction is not None:
            nx, nz = direction
        elif dist > 1e-9:
            nx, nz = dx / dist, dz / dist
        else:
            nx, nz = math.cos(fallback_angle), math.sin(fallback_angle)
        length = math.hypot(nx, nz)
        if length < 1e-9:
            nx, nz = math.cos(fallback_angle), math.sin(fallback_angle)
        else:
            nx, nz = nx / length, nz / length
        mob.position[0] = float(point[0]) + nx * target_distance
        mob.position[2] = float(point[2]) + nz * target_distance
        _place_mob_on_ground(mob)
        return True

    def _clear_mobs_near_spawn(self, mobs, spawn=None, radius_multiplier=None):
        """Instantly relocate mobs inside the spawn area to its outer edge.

        Relocated mobs are spread around the ring instead of all being put on
        top of each other, so a crowded spawn cannot turn into a single stack
        of overlapping mobs just outside the cleared radius.
        """
        if radius_multiplier is None:
            radius_multiplier = SPAWN_CLEAR_RADIUS_MULTIPLIER
        if spawn is None:
            spawn = self._get_spawn_position()
        moved = 0
        occupied = []
        for index, mob in enumerate(mobs):
            radius = _mob_collision_radius(mob)
            clear_distance = radius * float(radius_multiplier)
            dx = float(mob.position[0]) - float(spawn[0])
            dz = float(mob.position[2]) - float(spawn[2])
            dist = math.hypot(dx, dz)
            if dist >= clear_distance:
                continue
            if dist > 1e-9:
                angle = math.atan2(dz, dx)
            else:
                angle = (index * GOLDEN_ANGLE) % math.tau
            direction = None
            for _ in range(16):
                nx, nz = math.cos(angle), math.sin(angle)
                tx = float(spawn[0]) + nx * clear_distance
                tz = float(spawn[2]) + nz * clear_distance
                conflict = False
                for ox, oz, other_radius in occupied:
                    if math.hypot(tx - ox, tz - oz) < (radius + other_radius):
                        conflict = True
                        break
                if not conflict:
                    direction = (nx, nz)
                    break
                angle += GOLDEN_ANGLE
            if self._relocate_mob_away_from_point(
                    mob, spawn, clear_distance, angle, direction=direction):
                moved += 1
                occupied.append((float(mob.position[0]),
                                 float(mob.position[2]), radius))
                phys_size = getattr(self, 'phys_size', None)
                if phys_size:
                    mob.chunk_cx = int(mob.position[0] // phys_size)
                    mob.chunk_cz = int(mob.position[2] // phys_size)
        return moved

    def clear_spawn_area(self, position=None, radius_multiplier=None):
        """Clear the player's spawn point of every mob.

        Mobs closer to the spawn point than
        ``radius_multiplier * mob.collision_radius`` (four times the mob's
        size by default) are instantly relocated to that distance away from
        the spawn point.  Both active and pending saved mobs are handled.
        """
        if radius_multiplier is None:
            radius_multiplier = SPAWN_CLEAR_RADIUS_MULTIPLIER
        if position is None:
            spawn = self._get_spawn_position()
        else:
            spawn = numpy.asarray(position, dtype=float)
        moved = 0
        all_active = []
        for mobs in getattr(self, 'active_mobs', {}).values():
            all_active.extend(mobs)
        moved += self._clear_mobs_near_spawn(
            all_active, spawn=spawn, radius_multiplier=radius_multiplier)

        # Pending mobs are stored as serialized dicts for chunks that are not
        # loaded yet.  Clear them too so they cannot appear fused on load.
        pending_index = 0
        for chunk_key, pending_list in getattr(self, 'pending_mobs', {}).items():
            for data in pending_list:
                try:
                    try:
                        size = float(data.get('collision_radius',
                                              DEFAULT_MOB_RADIUS))
                    except (TypeError, ValueError):
                        size = DEFAULT_MOB_RADIUS
                    if not math.isfinite(size) or size < 0.0:
                        size = DEFAULT_MOB_RADIUS
                    clear_distance = size * float(radius_multiplier)
                    dx = float(data.get('pos_x', 0.0)) - float(spawn[0])
                    dz = float(data.get('pos_z', 0.0)) - float(spawn[2])
                    dist = math.hypot(dx, dz)
                    if dist >= clear_distance:
                        pending_index += 1
                        continue
                    if dist > 1e-9:
                        nx, nz = dx / dist, dz / dist
                    else:
                        angle = (pending_index * 2.399963229728653) % math.tau
                        nx, nz = math.cos(angle), math.sin(angle)
                    x = float(spawn[0]) + nx * clear_distance
                    z = float(spawn[2]) + nz * clear_distance
                    data['pos_x'] = x
                    data['pos_z'] = z
                    mob_type = Mob.MOB_TYPES.get(
                        data.get('npc_type', 'basic'), Mob)
                    data['pos_y'] = (get_height(x, z)
                                     + _mob_ground_offset(mob_type))
                    moved += 1
                except (TypeError, ValueError, KeyError):
                    pass
                pending_index += 1
        if moved:
            logging.debug("Spawn area cleared: relocated %s mobs", moved)
        return moved

    def _separate_mob_from_player(self, mob, player_pos,
                                  player_radius=DEFAULT_PLAYER_RADIUS):
        """Push a single mob out of the player's collision cylinder."""
        min_dist = player_radius + _mob_collision_radius(mob)
        dx = float(mob.position[0]) - float(player_pos[0])
        dz = float(mob.position[2]) - float(player_pos[2])
        dist = math.hypot(dx, dz)
        if dist >= min_dist:
            return False
        if dist > 1e-9:
            nx, nz = dx / dist, dz / dist
        else:
            # Exactly coincident: any direction is better than staying fused.
            angle = (id(mob) & 0xFFFF) / 65536.0 * math.tau
            nx, nz = math.cos(angle), math.sin(angle)
        mob.position[0] = float(player_pos[0]) + nx * min_dist
        mob.position[2] = float(player_pos[2]) + nz * min_dist
        _place_mob_on_ground(mob)
        return True

    def _separate_mobs(self, all_mobs, iterations=3):
        """Resolve mob-mob overlaps using each mob's actual collision radius."""
        for _ in range(max(0, iterations)):
            changed = False
            for i, mob1 in enumerate(all_mobs):
                r1 = _mob_collision_radius(mob1)
                for j, mob2 in enumerate(all_mobs[i + 1:], i + 1):
                    r2 = _mob_collision_radius(mob2)
                    min_dist = r1 + r2
                    dx = float(mob1.position[0]) - float(mob2.position[0])
                    dz = float(mob1.position[2]) - float(mob2.position[2])
                    dist = math.hypot(dx, dz)
                    if dist >= min_dist:
                        continue
                    if dist > 1e-9:
                        nx, nz = dx / dist, dz / dist
                    else:
                        angle = ((i * 7 + j * 13) % 360) * math.pi / 180.0
                        nx, nz = math.cos(angle), math.sin(angle)
                    push = (min_dist - dist) * 0.5
                    mob1.position[0] += nx * push
                    mob1.position[2] += nz * push
                    mob2.position[0] -= nx * push
                    mob2.position[2] -= nz * push
                    changed = True
            if not changed:
                break
            for mob in all_mobs:
                _place_mob_on_ground(mob)

    def _apply_wall_clearance(self, mobs):
        """Push mobs that were saved/created inside a wall out of it."""
        if self.building_manager is None:
            return
        for mob in mobs:
            radius = _mob_collision_radius(mob)
            if not self.building_manager.collides_with_point(mob.position, radius):
                continue
            resolved = self.building_manager.resolve_collision(mob.position, radius)
            mob.position[0] = float(resolved[0])
            mob.position[2] = float(resolved[2])
            _place_mob_on_ground(mob)

    @staticmethod
    def _mob_signature_from_data(data):
        """Stable signature used to find duplicate saved mob records."""
        try:
            return (str(data.get('npc_type', 'basic')),
                    round(float(data.get('pos_x', 0.0)), 2),
                    round(float(data.get('pos_z', 0.0)), 2))
        except (AttributeError, TypeError, ValueError):
            return None

    @staticmethod
    def _mob_signature(mob):
        try:
            return (str(getattr(mob, 'npc_type', 'basic')),
                    round(float(mob.position[0]), 2),
                    round(float(mob.position[2]), 2))
        except (AttributeError, IndexError, TypeError, ValueError):
            return None

    def _dedupe_mob_data(self, mobs_data, existing_mobs=()):
        """Drop duplicate records before instantiating them.

        Old saves could contain the same mob many times because a mob crossing
        a chunk border was not always removed from its old chunk.  Those
        copies caused huge populations in one spot and stalled the game.
        """
        seen = set()
        for mob in existing_mobs:
            signature = self._mob_signature(mob)
            if signature is not None:
                seen.add(signature)
        unique = []
        for data in mobs_data:
            if not isinstance(data, dict):
                continue
            signature = self._mob_signature_from_data(data)
            if signature is None or signature in seen:
                continue
            seen.add(signature)
            unique.append(data)
        return unique

    def _load_mobs_for_chunk(self, cx, cz):
        mobs_data = self.serializer.load_mobs(cx, cz)
        if mobs_data is None:
            mobs_data = []
        pending = self.pending_mobs.pop((cx, cz), [])
        if pending:
            mobs_data.extend(pending)
        if mobs_data:
            existing = []
            for loaded in getattr(self, 'active_mobs', {}).values():
                existing.extend(loaded)
            mobs_data = self._dedupe_mob_data(mobs_data, existing)
            if not mobs_data:
                # Every record in this chunk was a duplicate of an already
                # loaded mob; keep the chunk empty instead of generating a
                # fresh population just because the cleaned list is empty.
                return []
            limit = max(1, int(getattr(self, 'max_mobs', MAX_ACTIVE_MOBS)))
            if len(mobs_data) > limit:
                mobs_data = mobs_data[:limit]
            mobs = [Mob.from_dict(d, cx, cz) for d in mobs_data]
            allowed = self._filter_locked_mobs(mobs)
            if allowed:
                self._apply_wall_clearance(allowed)
                self._clear_mobs_near_spawn(allowed)
                return allowed
            # The saved chunk contained only locked monster types.  Replace
            # them with a fresh basic population instead of an empty chunk.
            generated = self._generate_mobs_for_chunk(cx, cz)
            self._apply_wall_clearance(generated)
            self._clear_mobs_near_spawn(generated)
            return generated
        generated = self._generate_mobs_for_chunk(cx, cz)
        self._apply_wall_clearance(generated)
        self._clear_mobs_near_spawn(generated)
        return generated

    def _update_spatial_grid(self):
        """Rebuild grid based on current mob positions (called each frame)."""
        self.grid = {}
        cell_size = 10.0  # 10 units per cell
        for mobs in self.active_mobs.values():
            for mob in mobs:
                if not mob.is_alive():
                    continue
                cx = int(mob.position[0] // cell_size)
                cz = int(mob.position[2] // cell_size)
                key = (cx, cz)
                self.grid.setdefault(key, []).append(mob)

    def update_dead_parts(self, dt):
        """Update all flying parts, remove expired ones."""
        self.dead_parts = [p for p in self.dead_parts if p.update(dt, get_height)]

    def dismantle_mob(self, mob, impact_point, lifetime=2.0):
        """Replace a dying mob with animated parts that slide sideways and drop to ground."""
        # Remove mob from active_mobs
        key = (mob.chunk_cx, mob.chunk_cz)
        if key in self.active_mobs:
            self.active_mobs[key] = [m for m in self.active_mobs[key] if m is not mob]

        if mob.loot_type is not None or getattr(mob, 'npc_type', '') == 'elite':
            # Spawn loot at a random direction, 1.2 to 2.0 units away
            angle = random.uniform(0, 2 * math.pi)
            radius = random.uniform(1.2, 2.0)
            offset_x = math.cos(angle) * radius
            offset_z = math.sin(angle) * radius
            loot_pos = numpy.array([impact_point[0] + offset_x,
                                    impact_point[1],
                                    impact_point[2] + offset_z])
            # Place loot on ground
            loot_pos[1] = get_height(loot_pos[0], loot_pos[2]) + 0.5
            loot = mob.create_loot(loot_pos, self.player)
            if loot is not None:
                self.loot_manager.add_loot(loot)
            #logging.debug(f'Restore LOOT {mob.loot_type} at {loot_pos}')

        # Determine directions – safe against vertical alignment
        to_player = self.player.position - mob.position
        dist_to_player = numpy.linalg.norm(to_player)
        if dist_to_player < 0.01:
            forward = numpy.array([0.0, 0.0, 1.0])
        else:
            forward = to_player / dist_to_player

        up = numpy.array([0.0, 1.0, 0.0])
        right = numpy.cross(forward, up)
        if numpy.linalg.norm(right) < 0.01:
            right = numpy.array([1.0, 0.0, 0.0])
        else:
            right = right / numpy.linalg.norm(right)
        left = -right
        backward = -forward

        def add_part(offset, direction, mesh_type, scale):
            pos = mob.position + numpy.array(offset)
            self.dead_parts.append(FlyingPart(pos, direction, mesh_type, scale, lifetime))

        # Some mob types (e.g. wraiths) dissolve instead of breaking apart.
        if getattr(mob, 'death_shatters', True):
            # Body – slides left
            add_part((0.0, 0.2, 0.0), left, 'sphere', (0.8, 0.6, 0.8))
            # Head – slides right
            add_part((0.0, 0.5, 0.5), right, 'sphere', (0.5, 0.5, 0.5))
            # Front legs – slide forward
            front_leg_offsets = [(-0.4, 0.0, -0.5), (0.4, 0.0, -0.5)]
            for off in front_leg_offsets:
                add_part(off, forward, 'sphere', (0.3, 0.2, 0.3))
            # Hind legs – slide backward
            hind_leg_offsets = [(-0.4, 0.0, 0.5), (0.4, 0.0, 0.5)]
            for off in hind_leg_offsets:
                add_part(off, backward, 'sphere', (0.3, 0.2, 0.3))
            # Tail – slides backward
            add_part((0.0, 0.2, -0.7), backward, 'pyramid', (0.2, 0.15, 0.4))
            #logging.debug(f"dismantle_mob added {len(self.dead_parts)} parts")

        self.add_particles(
            impact_point,
            count=getattr(mob, 'death_particle_count', 20),
            color=getattr(mob, 'death_particle_color', (1.0, 0.6, 0.2)),
        )

    def spawn_elite_near_player(self, distance_range=(16.0, 24.0)):
        """Force one elite to appear near the hero.

        Used when the hero reaches the building unlock level so the required
        rare drop can always be found even in chunks that were generated
        before the milestone.
        """
        if not hasattr(self, 'elite_class'):
            return None
        player_pos = numpy.array(self.player.position, dtype=float)
        angle = random.uniform(0.0, 2.0 * math.pi)
        distance = random.uniform(*distance_range)
        x = player_pos[0] + math.cos(angle) * distance
        z = player_pos[2] + math.sin(angle) * distance
        y = get_height(x, z) + self.elite_class.ground_offset
        try:
            level = max(int(getattr(self.elite_class, 'MIN_LEVEL', 30)),
                        int(getattr(self.player, 'level', 0)))
        except (TypeError, ValueError):
            level = 30
        elite = self.elite_class((x, y, z),
                                 int(x // self.phys_size),
                                 int(z // self.phys_size),
                                 level=level)
        chunk_key = (elite.chunk_cx, elite.chunk_cz)
        if chunk_key in self.loaded_chunks:
            self.active_mobs.setdefault(chunk_key, []).append(elite)
        else:
            self.pending_mobs.setdefault(chunk_key, []).append(elite.to_dict())
        logging.info("Spawned level %s elite near the player at %.1f, %.1f",
                     level, x, z)
        return elite

    def get_nearby_mobs(self, center, radius):
        """Return mobs within a radius using grid lookup."""
        cell_size = 10.0
        min_cx = int((center[0] - radius) // cell_size)
        max_cx = int((center[0] + radius) // cell_size)
        min_cz = int((center[2] - radius) // cell_size)
        max_cz = int((center[2] + radius) // cell_size)
        nearby = []
        for cx in range(min_cx, max_cx + 1):
            for cz in range(min_cz, max_cz + 1):
                mobs = self.grid.get((cx, cz), [])
                for mob in mobs:
                    if numpy.linalg.norm(mob.position - center) <= radius:
                        nearby.append(mob)
        return nearby

    def update(self, dt):
        # Remove dead mobs
        for chunk_key, mobs in list(self.active_mobs.items()):
            self.active_mobs[chunk_key] = [m for m in mobs if m.is_alive()]
        current_chunks = set(self.chunk_manager.chunks.keys())
        # Unload
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                if chunk_key in self.active_mobs:
                    del self.active_mobs[chunk_key]
                self.loaded_chunks.discard(chunk_key)
        # Load
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                mobs = self._load_mobs_for_chunk(chunk_key[0], chunk_key[1])
                self.active_mobs[chunk_key] = mobs
                self.loaded_chunks.add(chunk_key)
        player_pos = numpy.array(self.player.position)
        # Cap the total simulated population.  This also protects the first
        # frame when an old save contains a huge crowd of mobs at one spot.
        max_mobs = max(1, int(getattr(self, 'max_mobs', MAX_ACTIVE_MOBS)))
        total_mobs = sum(len(mobs) for mobs in self.active_mobs.values())
        if total_mobs > max_mobs:
            chunks_sorted = sorted(self.active_mobs.items(), key=lambda x:
                (x[0][0] - player_pos[0]//self.phys_size)**2 +
                (x[0][1] - player_pos[2]//self.phys_size)**2, reverse=True)
            for (cx, cz), mobs in chunks_sorted:
                if total_mobs <= max_mobs:
                    break
                excess = total_mobs - max_mobs
                removed = mobs[:excess]
                self.active_mobs[(cx, cz)] = mobs[len(removed):]
                total_mobs = sum(len(m) for m in self.active_mobs.values())

        # First, move all mobs and collect changes
        mobs_to_remove = []
        mobs_to_add = []
        all_mobs = []  # list of all mobs for collision resolution
        previous_positions = {}
        config = getattr(self.player, 'config', {}) or {}
        play_sounds = config.get('play_sounds', False)
        for chunk_key, mobs in list(self.active_mobs.items()):
            for mob in mobs:
                # Let the mob steer around the same obstacles the manager
                # resolves after movement (swept, so no tunnelling).
                mob.wall_manager = self.building_manager
                mob.house_manager = self.house_manager
                previous_positions[id(mob)] = mob.position.copy()
                new_cx, new_cz = mob.update(dt, player_pos, self.phys_size)
                new_key = (new_cx, new_cz)
                if new_key != chunk_key:
                    mobs_to_remove.append((chunk_key, id(mob), mob))
                    if new_key in self.loaded_chunks:
                        mob.chunk_cx = new_cx
                        mob.chunk_cz = new_cz
                        mobs_to_add.append((new_key, mob))
                    else:
                        pending = self.pending_mobs.setdefault(new_key, [])
                        pending.append(mob.to_dict())
                if mob.attack_enemy(self.player, dt) and play_sounds and mob.sound_attack:
                    mob.sound_attack.play()
                # Idle sounds for mob types that have one (e.g. wraith moans).
                if mob.sound_idle is not None:
                    mob.idle_timer -= dt
                    if mob.idle_timer <= 0.0:
                        mob.idle_timer = random.uniform(7.0, 15.0)
                        if play_sounds and numpy.linalg.norm(mob.position - player_pos) < 25.0:
                            mob.sound_idle.play()
                all_mobs.append(mob)

        # Apply removals by object identity.  Removing by the enumeration
        # index was unsafe when several mobs left the same chunk in one frame:
        # after the first pop the remaining indices shifted, leaving copies in
        # the old chunk while they were also added to the new one.
        removed_by_chunk = {}
        for chunk_key, mob_id, mob in mobs_to_remove:
            removed_by_chunk.setdefault(chunk_key, set()).add(mob_id)
        for chunk_key, removed_ids in removed_by_chunk.items():
            if chunk_key in self.active_mobs:
                self.active_mobs[chunk_key] = [
                    mob for mob in self.active_mobs[chunk_key]
                    if id(mob) not in removed_ids
                ]
        # Apply additions
        for new_key, mob in mobs_to_add:
            self.active_mobs.setdefault(new_key, []).append(mob)

        # Resolve collisions between mobs and with player
        player_radius = DEFAULT_PLAYER_RADIUS
        # Push mobs out of the player's collision cylinder first.  The helper
        # also handles the exactly-coincident case that used to leave mobs
        # fused to the player.
        for mob in all_mobs:
            self._separate_mob_from_player(mob, player_pos, player_radius)

        # Mob-mob collision resolution using each mob's actual radius.
        self._separate_mobs(all_mobs, iterations=3)

        # Swept wall collision: even if a frame was slow, a mob cannot cross
        # a slab in a single step.
        if self.building_manager is not None:
            for mob in all_mobs:
                previous = previous_positions.get(id(mob))
                if previous is None:
                    continue
                radius = _mob_collision_radius(mob)
                resolved = self.building_manager.resolve_movement(
                    previous, mob.position, radius)
                mob.position[0] = float(resolved[0])
                mob.position[2] = float(resolved[2])

        # House collision resolution (after mob-mob and before final height update)
        if self.house_manager is not None:
            for mob in all_mobs:
                radius = _mob_collision_radius(mob)
                new_pos = self.house_manager.resolve_collision(mob.position, radius)
                mob.position[0] = new_pos[0]
                mob.position[2] = new_pos[2]

        # Built walls block mobs just like houses do.
        if self.building_manager is not None:
            for mob in all_mobs:
                radius = _mob_collision_radius(mob)
                new_pos = self.building_manager.resolve_collision(mob.position, radius)
                mob.position[0] = new_pos[0]
                mob.position[2] = new_pos[2]

        # World collision can push a mob back toward the player (for example a
        # wall or house right behind it), so re-separate after the world has
        # been resolved.  Iterating a few times handles tight corners.
        for _ in range(3):
            moved_any = False
            for mob in all_mobs:
                if self._separate_mob_from_player(mob, player_pos, player_radius):
                    moved_any = True
            if not moved_any:
                break
            if self.house_manager is not None:
                for mob in all_mobs:
                    radius = _mob_collision_radius(mob)
                    new_pos = self.house_manager.resolve_collision(mob.position, radius)
                    mob.position[0] = new_pos[0]
                    mob.position[2] = new_pos[2]
            if self.building_manager is not None:
                for mob in all_mobs:
                    radius = _mob_collision_radius(mob)
                    new_pos = self.building_manager.resolve_collision(mob.position, radius)
                    mob.position[0] = new_pos[0]
                    mob.position[2] = new_pos[2]

        # Final guarantee: never leave a mob inside the player's cylinder.
        for mob in all_mobs:
            self._separate_mob_from_player(mob, player_pos, player_radius)

        # Clear the fixed spawn point once the initial chunks have loaded.
        if not getattr(self, '_spawn_area_cleared', False):
            self.clear_spawn_area()
            self._spawn_area_cleared = True

        # Update heights after all collision resolutions
        for mob in all_mobs:
            _place_mob_on_ground(mob)

        # Update particles and dead parts
        self.particles = [p for p in self.particles if p.life > 0]
        for p in self.particles:
            p.life -= dt * 2.0
        self.update_dead_parts(dt)
        self._update_spatial_grid()

    def draw(self, view, projection, light_dir, light_intensity, screen_width, screen_height):
        # Draw mobs with the model registered for their npc_type.
        for mobs in self.active_mobs.values():
            for mob in mobs:
                model = self.mob_models.get(getattr(mob, 'npc_type', 'basic'), self.mob_model)
                model.draw(mob, view, projection, light_dir, light_intensity,
                           self.player.position)
        if self.particles: # Draw particles (point sprites)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glEnable(GL_PROGRAM_POINT_SIZE)
            self.particle_shader.use()
            self.particle_shader.set_mat4("uView", view)
            self.particle_shader.set_mat4("uProjection", projection)
            glBindVertexArray(self.particle_vao)
            # Build vertex buffer
            positions = numpy.array([p.position for p in self.particles], dtype=numpy.float32).flatten()
            glBindBuffer(GL_ARRAY_BUFFER, self.particle_vbo)
            glBufferData(GL_ARRAY_BUFFER, positions.nbytes, positions, GL_DYNAMIC_DRAW)
            for i, p in enumerate(self.particles):
                self.particle_shader.set_float("uSize", 20.0)
                self.particle_shader.set_float("uLife", p.life)
                self.particle_shader.set_vec3("uColor", p.color)
                glDrawArrays(GL_POINTS, i, 1)
            glBindVertexArray(0)
            glDisable(GL_PROGRAM_POINT_SIZE)
            glDisable(GL_BLEND)
        #logging.debug(f"drawing {len(self.dead_parts)} dead parts")
        if self.dead_parts:
            self.mob_model.shader.use()
            self.mob_model.shader.set_mat4("uView", view)
            self.mob_model.shader.set_mat4("uProjection", projection)
            self.mob_model.shader.set_vec3("uLightDir", light_dir)
            self.mob_model.shader.set_float("uLightIntensity", light_intensity)
            for part in self.dead_parts:
                model = part.get_model_matrix()
                self.mob_model.shader.set_mat4("uModel", model)
                if part.mesh_type == 'sphere':
                    glBindVertexArray(self.sphere_vao)
                    glDrawElements(GL_TRIANGLES, self.sphere_index_count, GL_UNSIGNED_INT, None)
                else:  # pyramid
                    glBindVertexArray(self.pyramid_vao)
                    glDrawElements(GL_TRIANGLES, self.pyramid_index_count, GL_UNSIGNED_INT, None)
            glBindVertexArray(0)
        self.draw_health_bars(view, projection, self.player.position)

    def add_particles(self, position, count=8, color=(1.0, 0.6, 0.2)):
        for _ in range(count):
            self.particles.append(Particle(position, color))

    def shutdown(self):
        for (cx, cz), mobs in self.active_mobs.items():
            data = [mob.to_dict() for mob in mobs]
            self.serializer.save_mobs(cx, cz, data)
        for (cx, cz), pending_list in self.pending_mobs.items():
            existing = self.serializer.load_mobs(cx, cz)
            if existing is None:
                existing = []
            existing.extend(pending_list)
            self.serializer.save_mobs(cx, cz, existing)
        self.active_mobs.clear()
        self.loaded_chunks.clear()
        self.pending_mobs.clear()
