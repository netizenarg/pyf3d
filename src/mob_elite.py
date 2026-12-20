"""Elite mob – a level 30+ armoured brute that guards rare loot.

Elite mobs are the only source of the rare building weapon.  They are slow but
very tough, hit hard, and always drop a rare item when killed.  Their level is
at least 30 (``Elite.MIN_LEVEL``); the level of the loot they drop is copied
from the mob, which is also what determines the size of the walls built by the
rare building weapon.
"""

import ctypes
import math

import numpy
from OpenGL.GL import *

from camera import get_height
from mobs import Mob
from shaders.elite_shdr import ELITE_FRAGMENT_SHADER_SRC, ELITE_VERTEX_SHADER_SRC
from shaders.shader import Shader
from shaders.wraith_shdr import (
    WRAITH_AURA_FRAGMENT_SHADER_SRC,
    WRAITH_AURA_VERTEX_SHADER_SRC,
)
from media.sounds import EliteDeath, EliteRoar


BODY_COLOR = (0.13, 0.12, 0.14)
PLATE_COLOR = (0.20, 0.17, 0.17)
HORN_COLOR = (0.32, 0.26, 0.20)
GLOW_COLOR = (1.00, 0.34, 0.07)
EYE_COLOR = (1.00, 0.68, 0.18)
AURA_COLOR = (1.00, 0.30, 0.06)


class Elite(Mob):
    """Heavy elite mob, level 30 or higher."""

    MIN_LEVEL = 30

    ground_offset = 1.45
    health_bar_offset = 2.55

    #: Logical body dimensions used to derive wall sizes (see building.py).
    body_width = 2.6
    body_thickness = 2.0
    body_height = 3.4

    # Elites crumble into a shower of embers rather than the basic body parts.
    death_shatters = False
    death_particle_color = (1.0, 0.42, 0.10)
    death_particle_count = 54
    hit_particle_color = (1.0, 0.55, 0.15)

    SOUND_DIE_CLASS = EliteDeath
    SOUND_ATTACK_CLASS = EliteRoar
    SOUND_IDLE_CLASS = None

    def __init__(self, position, chunk_cx, chunk_cz, collision_radius=1.15,
                 speed=1.9, follow_range=20.0, attack_range=3.4, damage=32,
                 npc_type="elite", level=MIN_LEVEL):
        super().__init__(
            position, chunk_cx, chunk_cz,
            collision_radius=collision_radius,
            speed=speed,
            follow_range=follow_range,
            attack_range=attack_range,
            damage=damage,
            npc_type=npc_type,
        )
        self.level = max(self.MIN_LEVEL, int(level))
        self.max_health = 520 + (self.level - self.MIN_LEVEL) * 45
        self.health = self.max_health
        self.damage = 30 + (self.level - self.MIN_LEVEL) * 2
        self.loot_type = None
        self.position[1] = get_height(self.position[0], self.position[2]) + self.ground_offset

    def create_loot(self, position, player=None):
        """Elites always leave one rare item behind."""
        from elite_loot import choose_elite_loot
        return choose_elite_loot(
            position, player, self.level,
            self.body_width, self.body_thickness, self.body_height,
        )


class EliteModel:
    """Armoured brute built from low-poly primitives."""

    def __init__(self):
        self.shader = Shader(ELITE_VERTEX_SHADER_SRC, ELITE_FRAGMENT_SHADER_SRC)
        self.aura_shader = Shader(WRAITH_AURA_VERTEX_SHADER_SRC,
                                  WRAITH_AURA_FRAGMENT_SHADER_SRC)
        self.sphere_vao, self.sphere_index_count = self._build_sphere(1.0, 7, 10)
        self.cube_vao, self.cube_index_count = self._build_cube()
        self.pyramid_vao, self.pyramid_index_count = self._build_pyramid()
        self.ring_vao, self.ring_index_count = self._build_ring(0.45, 1.0, 44)

    # ------------------------------------------------------------------ geometry
    def _upload(self, vertices, indices, stride, with_normals=True):
        vertices = numpy.array(vertices, dtype=numpy.float32)
        indices = numpy.array(indices, dtype=numpy.uint32)
        vao, vbo, ebo = glGenVertexArrays(1), glGenBuffers(1), glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        if with_normals:
            glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                                  ctypes.c_void_p(3 * 4))
            glEnableVertexAttribArray(1)
        glBindVertexArray(0)
        return vao, len(indices)

    def _build_sphere(self, radius, stacks, slices):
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
                vertices.extend([x, y, z, x, y, z])
        for i in range(stacks):
            for j in range(slices):
                first = i * (slices + 1) + j
                second = first + slices + 1
                indices.extend([first, second, first + 1,
                                second, second + 1, first + 1])
        return self._upload(vertices, indices, 6 * 4)

    def _build_cube(self):
        v = [
            -0.5, -0.5, 0.5, 0, 0, 1, 0.5, -0.5, 0.5, 0, 0, 1,
            0.5, 0.5, 0.5, 0, 0, 1, -0.5, 0.5, 0.5, 0, 0, 1,
            -0.5, -0.5, -0.5, 0, 0, -1, 0.5, -0.5, -0.5, 0, 0, -1,
            0.5, 0.5, -0.5, 0, 0, -1, -0.5, 0.5, -0.5, 0, 0, -1,
            -0.5, -0.5, -0.5, -1, 0, 0, -0.5, -0.5, 0.5, -1, 0, 0,
            -0.5, 0.5, 0.5, -1, 0, 0, -0.5, 0.5, -0.5, -1, 0, 0,
            0.5, -0.5, -0.5, 1, 0, 0, 0.5, -0.5, 0.5, 1, 0, 0,
            0.5, 0.5, 0.5, 1, 0, 0, 0.5, 0.5, -0.5, 1, 0, 0,
            -0.5, 0.5, -0.5, 0, 1, 0, 0.5, 0.5, -0.5, 0, 1, 0,
            0.5, 0.5, 0.5, 0, 1, 0, -0.5, 0.5, 0.5, 0, 1, 0,
            -0.5, -0.5, -0.5, 0, -1, 0, 0.5, -0.5, -0.5, 0, -1, 0,
            0.5, -0.5, 0.5, 0, -1, 0, -0.5, -0.5, 0.5, 0, -1, 0,
        ]
        indices = [
            0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7,
            8, 9, 10, 8, 10, 11, 12, 13, 14, 12, 14, 15,
            16, 17, 18, 16, 18, 19, 20, 21, 22, 20, 22, 23,
        ]
        return self._upload(v, indices, 6 * 4)

    def _build_pyramid(self):
        v = [
            -0.5, 0.0, -0.5, 0, -1, 0,
            0.5, 0.0, -0.5, 0, -1, 0,
            0.5, 0.0, 0.5, 0, -1, 0,
            -0.5, 0.0, 0.5, 0, -1, 0,
            0.0, 0.5, 0.0, 0, 1, 0,
        ]
        indices = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4, 0, 2, 1, 0, 3, 2]
        return self._upload(v, indices, 6 * 4)

    def _build_ring(self, inner, outer, segments):
        vertices = []
        indices = []
        for i in range(segments):
            a0 = 2 * math.pi * i / segments
            a1 = 2 * math.pi * (i + 1) / segments
            base = len(vertices) // 3
            vertices.extend([
                outer * math.cos(a0), 0.0, outer * math.sin(a0),
                inner * math.cos(a0), 0.0, inner * math.sin(a0),
                outer * math.cos(a1), 0.0, outer * math.sin(a1),
                inner * math.cos(a1), 0.0, inner * math.sin(a1),
            ])
            indices.extend([base, base + 1, base + 2, base + 1, base + 3, base + 2])
        return self._upload(vertices, indices, 3 * 4, with_normals=False)

    # ------------------------------------------------------------------ matrices
    @staticmethod
    def _build_model(pos, scale, yaw=0.0):
        c, s = math.cos(yaw), math.sin(yaw)
        return numpy.array([
            [c * scale[0], 0.0, s * scale[0], pos[0]],
            [0.0, scale[1], 0.0, pos[1]],
            [-s * scale[2], 0.0, c * scale[2], pos[2]],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=numpy.float32)

    @staticmethod
    def _rotate_offset(ox, oy, oz, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return numpy.array([ox * c + oz * s, oy, -ox * s + oz * c], dtype=float)

    # ------------------------------------------------------------------ drawing
    def draw(self, mob, view, projection, light_dir, light_intensity, camera_pos):
        dist = numpy.linalg.norm(camera_pos - mob.position)
        if dist > 80.0:
            return

        high_detail = dist <= 42.0
        bob = math.sin(mob.age * 2.3) * 0.055
        base = mob.position + numpy.array([0.0, bob, 0.0])
        yaw = getattr(mob, "yaw", 0.0)

        self.shader.use()
        self.shader.set_mat4("uView", view)
        self.shader.set_mat4("uProjection", projection)
        self.shader.set_vec3("uLightDir", numpy.asarray(light_dir, dtype=numpy.float32))
        self.shader.set_float("uLightIntensity", float(light_intensity))
        self.shader.set_vec3("uCameraPos", numpy.asarray(camera_pos, dtype=numpy.float32))
        self.shader.set_float("uTime", mob.age)
        self.shader.set_vec3("uGlowColor", numpy.asarray(GLOW_COLOR, dtype=numpy.float32))

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        self._draw_aura(mob, view, projection)
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)

        # Heavy legs and feet.
        if high_detail:
            for side in (-1.0, 1.0):
                self._draw_part(
                    self.cube_vao, self.cube_index_count,
                    base + self._rotate_offset(side * 0.55, -1.18, 0.08, yaw),
                    (0.55, 0.30, 0.78), yaw, PLATE_COLOR, 1.0, 0.0)
                self._draw_part(
                    self.cube_vao, self.cube_index_count,
                    base + self._rotate_offset(side * 0.55, -0.70, -0.02, yaw),
                    (0.36, 1.15, 0.40), yaw, BODY_COLOR, 1.0, 0.0)
        else:
            for side in (-1.0, 1.0):
                self._draw_part(
                    self.cube_vao, self.cube_index_count,
                    base + self._rotate_offset(side * 0.55, -1.18, 0.08, yaw),
                    (0.55, 0.30, 0.78), yaw, PLATE_COLOR, 1.0, 0.0)

        # Pelvis and torso.
        self._draw_part(self.cube_vao, self.cube_index_count,
                        base + numpy.array([0.0, -0.42, 0.0]),
                        (1.25, 0.55, 0.82), yaw, PLATE_COLOR, 1.0, 0.0)
        self._draw_part(self.sphere_vao, self.sphere_index_count,
                        base + numpy.array([0.0, 0.35, 0.0]),
                        (1.18, 0.95, 0.78), yaw, BODY_COLOR, 1.0, 0.0)

        if high_detail:
            # Chest plate and glowing core.
            self._draw_part(self.cube_vao, self.cube_index_count,
                            base + self._rotate_offset(0.0, 0.42, 0.18, yaw),
                            (1.34, 0.86, 0.62), yaw, PLATE_COLOR, 1.0, 0.0)
            self._draw_part(self.sphere_vao, self.sphere_index_count,
                            base + self._rotate_offset(0.0, 0.34, 0.54, yaw),
                            (0.24, 0.24, 0.12), yaw, EYE_COLOR, 1.0, 1.8)
            # Shoulder pads, arms and fists.
            for side in (-1.0, 1.0):
                self._draw_part(self.sphere_vao, self.sphere_index_count,
                                base + self._rotate_offset(side * 0.96, 0.78, 0.0, yaw),
                                (0.58, 0.40, 0.58), yaw, PLATE_COLOR, 1.0, 0.0)
                self._draw_part(self.cube_vao, self.cube_index_count,
                                base + self._rotate_offset(side * 1.04, -0.02, 0.0, yaw),
                                (0.30, 1.05, 0.34), yaw, BODY_COLOR, 1.0, 0.0)
                self._draw_part(self.sphere_vao, self.sphere_index_count,
                                base + self._rotate_offset(side * 1.06, -0.60, 0.14, yaw),
                                (0.31, 0.31, 0.31), yaw, HORN_COLOR, 1.0, 0.0)
            # Spikes along the back.
            for row, y in enumerate((0.95, 0.45, -0.05)):
                self._draw_part(self.pyramid_vao, self.pyramid_index_count,
                                base + self._rotate_offset(0.0, y, -0.72, yaw),
                                (0.20 + row * 0.03, 0.46, 0.20), yaw,
                                HORN_COLOR, 1.0, 0.0)

        # Head, jaw and horns.
        self._draw_part(self.cube_vao, self.cube_index_count,
                        base + numpy.array([0.0, 0.86, 0.0]),
                        (0.42, 0.28, 0.42), yaw, BODY_COLOR, 1.0, 0.0)
        self._draw_part(self.sphere_vao, self.sphere_index_count,
                        base + numpy.array([0.0, 1.18, 0.03]),
                        (0.48, 0.46, 0.45), yaw, BODY_COLOR, 1.0, 0.0)
        if high_detail:
            self._draw_part(self.cube_vao, self.cube_index_count,
                            base + self._rotate_offset(0.0, 0.98, 0.28, yaw),
                            (0.40, 0.17, 0.28), yaw, PLATE_COLOR, 1.0, 0.0)
            for side in (-1.0, 1.0):
                self._draw_part(self.pyramid_vao, self.pyramid_index_count,
                                base + self._rotate_offset(side * 0.34, 1.46, 0.0, yaw),
                                (0.20, 0.62, 0.20), yaw, HORN_COLOR, 1.0, 0.0)
                self._draw_part(self.sphere_vao, self.sphere_index_count,
                                base + self._rotate_offset(side * 0.17, 1.24, 0.39, yaw),
                                (0.062, 0.055, 0.050), yaw, EYE_COLOR, 1.0, 2.0)

        glBindVertexArray(0)

    def _draw_part(self, vao, count, pos, scale, yaw, color, alpha, emissive):
        self.shader.set_mat4("uModel", self._build_model(pos, scale, yaw))
        self.shader.set_vec3("uColor", numpy.asarray(color, dtype=numpy.float32))
        self.shader.set_float("uAlpha", alpha)
        self.shader.set_float("uEmissive", emissive)
        glBindVertexArray(vao)
        glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, None)

    def _draw_aura(self, mob, view, projection):
        ground_y = get_height(mob.position[0], mob.position[2]) + 0.04
        scale = 2.35
        model = numpy.eye(4, dtype=numpy.float32)
        model[0, 0] = scale
        model[2, 2] = scale
        model[0, 3] = mob.position[0]
        model[1, 3] = ground_y
        model[2, 3] = mob.position[2]

        self.aura_shader.use()
        self.aura_shader.set_mat4("uView", view)
        self.aura_shader.set_mat4("uProjection", projection)
        self.aura_shader.set_mat4("uModel", model)
        self.aura_shader.set_vec3("uColor", numpy.asarray(AURA_COLOR, dtype=numpy.float32))
        self.aura_shader.set_float("uAlpha", 0.55)
        self.aura_shader.set_float("uTime", mob.age)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE)
        glBindVertexArray(self.ring_vao)
        glDrawElements(GL_TRIANGLES, self.ring_index_count, GL_UNSIGNED_INT, None)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        self.shader.use()


Mob.register_type("elite", Elite)
