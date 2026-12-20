"""Spectral wraith – a floating mob with its own model, shaders and sounds.

The wraith is deliberately built as a subclass of :class:`mobs.Mob` so it
inherits the AI, serialization and combat plumbing, while overriding only the
parts that make it visually and behaviourally different:

* it hovers above the ground (``ground_offset``);
* it strafes sideways while closing in, which makes it harder to hit;
* it has its own low-poly mesh, rim-lit translucent shader and ground aura;
* it uses spectral sound effects instead of the zombie groan.

The class registers itself in ``Mob.MOB_TYPES`` so saved wraiths are restored
as wraiths by :meth:`Mob.from_dict`.
"""

import ctypes
import math
import random

import numpy
from OpenGL.GL import *

from camera import get_height
from shaders.shader import Shader
from shaders.wraith_shdr import (
    WRAITH_VERTEX_SHADER_SRC,
    WRAITH_FRAGMENT_SHADER_SRC,
    WRAITH_AURA_VERTEX_SHADER_SRC,
    WRAITH_AURA_FRAGMENT_SHADER_SRC,
)
from media.mob_sounds import WraithDeath, WraithMoan, WraithStrike

from mobs import Mob


BODY_COLOR = (0.38, 0.44, 0.90)
HOOD_COLOR = (0.34, 0.38, 0.82)
ARM_COLOR = (0.30, 0.34, 0.75)
EYE_COLOR = (0.70, 0.95, 1.00)
AURA_COLOR = (0.35, 0.45, 1.00)


class Wraith(Mob):
    """Floating, fast and slightly stronger than a basic mob."""

    # Height of the entity origin above the terrain.
    ground_offset = 0.9
    health_bar_offset = 1.0
    #: Sideways drift speed used while approaching the player.
    strafe_speed = 1.1

    # Wraiths dissolve into spectral particles instead of flying body parts.
    death_shatters = False
    death_particle_color = (0.55, 0.65, 1.0)
    death_particle_count = 36
    hit_particle_color = (0.6, 0.75, 1.0)

    SOUND_DIE_CLASS = WraithDeath
    SOUND_ATTACK_CLASS = WraithStrike
    SOUND_IDLE_CLASS = WraithMoan

    def __init__(self, position, chunk_cx, chunk_cz, collision_radius=0.55,
                 speed=2.2, follow_range=12.0, attack_range=2.4, damage=12,
                 npc_type="wraith"):
        super().__init__(
            position, chunk_cx, chunk_cz,
            collision_radius=collision_radius,
            speed=speed,
            follow_range=follow_range,
            attack_range=attack_range,
            damage=damage,
            npc_type=npc_type,
        )
        self.max_health = 70
        self.health = self.max_health
        self.hover_phase = random.uniform(0.0, math.tau)
        self.position[1] = get_height(self.position[0], self.position[2]) + self.ground_offset

    def update(self, dt, player_pos, phys_size):
        new_cx, new_cz = super().update(dt, player_pos, phys_size)

        # Drift sideways while stalking the player.  The sway is driven by age
        # so it changes direction smoothly and never looks like jitter.
        dx = player_pos[0] - self.position[0]
        dz = player_pos[2] - self.position[2]
        dist = math.hypot(dx, dz)
        if 2.2 < dist < self.follow_range * 1.5:
            step = self.strafe_speed * dt * math.sin(self.age * 0.8 + self.hover_phase)
            if abs(step) > 1e-5:
                candidate = self.position.copy()
                candidate[0] += (-dz / dist) * step
                candidate[2] += (dx / dist) * step
                candidate[1] = (get_height(candidate[0], candidate[2])
                                + self.ground_offset)
                # Do not phase sideways through a wall or a house.
                if not self._blocked_candidate(candidate):
                    self.position[0] = candidate[0]
                    self.position[2] = candidate[2]

        self.position[1] = get_height(self.position[0], self.position[2]) + self.ground_offset
        return (int(self.position[0] // phys_size),
                int(self.position[2] // phys_size))


class WraithModel:
    """Low-poly hooded ghost: cone cloak, sphere hood, arms, eyes and aura."""

    def __init__(self):
        self.shader = Shader(WRAITH_VERTEX_SHADER_SRC, WRAITH_FRAGMENT_SHADER_SRC)
        self.aura_shader = Shader(WRAITH_AURA_VERTEX_SHADER_SRC, WRAITH_AURA_FRAGMENT_SHADER_SRC)

        self.cone_vao, self.cone_index_count = self._build_cone(0.55, 0.14, 1.35, 18)
        self.sphere_vao, self.sphere_index_count = self._build_sphere(1.0, 7, 10)
        self.aura_vao, self.aura_index_count = self._build_ring(0.35, 1.0, 40)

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
            glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * 4))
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
                nx, ny, nz = x / radius, y / radius, z / radius
                vertices.extend([x, y, z, nx, ny, nz])
        for i in range(stacks):
            for j in range(slices):
                first = i * (slices + 1) + j
                second = first + slices + 1
                indices.extend([first, second, first + 1, second, second + 1, first + 1])
        return self._upload(vertices, indices, 6 * 4)

    def _build_cone(self, radius_bottom, radius_top, height, segments):
        vertices = []
        indices = []
        slope = (radius_bottom - radius_top) / height
        for i in range(segments):
            a0 = 2 * math.pi * i / segments
            a1 = 2 * math.pi * (i + 1) / segments
            n0 = numpy.array([math.cos(a0), slope, math.sin(a0)], dtype=float)
            n1 = numpy.array([math.cos(a1), slope, math.sin(a1)], dtype=float)
            n0 /= numpy.linalg.norm(n0)
            n1 /= numpy.linalg.norm(n1)
            base = len(vertices) // 6
            vertices.extend([
                radius_bottom * math.cos(a0), 0.0, radius_bottom * math.sin(a0), *n0,
                radius_bottom * math.cos(a1), 0.0, radius_bottom * math.sin(a1), *n1,
                radius_top * math.cos(a0), height, radius_top * math.sin(a0), *n0,
                radius_top * math.cos(a1), height, radius_top * math.sin(a1), *n1,
            ])
            indices.extend([base, base + 1, base + 2, base + 1, base + 3, base + 2])
        return self._upload(vertices, indices, 6 * 4)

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
        if dist > 60.0:
            return

        high_detail = dist <= 35.0
        bob = math.sin(mob.age * 2.0 + getattr(mob, "hover_phase", 0.0)) * 0.08
        base = mob.position + numpy.array([0.0, bob, 0.0])
        yaw = getattr(mob, "yaw", 0.0)

        self.shader.use()
        self.shader.set_mat4("uView", view)
        self.shader.set_mat4("uProjection", projection)
        self.shader.set_vec3("uLightDir", light_dir)
        self.shader.set_float("uLightIntensity", light_intensity)
        self.shader.set_vec3("uCameraPos", numpy.asarray(camera_pos, dtype=numpy.float32))
        self.shader.set_float("uTime", mob.age)

        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)

        if high_detail:
            self._draw_aura(mob, view, projection)

        # Cloak (open cone) and hood.
        self._draw_part(self.cone_vao, self.cone_index_count,
                        base + numpy.array([0.0, -0.72, 0.0]),
                        (1.0, 1.0, 1.0), yaw, BODY_COLOR, 0.55, 0.05)
        self._draw_part(self.sphere_vao, self.sphere_index_count,
                        base + numpy.array([0.0, 0.63, 0.0]),
                        (0.36, 0.38, 0.36), yaw, HOOD_COLOR, 0.80, 0.10)

        if high_detail:
            # Long spectral arms.
            for side in (-1.0, 1.0):
                offset = self._rotate_offset(side * 0.46, 0.28, 0.02, yaw)
                self._draw_part(self.sphere_vao, self.sphere_index_count, base + offset,
                                (0.10, 0.36, 0.10), yaw, ARM_COLOR, 0.65, 0.0)
            # Glowing eyes.
            for side in (-1.0, 1.0):
                offset = self._rotate_offset(side * 0.13, 0.68, 0.28, yaw)
                self._draw_part(self.sphere_vao, self.sphere_index_count, base + offset,
                                (0.055, 0.06, 0.055), yaw, EYE_COLOR, 1.0, 1.5)

        glBindVertexArray(0)
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)

    def _draw_part(self, vao, count, pos, scale, yaw, color, alpha, emissive):
        self.shader.set_mat4("uModel", self._build_model(pos, scale, yaw))
        self.shader.set_vec3("uColor", numpy.asarray(color, dtype=numpy.float32))
        self.shader.set_float("uAlpha", alpha)
        self.shader.set_float("uEmissive", emissive)
        glBindVertexArray(vao)
        glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, None)

    def _draw_aura(self, mob, view, projection):
        ground_y = get_height(mob.position[0], mob.position[2]) + 0.03
        scale = 1.9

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
        glBindVertexArray(self.aura_vao)
        glDrawElements(GL_TRIANGLES, self.aura_index_count, GL_UNSIGNED_INT, None)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        # Subsequent body parts must be drawn with the body program again.
        self.shader.use()


Mob.register_type("wraith", Wraith)
