"""Grass patch model for the jungle floor."""

import math
import random

import numpy
from OpenGL.GL import *

from camera import get_height
from jungle_mesh import MeshBuilder, build_transform_matrix
from shaders.shader import Shader
from shaders.grass_shdr import GRASS_VERTEX_SHADER_SRC, GRASS_FRAGMENT_SHADER_SRC


class GrassPatchGeometry:
    _instance = None
    _vao = None
    _vertex_count = 0
    footprint = 0.95
    height = 0.9

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if GrassPatchGeometry._vao is not None:
            return
        builder = MeshBuilder()
        rng = random.Random(20270101)
        base_colors = [
            (0.055, 0.20, 0.045, 1.0),
            (0.085, 0.26, 0.060, 1.0),
            (0.070, 0.23, 0.050, 1.0),
        ]
        tip_colors = [
            (0.30, 0.54, 0.14, 1.0),
            (0.39, 0.60, 0.18, 1.0),
            (0.25, 0.48, 0.11, 1.0),
            (0.44, 0.57, 0.19, 1.0),
        ]
        for _ in range(38):
            radius = 0.76 * math.sqrt(rng.random())
            angle = rng.uniform(0.0, 2.0 * math.pi)
            base = (math.cos(angle) * radius, 0.0, math.sin(angle) * radius)
            height = rng.uniform(0.34, 0.88)
            width = rng.uniform(0.07, 0.15)
            bend_angle = angle + rng.uniform(-0.9, 0.9)
            bend_length = height * rng.uniform(0.18, 0.55)
            bend = (math.cos(bend_angle) * bend_length, 0.0,
                    math.sin(bend_angle) * bend_length)
            base_color = rng.choice(base_colors)
            tip_color = rng.choice(tip_colors)
            # Two crossed ribbons give the tuft volume from every angle.
            builder.add_blade(
                base, height=height, width=width, bend=bend,
                color_base=base_color, color_tip=tip_color,
                segments=4, sway_base=0.0, sway_tip=1.0,
            )
            cross_side_angle = bend_angle + math.pi * 0.5
            builder.add_blade(
                base, height=height * 0.92, width=width * 0.78,
                bend=(bend[0] * 1.15, 0.0, bend[2] * 1.15),
                color_base=base_color, color_tip=tip_color,
                side=(math.cos(cross_side_angle), 0.0,
                      math.sin(cross_side_angle)),
                segments=3, sway_base=0.0, sway_tip=1.0,
            )

        # A couple of low broad leaves add depth to the patch.
        for _ in range(7):
            radius = 0.55 * math.sqrt(rng.random())
            angle = rng.uniform(0.0, 2.0 * math.pi)
            base = (math.cos(angle) * radius, 0.01, math.sin(angle) * radius)
            builder.add_blade(
                base, height=rng.uniform(0.22, 0.38),
                width=rng.uniform(0.18, 0.28),
                bend=(math.cos(angle) * 0.25, 0.0,
                      math.sin(angle) * 0.25),
                color_base=(0.05, 0.20, 0.04, 1.0),
                color_tip=(0.22, 0.44, 0.12, 1.0),
                segments=3, sway_base=0.0, sway_tip=0.75,
            )

        GrassPatchGeometry._vao, GrassPatchGeometry._vertex_count = builder.upload()

    @classmethod
    def get_vao(cls):
        return cls._vao

    @classmethod
    def get_vertex_count(cls):
        return cls._vertex_count


class GrassPatch:
    def __init__(self, base_x, base_z, rotation_y=None, scale=1.0):
        self.base_x = base_x
        self.base_z = base_z
        self.rotation_y = rotation_y if rotation_y is not None else random.uniform(0, 360)
        self.scale = float(scale)
        self.geometry = GrassPatchGeometry.get_instance()
        self.base_y = get_height(base_x, base_z)
        self.visible = self.base_y >= 0.1
        self.model = build_transform_matrix(
            base_x, self.base_y, base_z, self.rotation_y, self.scale)

    def draw_bound(self, shader):
        if not self.visible:
            return
        shader.set_mat4("uModel", self.model)
        glBindVertexArray(self.geometry.get_vao())
        glDrawElements(GL_TRIANGLES, self.geometry.get_vertex_count(),
                       GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


class GrassManager:
    def __init__(self, chunk_manager, min_patches=5, max_patches=10,
                 fog_color=(0.1, 0.2, 0.3), fog_start=1e9, fog_end=2e9):
        self.chunk_manager = chunk_manager
        self.shader = Shader(GRASS_VERTEX_SHADER_SRC, GRASS_FRAGMENT_SHADER_SRC)
        self.patches = {}
        self.loaded_chunks = set()
        self.time = 0.0
        self.min_patches = int(min_patches)
        self.max_patches = int(max_patches)
        self.fog_color = numpy.array(fog_color, dtype=numpy.float32)
        self.fog_start = float(fog_start)
        self.fog_end = float(fog_end)
        self.wall_manager = None
        self.avoid_managers = ()
        # Backwards-friendly alias used by some tooling.
        self.grass = self.patches

    def _blocked(self, x, z, radius):
        wall_manager = getattr(self, 'wall_manager', None)
        if wall_manager is not None:
            for wall in getattr(wall_manager, 'walls', ()):
                if wall.overlaps_footprint(x, z, margin=radius):
                    return True
        for manager in getattr(self, 'avoid_managers', ()) or ():
            checker = getattr(manager, 'overlaps_circle', None)
            if callable(checker) and checker(x, z, radius):
                return True
        return False

    def _generate_for_chunk(self, chunk_key):
        cx, cz = chunk_key
        chunk_size = self.chunk_manager.chunk_size
        spacing = self.chunk_manager.spacing
        phys_size = (chunk_size - 1) * spacing
        origin_x = cx * phys_size
        origin_z = cz * phys_size
        rng = random.Random(
            (cx * 73856093) ^ (cz * 19349663) ^ 0x27D4EB2F)
        count = rng.randint(self.min_patches, self.max_patches)
        patches = []
        for _ in range(count):
            x = origin_x + rng.uniform(0.8, max(0.8, phys_size - 0.8))
            z = origin_z + rng.uniform(0.8, max(0.8, phys_size - 0.8))
            rotation = rng.uniform(0.0, 360.0)
            scale = rng.uniform(0.72, 1.35)
            radius = GrassPatchGeometry.footprint * scale
            if self._blocked(x, z, radius):
                continue
            patches.append(GrassPatch(x, z, rotation_y=rotation, scale=scale))
        return patches

    def update(self, dt=0.0):
        self.time = getattr(self, 'time', 0.0) + max(0.0, float(dt or 0.0))
        current_chunks = set(self.chunk_manager.chunks.keys())
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.patches.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                self.patches[chunk_key] = self._generate_for_chunk(chunk_key)
                self.loaded_chunks.add(chunk_key)

    def overlaps_circle(self, x, z, radius):
        for patches in self.patches.values():
            for patch in patches:
                margin = GrassPatchGeometry.footprint * patch.scale + radius
                dx = x - patch.base_x
                dz = z - patch.base_z
                if dx * dx + dz * dz < margin * margin:
                    return True
        return False

    def _bind_shader(self, view, projection, light_dir, light_intensity,
                     camera_pos):
        shader = self.shader
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_vec3("uLightDir", light_dir)
        shader.set_float("uLightIntensity", light_intensity)
        shader.set_float("uTime", getattr(self, 'time', 0.0))
        shader.set_float("uWindStrength", 1.0)
        if camera_pos is None:
            camera_pos = (0.0, 0.0, 0.0)
        shader.set_vec3("uCameraPos", camera_pos)
        shader.set_vec3("uFogColor", getattr(self, 'fog_color', (0.1, 0.2, 0.3)))
        shader.set_float("uFogStart", getattr(self, 'fog_start', 1e9))
        shader.set_float("uFogEnd", getattr(self, 'fog_end', 2e9))
        return shader

    def draw(self, view, projection, light_dir, light_intensity, camera_pos=None):
        shader = self._bind_shader(view, projection, light_dir,
                                   light_intensity, camera_pos)
        for patches in self.patches.values():
            for patch in patches:
                patch.draw_bound(shader)

    def remove_in_area(self, wall):
        if wall is None:
            return 0
        removed = 0
        for chunk_key, patches in list(self.patches.items()):
            kept = []
            for patch in patches:
                radius = GrassPatchGeometry.footprint * patch.scale
                if wall.overlaps_footprint(patch.base_x, patch.base_z,
                                           margin=radius):
                    removed += 1
                else:
                    kept.append(patch)
            self.patches[chunk_key] = kept
        return removed

    def shutdown(self):
        self.patches.clear()
        self.loaded_chunks.clear()
