"""Small jungle undergrowth bushes (shrubs)."""

import math
import random

import numpy
from OpenGL.GL import *

from camera import get_height
from jungle_mesh import MeshBuilder, build_transform_matrix
from shaders.shader import Shader
from shaders.shrub_shdr import SHRUB_VERTEX_SHADER_SRC, SHRUB_FRAGMENT_SHADER_SRC


class ShrubGeometry:
    _instance = None
    _vao = None
    _vertex_count = 0
    footprint = 0.82
    height = 1.15

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if ShrubGeometry._vao is not None:
            return
        builder = MeshBuilder()
        stem_low = (0.20, 0.16, 0.09, 1.0)
        stem_high = (0.30, 0.27, 0.14, 1.0)

        # A few short woody stems hold the foliage off the ground.
        for index, (dx, dz) in enumerate(((0.0, 0.0), (0.18, 0.08), (-0.16, -0.10))):
            builder.add_tube(
                [(dx, 0.0, dz), (dx * 1.3, 0.34, dz * 1.3), (dx * 1.6, 0.55, dz * 1.6)],
                [0.055, 0.040, 0.020],
                [stem_low, stem_high, stem_high],
                segments=5, sway=[0.0, 0.25, 0.45],
            )

        leaf_low = (0.055, 0.23, 0.075, 1.0)
        leaf_high = (0.22, 0.50, 0.16, 1.0)
        clusters = [
            ((0.0, 0.62, 0.0), (0.44, 0.36, 0.44), 0.78),
            ((0.36, 0.46, 0.16), (0.33, 0.27, 0.33), 0.68),
            ((-0.34, 0.45, 0.22), (0.32, 0.26, 0.32), 0.68),
            ((0.12, 0.46, -0.36), (0.31, 0.25, 0.31), 0.70),
            ((-0.22, 0.42, -0.32), (0.30, 0.24, 0.30), 0.70),
            ((0.20, 0.88, 0.04), (0.30, 0.26, 0.30), 0.92),
            ((-0.18, 0.84, -0.06), (0.27, 0.24, 0.27), 0.90),
        ]
        for center, radii, sway in clusters:
            builder.add_ellipsoid(
                center, radii, leaf_low, color_top=leaf_high,
                stacks=6, slices=9, sway=sway, noise=0.14,
                color_variation=0.14,
            )

        # A handful of tiny tropical blossoms.
        blossom = (0.74, 0.28, 0.36, 1.0)
        blossom_light = (0.92, 0.52, 0.52, 1.0)
        for center in ((0.30, 1.02, 0.20), (-0.28, 0.98, -0.18),
                       (0.05, 1.10, -0.24)):
            builder.add_ellipsoid(
                center, (0.075, 0.065, 0.075), blossom,
                color_top=blossom_light, stacks=4, slices=6, sway=0.95,
            )

        ShrubGeometry._vao, ShrubGeometry._vertex_count = builder.upload()

    @classmethod
    def get_vao(cls):
        return cls._vao

    @classmethod
    def get_vertex_count(cls):
        return cls._vertex_count


class Shrub:
    def __init__(self, base_x, base_z, rotation_y=None, scale=1.0):
        self.base_x = base_x
        self.base_z = base_z
        self.rotation_y = rotation_y if rotation_y is not None else random.uniform(0, 360)
        self.scale = float(scale)
        self.geometry = ShrubGeometry.get_instance()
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


class ShrubManager:
    def __init__(self, chunk_manager, min_shrubs=2, max_shrubs=5,
                 fog_color=(0.1, 0.2, 0.3), fog_start=1e9, fog_end=2e9):
        self.chunk_manager = chunk_manager
        self.shader = Shader(SHRUB_VERTEX_SHADER_SRC, SHRUB_FRAGMENT_SHADER_SRC)
        self.shrubs = {}
        self.loaded_chunks = set()
        self.time = 0.0
        self.min_shrubs = int(min_shrubs)
        self.max_shrubs = int(max_shrubs)
        self.fog_color = numpy.array(fog_color, dtype=numpy.float32)
        self.fog_start = float(fog_start)
        self.fog_end = float(fog_end)
        self.wall_manager = None
        self.avoid_managers = ()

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
            (cx * 73856093) ^ (cz * 19349663) ^ 0x5F3759DF)
        count = rng.randint(self.min_shrubs, self.max_shrubs)
        shrubs = []
        for _ in range(count):
            x = origin_x + rng.uniform(0.9, max(0.9, phys_size - 0.9))
            z = origin_z + rng.uniform(0.9, max(0.9, phys_size - 0.9))
            rotation = rng.uniform(0.0, 360.0)
            scale = rng.uniform(0.72, 1.22)
            radius = ShrubGeometry.footprint * scale
            if self._blocked(x, z, radius):
                continue
            shrubs.append(Shrub(x, z, rotation_y=rotation, scale=scale))
        return shrubs

    def update(self, dt=0.0):
        self.time = getattr(self, 'time', 0.0) + max(0.0, float(dt or 0.0))
        current_chunks = set(self.chunk_manager.chunks.keys())
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.shrubs.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                self.shrubs[chunk_key] = self._generate_for_chunk(chunk_key)
                self.loaded_chunks.add(chunk_key)

    def overlaps_circle(self, x, z, radius):
        for shrubs in self.shrubs.values():
            for shrub in shrubs:
                margin = ShrubGeometry.footprint * shrub.scale + radius
                dx = x - shrub.base_x
                dz = z - shrub.base_z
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
        for shrubs in self.shrubs.values():
            for shrub in shrubs:
                shrub.draw_bound(shader)

    def remove_in_area(self, wall):
        if wall is None:
            return 0
        removed = 0
        for chunk_key, shrubs in list(self.shrubs.items()):
            kept = []
            for shrub in shrubs:
                radius = ShrubGeometry.footprint * shrub.scale
                if wall.overlaps_footprint(shrub.base_x, shrub.base_z,
                                           margin=radius):
                    removed += 1
                else:
                    kept.append(shrub)
            self.shrubs[chunk_key] = kept
        return removed

    def shutdown(self):
        self.shrubs.clear()
        self.loaded_chunks.clear()
