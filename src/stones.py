"""Mossy jungle boulders.

The rock was rebuilt as a procedural cluster of organically noisy, flattened
boulders with baked moss caps, normals and vertex colours.  It is lit and
fogged by its shader instead of being drawn as a flat-coloured box.
"""

import math
import random

import numpy
from OpenGL.GL import *

from camera import get_height
from jungle_mesh import MeshBuilder, build_transform_matrix
from shaders.shader import Shader
from shaders.stone_shdr import STONE_VERTEX_SHADER, STONE_FRAGMENT_SHADER


class StoneGeometry:
    _instance = None
    _vao = None
    _vertex_count = 0

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if StoneGeometry._vao is not None:
            return

        builder = MeshBuilder()
        rock_low = (0.20, 0.22, 0.22, 1.0)
        rock_high = (0.43, 0.44, 0.40, 1.0)
        rock_mid = (0.30, 0.31, 0.29, 1.0)
        moss_low = (0.08, 0.22, 0.07, 1.0)
        moss_high = (0.20, 0.39, 0.12, 1.0)

        # Main boulder, flattened where it meets the terrain.
        builder.add_ellipsoid(
            (0.0, 0.43, 0.0), (0.58, 0.47, 0.52), rock_low,
            color_top=rock_high, stacks=9, slices=12, noise=0.16,
            color_variation=0.10, flatten_bottom=0.0,
        )
        # Two smaller shoulders make the silhouette read as a natural cluster.
        builder.add_ellipsoid(
            (0.39, 0.19, 0.12), (0.31, 0.24, 0.29), rock_mid,
            color_top=(0.38, 0.39, 0.35, 1.0), stacks=8, slices=10,
            noise=0.18, color_variation=0.10, flatten_bottom=0.0,
        )
        builder.add_ellipsoid(
            (-0.37, 0.15, -0.16), (0.26, 0.20, 0.25), rock_mid,
            color_top=(0.35, 0.36, 0.32, 1.0), stacks=8, slices=10,
            noise=0.18, color_variation=0.10, flatten_bottom=0.0,
        )
        # Moss caps on the upper surfaces.
        builder.add_ellipsoid(
            (0.02, 0.84, 0.02), (0.43, 0.085, 0.37), moss_low,
            color_top=moss_high, stacks=6, slices=10, noise=0.12,
            color_variation=0.12,
        )
        builder.add_ellipsoid(
            (-0.36, 0.33, 0.16), (0.23, 0.065, 0.20), moss_low,
            color_top=moss_high, stacks=5, slices=8, noise=0.12,
            color_variation=0.12,
        )
        builder.add_ellipsoid(
            (0.40, 0.39, 0.12), (0.20, 0.055, 0.18), moss_low,
            color_top=moss_high, stacks=5, slices=8, noise=0.12,
            color_variation=0.12,
        )

        StoneGeometry._vao, StoneGeometry._vertex_count = builder.upload()

    @classmethod
    def get_vao(cls):
        return cls._vao

    @classmethod
    def get_vertex_count(cls):
        return cls._vertex_count


class Stone:
    def __init__(self, base_x, base_z, rotation_y=None, scale=None):
        self.base_x = base_x
        self.base_z = base_z
        self.rotation_y = rotation_y if rotation_y is not None else random.uniform(0, 360)
        self.geometry = StoneGeometry.get_instance()
        tint = random.uniform(0.88, 1.12)
        self.color = numpy.array([tint, tint, tint * 0.96], dtype=numpy.float32)
        if scale is None:
            self.scale_x = random.uniform(0.7, 1.3)
            self.scale_y = random.uniform(0.5, 1.2)
            self.scale_z = random.uniform(0.7, 1.3)
        elif isinstance(scale, (list, tuple)):
            self.scale_x, self.scale_y, self.scale_z = scale
        else:
            self.scale_x = self.scale_y = self.scale_z = float(scale)

        y = get_height(self.base_x, self.base_z)
        self.base_y = y
        self.visible = y >= 0.1
        self.model = build_transform_matrix(
            self.base_x, y, self.base_z, self.rotation_y, 1.0,
            scale_x=self.scale_x, scale_y=self.scale_y, scale_z=self.scale_z,
        )

    def _apply_globals(self, shader, view, projection, light_dir,
                       light_intensity, camera_pos):
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_vec3("uLightDir", light_dir)
        shader.set_float("uLightIntensity", light_intensity)
        if camera_pos is None:
            camera_pos = (0.0, 0.0, 0.0)
        shader.set_vec3("uCameraPos", camera_pos)
        shader.set_vec3("uFogColor", (0.1, 0.2, 0.3))
        shader.set_float("uFogStart", 1e9)
        shader.set_float("uFogEnd", 2e9)

    def draw(self, shader, view, projection, light_dir=(0.0, 1.0, 0.0),
             light_intensity=1.0, camera_pos=None, time=0.0):
        if not self.visible:
            return
        self._apply_globals(shader, view, projection, light_dir,
                            light_intensity, camera_pos)
        self.draw_bound(shader)

    def draw_bound(self, shader):
        if not self.visible:
            return
        shader.set_mat4("uModel", self.model)
        shader.set_vec3("uColor", self.color)
        glBindVertexArray(self.geometry.get_vao())
        glDrawElements(GL_TRIANGLES, self.geometry.get_vertex_count(), GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


# Descriptive aliases for the improved rock model.
RockGeometry = StoneGeometry
Rock = Stone


class StoneManager:
    def __init__(self, chunk_manager, chunk_size=16, spacing=1.0,
                 fog_color=(0.1, 0.2, 0.3), fog_start=1e9, fog_end=2e9):
        self.chunk_manager = chunk_manager
        self.shader = Shader(STONE_VERTEX_SHADER, STONE_FRAGMENT_SHADER)
        self.stones = {}
        self.loaded_chunks = set()
        self.fog_color = numpy.array(fog_color, dtype=numpy.float32)
        self.fog_start = float(fog_start)
        self.fog_end = float(fog_end)
        # Optional: skip rocks whose spot is already covered by a saved wall.
        self.wall_manager = None
        self.avoid_managers = ()
        self.waterfall_manager = None

    def _blocked(self, x, z, margin):
        wall_manager = getattr(self, 'wall_manager', None)
        if wall_manager is not None:
            for wall in getattr(wall_manager, 'walls', ()):
                if wall.overlaps_footprint(x, z, margin=margin):
                    return True
        for manager in getattr(self, 'avoid_managers', ()) or ():
            checker = getattr(manager, 'overlaps_circle', None)
            if callable(checker) and checker(x, z, margin):
                return True
        waterfall_manager = getattr(self, 'waterfall_manager', None)
        if waterfall_manager is not None:
            checker = getattr(waterfall_manager, 'overlaps_circle', None)
            if callable(checker) and checker(x, z, margin):
                return True
        return False

    def _overlaps_any_wall(self, x, z, margin):
        wall_manager = getattr(self, 'wall_manager', None)
        if wall_manager is None:
            return False
        for wall in getattr(wall_manager, 'walls', ()):
            if wall.overlaps_footprint(x, z, margin=margin):
                return True
        return False

    def update(self, dt=0.0):
        current_chunks = set(self.chunk_manager.chunks.keys())
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.stones.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                chunk = self.chunk_manager.chunks[chunk_key]
                stones_list = []
                kept_data = []
                removed = False
                for stone_data in chunk.stones:
                    if self._blocked(stone_data['x'], stone_data['z'], 0.9):
                        removed = True
                        continue
                    stone = Stone(
                        stone_data['x'],
                        stone_data['z'],
                        rotation_y=stone_data.get('rotation_y'),
                    )
                    stones_list.append(stone)
                    kept_data.append(stone_data)
                if removed:
                    chunk.stones = kept_data
                    self._persist_chunk(chunk_key, chunk)
                self.stones[chunk_key] = stones_list
                self.loaded_chunks.add(chunk_key)

    def _bind_shader(self, view, projection, light_dir, light_intensity,
                     camera_pos):
        shader = self.shader
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_vec3("uLightDir", light_dir)
        shader.set_float("uLightIntensity", light_intensity)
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
        for stones_list in self.stones.values():
            for stone in stones_list:
                stone.draw_bound(shader)

    def _persist_chunk(self, chunk_key, chunk):
        serializer = getattr(self.chunk_manager, 'serializer', None)
        if serializer is None:
            return
        portal_name = chunk.portal.name if getattr(chunk, 'portal', None) else None
        try:
            serializer.save_chunk(portal_name, chunk_key[0], chunk_key[1],
                                  chunk.vertices, chunk.indices,
                                  chunk.stones, chunk.trees)
        except Exception:
            pass

    def remove_in_area(self, wall):
        """Remove rocks whose body touches the wall footprint."""
        if wall is None:
            return 0
        removed = 0
        for chunk_key, stones_list in list(self.stones.items()):
            kept = []
            changed = False
            for stone in stones_list:
                scale = max(float(getattr(stone, 'scale_x', 1.0)),
                            float(getattr(stone, 'scale_z', 1.0)))
                margin = max(0.45, scale * 0.55)
                if wall.overlaps_footprint(stone.base_x, stone.base_z, margin=margin):
                    removed += 1
                    changed = True
                else:
                    kept.append(stone)
            if not changed:
                continue
            self.stones[chunk_key] = kept
            chunk = self.chunk_manager.chunks.get(chunk_key) if self.chunk_manager else None
            if chunk is not None:
                chunk.stones = [
                    data for data in chunk.stones
                    if not wall.overlaps_footprint(
                        data.get('x', 0.0), data.get('z', 0.0), margin=0.9)
                ]
                self._persist_chunk(chunk_key, chunk)
        return removed

    def shutdown(self):
        self.stones.clear()
        self.loaded_chunks.clear()


RockManager = StoneManager
