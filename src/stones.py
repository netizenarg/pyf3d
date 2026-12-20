import numpy
import math
import random
import ctypes

from OpenGL.GL import *

from camera import get_height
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

        base_vertices = numpy.array([
            [-0.4, -0.4,  0.4],
            [ 0.4, -0.4,  0.4],
            [ 0.4,  0.4,  0.4],
            [-0.4,  0.4,  0.4],
            [-0.4, -0.4, -0.4],
            [ 0.4, -0.4, -0.4],
            [ 0.4,  0.4, -0.4],
            [-0.4,  0.4, -0.4],
        ], dtype=numpy.float32)

        rng = random.Random(12345)
        vertices = base_vertices.copy()
        for i in range(len(vertices)):
            dx = rng.uniform(-0.15, 0.15)
            dy = rng.uniform(-0.15, 0.15)
            dz = rng.uniform(-0.15, 0.15)
            vertices[i] += [dx, dy, dz]

        indices = numpy.array([
            0,1,2, 0,2,3,
            4,5,6, 4,6,7,
            0,3,7, 0,7,4,
            1,2,6, 1,6,5,
            3,2,6, 3,6,7,
            0,1,5, 0,5,4
        ], dtype=numpy.uint32)

        StoneGeometry._vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        ebo = glGenBuffers(1)

        glBindVertexArray(StoneGeometry._vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3*4, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)

        glBindVertexArray(0)
        StoneGeometry._vertex_count = len(indices)

    @classmethod
    def get_vao(cls):
        return cls._vao

    @classmethod
    def get_vertex_count(cls):
        return cls._vertex_count


class Stone:
    def __init__(self, base_x, base_z, rotation_y=None):
        self.base_x = base_x
        self.base_z = base_z
        self.rotation_y = rotation_y if rotation_y is not None else random.uniform(0, 360)
        self.geometry = StoneGeometry.get_instance()
        shade = random.uniform(0.4, 0.7)
        self.color = numpy.array([shade, shade, shade], dtype=numpy.float32)
        self.scale_x = random.uniform(0.7, 1.3)
        self.scale_y = random.uniform(0.5, 1.2)
        self.scale_z = random.uniform(0.7, 1.3)

        # Precompute the model matrix (scale -> rotate -> translate)
        y = get_height(self.base_x, self.base_z)  # fixed Y position
        rad = math.radians(self.rotation_y)
        c = math.cos(rad)
        s = math.sin(rad)

        # Scale matrix
        scale = numpy.eye(4, dtype=numpy.float32)
        scale[0, 0] = self.scale_x
        scale[1, 1] = self.scale_y
        scale[2, 2] = self.scale_z

        # Rotation matrix
        rot = numpy.eye(4, dtype=numpy.float32)
        rot[0, 0] = c
        rot[0, 2] = s
        rot[2, 0] = -s
        rot[2, 2] = c

        # Combine: model = rot @ scale
        self.model = numpy.dot(rot, scale)
        # Apply translation
        self.model[0, 3] = self.base_x
        self.model[1, 3] = y
        self.model[2, 3] = self.base_z

    def draw(self, shader, view, projection):
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_mat4("uModel", self.model)
        shader.set_vec3("uColor", self.color)

        glBindVertexArray(self.geometry.get_vao())
        glDrawElements(GL_TRIANGLES, self.geometry.get_vertex_count(), GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


class StoneManager:
    def __init__(self, chunk_manager, chunk_size=16, spacing=1.0):
        self.chunk_manager = chunk_manager
        self.shader = Shader(STONE_VERTEX_SHADER, STONE_FRAGMENT_SHADER)
        self.stones = {}
        self.loaded_chunks = set()
        # Optional: skip rocks whose spot is already covered by a saved wall.
        self.wall_manager = None

    def _overlaps_any_wall(self, x, z, margin):
        wall_manager = getattr(self, 'wall_manager', None)
        if wall_manager is None:
            return False
        for wall in getattr(wall_manager, 'walls', ()):
            if wall.overlaps_footprint(x, z, margin=margin):
                return True
        return False

    def update(self):
        current_chunks = set(self.chunk_manager.chunks.keys())
        # Remove stones for unloaded chunks
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.stones.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)
        # Add stones for newly loaded chunks
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                chunk = self.chunk_manager.chunks[chunk_key]
                stones_list = []
                kept_data = []
                removed = False
                for stone_data in chunk.stones:
                    if self._overlaps_any_wall(stone_data['x'], stone_data['z'], 0.9):
                        removed = True
                        continue
                    stone = Stone(
                        stone_data['x'],
                        stone_data['z'],
                        rotation_y=stone_data.get('rotation_y')
                    )
                    stones_list.append(stone)
                    kept_data.append(stone_data)
                if removed:
                    chunk.stones = kept_data
                    self._persist_chunk(chunk_key, chunk)
                self.stones[chunk_key] = stones_list
                self.loaded_chunks.add(chunk_key)

    def draw(self, view, projection, light_dir, light_intensity):
        for stones_list in self.stones.values():
            for stone in stones_list:
                stone.draw(self.shader, view, projection)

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
                # Stone dimensions are regenerated at load time, so use the
                # largest possible scale when filtering the persisted data.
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
