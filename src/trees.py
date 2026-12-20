import numpy
import math
import random
import ctypes

from OpenGL.GL import *

from camera import get_height
from shaders.shader import Shader
from shaders.tree_shdr import TREE_VERTEX_SHADER_SRC, TREE_FRAGMENT_SHADER_SRC


class TreeGeometry:
    _instance = None
    _trunk_vao = None
    _trunk_vertex_count = 0
    _foliage_vao = None
    _foliage_vertex_count = 0
    _trunk_texture = None
    _foliage_texture = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if TreeGeometry._trunk_vao is not None:
            return
        self._build_trunk_cylinder()
        self._build_foliage_sphere()
        self._create_textures()

    def _build_trunk_cylinder(self, radius=0.3, height=1.5, segments=12):
        vertices = []  # each vertex: pos(3), normal(3), texcoord(2)
        indices = []

        for i in range(segments + 1):
            angle = 2 * math.pi * i / segments
            x = radius * math.cos(angle)
            z = radius * math.sin(angle)
            nx = math.cos(angle)
            nz = math.sin(angle)
            u = i / segments
            # bottom vertex
            vertices.append([x, 0.0, z, nx, 0, nz, u, 1.0])
            # top vertex
            vertices.append([x, height, z, nx, 0, nz, u, 0.0])

        for i in range(segments):
            i0 = i * 2
            i1 = i0 + 1
            i2 = (i + 1) * 2
            i3 = i2 + 1
            indices.extend([i0, i1, i2, i1, i3, i2])

        # Bottom cap
        center_idx = len(vertices)
        vertices.append([0, 0.0, 0, 0, -1, 0, 0.5, 0.5])
        for i in range(segments):
            i0 = i * 2
            i1 = ((i + 1) % segments) * 2
            indices.extend([center_idx, i0, i1])

        # Top cap
        center_idx = len(vertices)
        vertices.append([0, height, 0, 0, 1, 0, 0.5, 0.5])
        for i in range(segments):
            i0 = i * 2 + 1
            i1 = ((i + 1) % segments) * 2 + 1
            indices.extend([center_idx, i1, i0])

        vertices_arr = numpy.array(vertices, dtype=numpy.float32).flatten()
        indices_arr = numpy.array(indices, dtype=numpy.uint32)

        TreeGeometry._trunk_vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        ebo = glGenBuffers(1)

        glBindVertexArray(TreeGeometry._trunk_vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices_arr.nbytes, vertices_arr, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices_arr.nbytes, indices_arr, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8*4, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8*4, ctypes.c_void_p(3*4))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8*4, ctypes.c_void_p(6*4))
        glEnableVertexAttribArray(2)

        glBindVertexArray(0)
        TreeGeometry._trunk_vertex_count = len(indices)

    def _build_foliage_sphere(self, radius=0.6, stacks=16, slices=16):
        vertices = []
        indices = []

        for i in range(stacks + 1):
            theta = math.pi * i / stacks
            sin_theta = math.sin(theta)
            cos_theta = math.cos(theta)
            v = 1.0 - (i / stacks)
            for j in range(slices + 1):
                phi = 2 * math.pi * j / slices
                sin_phi = math.sin(phi)
                cos_phi = math.cos(phi)
                u = j / slices
                x = radius * sin_theta * cos_phi
                y = radius * cos_theta
                z = radius * sin_theta * sin_phi
                nx = x / radius
                ny = y / radius
                nz = z / radius
                norm = math.sqrt(nx*nx + ny*ny + nz*nz)
                if norm > 0:
                    nx /= norm
                    ny /= norm
                    nz /= norm
                vertices.append([x, y, z, nx, ny, nz, u, v])

        for i in range(stacks):
            for j in range(slices):
                i0 = i * (slices + 1) + j
                i1 = i0 + 1
                i2 = (i + 1) * (slices + 1) + j
                i3 = i2 + 1
                indices.extend([i0, i2, i1, i1, i2, i3])

        vertices_arr = numpy.array(vertices, dtype=numpy.float32).flatten()
        indices_arr = numpy.array(indices, dtype=numpy.uint32)

        TreeGeometry._foliage_vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        ebo = glGenBuffers(1)

        glBindVertexArray(TreeGeometry._foliage_vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices_arr.nbytes, vertices_arr, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices_arr.nbytes, indices_arr, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 8*4, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 8*4, ctypes.c_void_p(3*4))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, 8*4, ctypes.c_void_p(6*4))
        glEnableVertexAttribArray(2)

        glBindVertexArray(0)
        TreeGeometry._foliage_vertex_count = len(indices)

    def _create_textures(self):
        # Simple brown texture for trunk
        trunk_size = 32
        trunk_data = numpy.zeros((trunk_size, trunk_size, 4), dtype=numpy.uint8)
        trunk_data[:, :] = [139, 69, 19, 255]  # brown
        TreeGeometry._trunk_texture = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, TreeGeometry._trunk_texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, trunk_size, trunk_size, 0, GL_RGBA, GL_UNSIGNED_BYTE, trunk_data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

        # Simple green texture for foliage
        foliage_size = 32
        foliage_data = numpy.zeros((foliage_size, foliage_size, 4), dtype=numpy.uint8)
        foliage_data[:, :] = [34, 139, 34, 255]  # forest green
        TreeGeometry._foliage_texture = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, TreeGeometry._foliage_texture)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, foliage_size, foliage_size, 0, GL_RGBA, GL_UNSIGNED_BYTE, foliage_data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)

        glBindTexture(GL_TEXTURE_2D, 0)

    @classmethod
    def get_trunk_vao(cls):
        return cls._trunk_vao

    @classmethod
    def get_trunk_vertex_count(cls):
        return cls._trunk_vertex_count

    @classmethod
    def get_trunk_texture(cls):
        return cls._trunk_texture

    @classmethod
    def get_foliage_vao(cls):
        return cls._foliage_vao

    @classmethod
    def get_foliage_vertex_count(cls):
        return cls._foliage_vertex_count

    @classmethod
    def get_foliage_texture(cls):
        return cls._foliage_texture


class Tree:
    def __init__(self, base_x, base_z, trunk_height=1.5, foliage_radius=0.6, rotation_y=None):
        self.base_x = base_x
        self.base_z = base_z
        self.trunk_height = trunk_height
        self.foliage_radius = foliage_radius
        self.rotation_y = rotation_y if rotation_y is not None else random.uniform(0, 360)
        self.geometry = TreeGeometry.get_instance()

    def draw(self, shader, view, projection, light_dir, light_intensity):
        y = get_height(self.base_x, self.base_z)
        if y < 0.1:
            return

        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_vec3("uLightDir", light_dir)
        shader.set_float("uLightIntensity", light_intensity)

        # Build model matrix: rotation then translation
        rad = math.radians(self.rotation_y)
        c = math.cos(rad)
        s = math.sin(rad)
        model = numpy.array([
            [c, 0, s, 0],
            [0, 1, 0, 0],
            [-s, 0, c, 0],
            [0, 0, 0, 1]
        ], dtype=numpy.float32)
        model[0, 3] = self.base_x
        model[1, 3] = y
        model[2, 3] = self.base_z

        # Draw trunk
        shader.set_mat4("uModel", model)
        shader.set_int("uPart", 0)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.geometry.get_trunk_texture())
        shader.set_int("uTrunkTexture", 0)
        glBindVertexArray(self.geometry.get_trunk_vao())
        glDrawElements(GL_TRIANGLES, self.geometry.get_trunk_vertex_count(), GL_UNSIGNED_INT, None)

        # Draw foliage
        foliage_model = model.copy()
        foliage_model[1, 3] = y + self.trunk_height
        shader.set_mat4("uModel", foliage_model)
        shader.set_int("uPart", 1)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.geometry.get_foliage_texture())
        shader.set_int("uFoliageTexture", 0)
        glBindVertexArray(self.geometry.get_foliage_vao())
        glDrawElements(GL_TRIANGLES, self.geometry.get_foliage_vertex_count(), GL_UNSIGNED_INT, None)

        # Reset state
        glBindVertexArray(0)
        glBindTexture(GL_TEXTURE_2D, 0)


class TreeManager:
    def __init__(self, chunk_manager, chunk_size=16, spacing=1.0):
        self.chunk_manager = chunk_manager
        self.shader = Shader(TREE_VERTEX_SHADER_SRC, TREE_FRAGMENT_SHADER_SRC)
        self.trees = {}
        self.loaded_chunks = set()
        # Optional: skip trees whose spot is already covered by a saved wall.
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
        # Remove items for unloaded chunks
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.trees.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)
        # Add items for newly loaded chunks
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                chunk = self.chunk_manager.chunks[chunk_key]
                trees_list = []
                kept_data = []
                removed = False
                for tree_data in chunk.trees:
                    margin = max(0.45, float(tree_data.get('foliage_radius', 0.6)))
                    if self._overlaps_any_wall(tree_data['x'], tree_data['z'], margin):
                        removed = True
                        continue
                    tree = Tree(
                        tree_data['x'],
                        tree_data['z'],
                        trunk_height=tree_data.get('trunk_height', 1.5),
                        foliage_radius=tree_data.get('foliage_radius', 0.6),
                        rotation_y=tree_data.get('rotation_y')
                    )
                    trees_list.append(tree)
                    kept_data.append(tree_data)
                if removed:
                    chunk.trees = kept_data
                    self._persist_chunk(chunk_key, chunk)
                self.trees[chunk_key] = trees_list
                self.loaded_chunks.add(chunk_key)

    def draw(self, view, projection, light_dir, light_intensity):
        for trees_list in self.trees.values():
            for tree in trees_list:
                tree.draw(self.shader, view, projection, light_dir, light_intensity)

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
        """Remove trees whose trunk/foliage touches the wall footprint.

        Both the live objects and the chunk data are filtered so the removal
        survives a chunk unload/reload.  Returns the number removed.
        """
        if wall is None:
            return 0
        removed = 0
        for chunk_key, trees_list in list(self.trees.items()):
            kept = []
            changed = False
            for tree in trees_list:
                margin = max(0.45, float(getattr(tree, 'foliage_radius', 0.6)))
                if wall.overlaps_footprint(tree.base_x, tree.base_z, margin=margin):
                    removed += 1
                    changed = True
                else:
                    kept.append(tree)
            if not changed:
                continue
            self.trees[chunk_key] = kept
            chunk = self.chunk_manager.chunks.get(chunk_key) if self.chunk_manager else None
            if chunk is not None:
                chunk.trees = [
                    data for data in chunk.trees
                    if not wall.overlaps_footprint(
                        data.get('x', 0.0), data.get('z', 0.0),
                        margin=max(0.45, float(data.get('foliage_radius', 0.6))))
                ]
                self._persist_chunk(chunk_key, chunk)
        return removed

    def shutdown(self):
        self.trees.clear()
        self.loaded_chunks.clear()
