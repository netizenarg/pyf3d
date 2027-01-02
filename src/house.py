"""Jungle thatched-roof huts.

The original square house is replaced by a round hut with curved walls,
an oversized thatched cone roof, a curved door and curved transparent windows.
The wall length and width are increased fivefold (1.5 -> 7.5).
"""

import math
import random
import ctypes

import numpy
from OpenGL.GL import *

from camera import get_height
from shaders.shader import Shader
from shaders.house_shdr import HOUSE_VERTEX_SHADER_SRC, HOUSE_FRAGMENT_SHADER_SRC

HOUSE_WALL_LENGTH = 7.5
HOUSE_WALL_WIDTH = 7.5
HOUSE_WALL_HEIGHT = 1.8
HOUSE_ROOF_HEIGHT = 2.4
HOUSE_DOOR_WIDTH = 2.0

# Descriptive aliases used by newer code / documentation.
HUT_WALL_LENGTH = HOUSE_WALL_LENGTH
HUT_WALL_WIDTH = HOUSE_WALL_WIDTH
HUT_WALL_HEIGHT = HOUSE_WALL_HEIGHT
HUT_ROOF_HEIGHT = HOUSE_ROOF_HEIGHT


class HouseGeometry:
    """Singleton that builds a thatched round hut mesh."""

    _instance = None
    _vao_opaque = None
    _vertex_count_opaque = 0
    _vao_windows = None
    _vertex_count_windows = 0

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if HouseGeometry._vao_opaque is not None:
            return
        self._build_house()

    def _build_house(self, width=HOUSE_WALL_LENGTH, depth=HOUSE_WALL_WIDTH,
                     wall_height=HOUSE_WALL_HEIGHT,
                     roof_height=HOUSE_ROOF_HEIGHT):
        vertices_opaque = []   # pos(3), normal(3), color(4)
        indices_opaque = []
        vertices_windows = []
        indices_windows = []

        rx = width * 0.5
        rz = depth * 0.5
        h = wall_height

        # RGBA colours.
        wall_color = (0.78, 0.66, 0.47, 1.0)       # warm clay plaster
        wall_shadow = (0.66, 0.54, 0.37, 1.0)
        base_color = (0.42, 0.32, 0.21, 1.0)       # timber / stone plinth
        door_color = (0.42, 0.24, 0.10, 1.0)       # dark wood door
        door_color_light = (0.52, 0.32, 0.15, 1.0)
        window_color = (0.50, 0.80, 1.00, 0.48)    # transparent pane
        lashing_color = (0.35, 0.24, 0.12, 1.0)
        roof_bottom = (0.58, 0.44, 0.20, 1.0)
        roof_top = (0.82, 0.69, 0.38, 1.0)
        roof_fringe = (0.45, 0.33, 0.14, 1.0)

        def add_quad(target_vertices, target_indices, points, normals, color):
            base = len(target_vertices) // 10
            for point, normal in zip(points, normals):
                target_vertices.extend([*point, *normal, *color])
            target_indices.extend([base, base + 1, base + 2,
                                   base, base + 2, base + 3])

        def angle_point(theta, y, radius_scale=1.0):
            return (math.sin(theta) * rx * radius_scale, y,
                    math.cos(theta) * rz * radius_scale)

        def angle_normal(theta):
            nx = math.sin(theta) / max(rx, 1e-5)
            nz = math.cos(theta) / max(rz, 1e-5)
            length = math.hypot(nx, nz)
            if length < 1e-8:
                return (0.0, 0.0, 1.0)
            return (nx / length, 0.0, nz / length)

        def add_curved_quad(theta0, theta1, y0, y1, color,
                            radius_scale=1.0, target="opaque"):
            n0 = angle_normal(theta0)
            n1 = angle_normal(theta1)
            points = [
                angle_point(theta0, y0, radius_scale),
                angle_point(theta1, y0, radius_scale),
                angle_point(theta1, y1, radius_scale),
                angle_point(theta0, y1, radius_scale),
            ]
            normals = [n0, n1, n1, n0]
            if target == "windows":
                add_quad(vertices_windows, indices_windows, points, normals, color)
            else:
                add_quad(vertices_opaque, indices_opaque, points, normals, color)

        # ------------------------------------------------------------
        #  Openings.  The door is at the front (+Z); three windows are
        #  evenly spaced around the remaining wall.
        # ------------------------------------------------------------
        door_w = HOUSE_DOOR_WIDTH
        # The doorway is cut through the full wall height so the player can
        # always pass at every hut scale (the collision code matches this).
        door_h = h
        door_half = math.asin(min(0.95, (door_w * 0.5) / max(rx, 1e-5)))

        win_w = 0.9
        win_h = 0.7
        win_centers = (math.pi, 2.0 * math.pi / 3.0, -2.0 * math.pi / 3.0)
        win_half = math.asin(min(0.60, (win_w * 0.5) / max(rx, 1e-5)))
        win_y_min = h * 0.55 - win_h * 0.5
        win_y_max = h * 0.55 + win_h * 0.5

        # Build exact angular cuts so the openings line up cleanly.
        segment_count = 72
        cuts = {2.0 * math.pi * i / segment_count for i in range(segment_count)}
        cuts.add(-door_half)
        cuts.add(door_half)
        for center in win_centers:
            for edge in (center - win_half, center + win_half):
                cuts.add(edge)
        angles = sorted(cuts)

        def angle_in(angle, center, half):
            delta = (angle - center + math.pi) % (2.0 * math.pi) - math.pi
            return abs(delta) <= half + 1e-9

        for i in range(len(angles)):
            theta0 = angles[i]
            theta1 = angles[i + 1] if i + 1 < len(angles) else angles[0] + 2.0 * math.pi
            if theta1 - theta0 < 1e-6:
                continue
            middle = (theta0 + theta1) * 0.5
            if angle_in(middle, 0.0, door_half):
                # Wall above the doorway.
                if door_h < h:
                    add_curved_quad(theta0, theta1, door_h, h, wall_color)
            elif any(angle_in(middle, center, win_half) for center in win_centers):
                add_curved_quad(theta0, theta1, 0.0, win_y_min, wall_color)
                add_curved_quad(theta0, theta1, win_y_max, h, wall_color)
            else:
                # Subtle alternating shade keeps the round wall readable.
                color = wall_color if (i % 2 == 0) else (
                    (wall_color[0] * 0.97, wall_color[1] * 0.97,
                     wall_color[2] * 0.97, 1.0))
                add_curved_quad(theta0, theta1, 0.0, h, color)

        # Open door leaf, hinged at the left jamb and swung into the hut.  The
        # doorway itself stays clear so the player can walk in and out.
        hinge_x, _, hinge_z = angle_point(-door_half, 0.0, 1.0)
        leaf_width = 2.0 * rx * math.sin(door_half)
        open_angle = math.radians(68.0)
        leaf_dir_x = math.cos(open_angle)
        leaf_dir_z = -math.sin(open_angle)
        leaf_normal = (-leaf_dir_z, 0.0, leaf_dir_x)
        leaf_normal_len = math.hypot(leaf_normal[0], leaf_normal[2])
        leaf_normal = (leaf_normal[0] / leaf_normal_len, 0.0,
                       leaf_normal[2] / leaf_normal_len)
        leaf_bottom = 0.02
        leaf_top = h - 0.05
        for i in range(2):
            f0 = i * 0.5
            f1 = (i + 1) * 0.5
            p0 = (hinge_x + leaf_dir_x * leaf_width * f0, 0.0,
                  hinge_z + leaf_dir_z * leaf_width * f0)
            p1 = (hinge_x + leaf_dir_x * leaf_width * f1, 0.0,
                  hinge_z + leaf_dir_z * leaf_width * f1)
            points = [
                (p0[0], leaf_bottom, p0[2]),
                (p1[0], leaf_bottom, p1[2]),
                (p1[0], leaf_top, p1[2]),
                (p0[0], leaf_top, p0[2]),
            ]
            add_quad(vertices_opaque, indices_opaque, points,
                     [leaf_normal] * 4,
                     door_color if i == 0 else door_color_light)

        # Curved transparent window panes.
        for center in win_centers:
            steps = 4
            for i in range(steps):
                t0 = center - win_half + (2.0 * win_half) * i / steps
                t1 = center - win_half + (2.0 * win_half) * (i + 1) / steps
                add_curved_quad(t0, t1, win_y_min, win_y_max, window_color,
                                radius_scale=0.996, target="windows")

        # ------------------------------------------------------------
        #  Timber plinth and wall-top lashing bands.
        # ------------------------------------------------------------
        for i in range(segment_count):
            t0 = 2.0 * math.pi * i / segment_count
            t1 = 2.0 * math.pi * (i + 1) / segment_count
            if angle_in((t0 + t1) * 0.5, 0.0, door_half + 1e-6):
                # Keep the doorway clear of the plinth and top lashing.
                continue
            add_curved_quad(t0, t1, -0.05, 0.24, base_color,
                            radius_scale=1.015)
            add_curved_quad(t0, t1, h - 0.12, h, lashing_color,
                            radius_scale=1.012)

        # ------------------------------------------------------------
        #  Thatched cone roof.
        # ------------------------------------------------------------
        eave_radius = max(rx, rz) + 0.45
        eave_y = h - 0.12
        apex_y = h + roof_height
        roof_segments = 72
        tiers = 6
        roof_scale_x = eave_radius / max(rx, 1e-5)
        roof_scale_z = eave_radius / max(rz, 1e-5)

        def roof_point(theta, t, radius_offset=0.0):
            radius = eave_radius * (1.0 - t) + radius_offset
            return (math.sin(theta) * radius, eave_y + roof_height * t,
                    math.cos(theta) * radius)

        def roof_normal(theta):
            # Normal to the sloped cone surface.
            hx = roof_height * math.sin(theta)
            hz = roof_height * math.cos(theta)
            n = numpy.array([hx, eave_radius, hz], dtype=numpy.float64)
            length = numpy.linalg.norm(n)
            return tuple((n / length).tolist())

        straw_palette = [
            (0.72, 0.58, 0.29, 1.0),
            (0.60, 0.47, 0.21, 1.0),
            (0.78, 0.64, 0.34, 1.0),
            (0.56, 0.43, 0.19, 1.0),
        ]
        for tier in range(tiers):
            t0 = tier / tiers
            t1 = (tier + 1) / tiers
            blend = (t0 + t1) * 0.5
            for i in range(roof_segments):
                a0 = 2.0 * math.pi * i / roof_segments
                a1 = 2.0 * math.pi * (i + 1) / roof_segments
                base_palette = straw_palette[(i + tier * 2) % len(straw_palette)]
                color = (
                    base_palette[0] * (1.0 - 0.18 * blend) + roof_top[0] * 0.18 * blend,
                    base_palette[1] * (1.0 - 0.18 * blend) + roof_top[1] * 0.18 * blend,
                    base_palette[2] * (1.0 - 0.18 * blend) + roof_top[2] * 0.18 * blend,
                    1.0,
                )
                points = [
                    roof_point(a0, t0), roof_point(a1, t0),
                    roof_point(a1, t1), roof_point(a0, t1),
                ]
                n0 = roof_normal(a0)
                n1 = roof_normal(a1)
                add_quad(vertices_opaque, indices_opaque, points,
                         [n0, n1, n1, n0], color)

        # Hanging thatch fringe around the eave.
        fringe_segments = 72
        for i in range(fringe_segments):
            a0 = 2.0 * math.pi * i / fringe_segments
            a1 = 2.0 * math.pi * (i + 1) / fringe_segments
            mid = (a0 + a1) * 0.5
            outer_top = (math.sin(mid) * (eave_radius + 0.02), eave_y + 0.02,
                         math.cos(mid) * (eave_radius + 0.02))
            outer_bottom = (math.sin(mid) * (eave_radius - 0.20),
                            eave_y - 0.42 - 0.10 * math.sin(i * 2.7),
                            math.cos(mid) * (eave_radius - 0.20))
            # Two triangles per segment create a ragged straw edge.
            for k in range(2):
                b0 = a0 + (a1 - a0) * k * 0.5
                b1 = a0 + (a1 - a0) * (k + 1) * 0.5
                p0 = (math.sin(b0) * (eave_radius + 0.02), eave_y + 0.02,
                      math.cos(b0) * (eave_radius + 0.02))
                p1 = (math.sin(b1) * (eave_radius + 0.02), eave_y + 0.02,
                      math.cos(b1) * (eave_radius + 0.02))
                tri = (p0, p1, outer_bottom)
                base = len(vertices_opaque) // 10
                n = (math.sin(mid), 0.35, math.cos(mid))
                length = math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
                n = (n[0] / length, n[1] / length, n[2] / length)
                color = roof_fringe if (i + k) % 3 else (0.36, 0.26, 0.11, 1.0)
                for point in tri:
                    vertices_opaque.extend([*point, *n, *color])
                indices_opaque.extend([base, base + 1, base + 2])

        # A small tied thatch bundle at the apex.
        cap_y_bottom = apex_y - 0.22
        cap_radius = 0.30
        cap_segments = 10
        for i in range(cap_segments):
            a0 = 2.0 * math.pi * i / cap_segments
            a1 = 2.0 * math.pi * (i + 1) / cap_segments
            p0 = (math.sin(a0) * cap_radius, cap_y_bottom,
                  math.cos(a0) * cap_radius)
            p1 = (math.sin(a1) * cap_radius, cap_y_bottom,
                  math.cos(a1) * cap_radius)
            apex = (0.0, apex_y + 0.30, 0.0)
            base = len(vertices_opaque) // 10
            n = roof_normal((a0 + a1) * 0.5)
            for point in (p0, p1, apex):
                vertices_opaque.extend([*point, *n, *roof_top])
            indices_opaque.extend([base, base + 1, base + 2])

        # ------------------------------------------------------------
        #  Upload opaque geometry.
        # ------------------------------------------------------------
        vertices_arr_opaque = numpy.array(vertices_opaque, dtype=numpy.float32)
        indices_arr_opaque = numpy.array(indices_opaque, dtype=numpy.uint32)

        HouseGeometry._vao_opaque = glGenVertexArrays(1)
        vbo_opaque = glGenBuffers(1)
        ebo_opaque = glGenBuffers(1)

        glBindVertexArray(HouseGeometry._vao_opaque)
        glBindBuffer(GL_ARRAY_BUFFER, vbo_opaque)
        glBufferData(GL_ARRAY_BUFFER, vertices_arr_opaque.nbytes,
                     vertices_arr_opaque, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_opaque)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices_arr_opaque.nbytes,
                     indices_arr_opaque, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 10 * 4, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 10 * 4, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, 10 * 4, ctypes.c_void_p(6 * 4))
        glEnableVertexAttribArray(2)

        glBindVertexArray(0)
        HouseGeometry._vertex_count_opaque = len(indices_opaque)

        # ------------------------------------------------------------
        #  Upload transparent window geometry.
        # ------------------------------------------------------------
        if vertices_windows:
            vertices_arr_windows = numpy.array(vertices_windows, dtype=numpy.float32)
            indices_arr_windows = numpy.array(indices_windows, dtype=numpy.uint32)

            HouseGeometry._vao_windows = glGenVertexArrays(1)
            vbo_windows = glGenBuffers(1)
            ebo_windows = glGenBuffers(1)

            glBindVertexArray(HouseGeometry._vao_windows)
            glBindBuffer(GL_ARRAY_BUFFER, vbo_windows)
            glBufferData(GL_ARRAY_BUFFER, vertices_arr_windows.nbytes,
                         vertices_arr_windows, GL_STATIC_DRAW)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo_windows)
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices_arr_windows.nbytes,
                         indices_arr_windows, GL_STATIC_DRAW)

            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 10 * 4, ctypes.c_void_p(0))
            glEnableVertexAttribArray(0)
            glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 10 * 4, ctypes.c_void_p(3 * 4))
            glEnableVertexAttribArray(1)
            glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, 10 * 4, ctypes.c_void_p(6 * 4))
            glEnableVertexAttribArray(2)

            glBindVertexArray(0)
            HouseGeometry._vertex_count_windows = len(indices_windows)

    @classmethod
    def get_vao_opaque(cls):
        return cls._vao_opaque

    @classmethod
    def get_vertex_count_opaque(cls):
        return cls._vertex_count_opaque

    @classmethod
    def get_vao_windows(cls):
        return cls._vao_windows

    @classmethod
    def get_vertex_count_windows(cls):
        return cls._vertex_count_windows


class House:
    def __init__(self, base_x, base_z, rotation_y=None, scale=1.0):
        self.base_x = base_x
        self.base_z = base_z
        self.rotation_y = rotation_y if rotation_y is not None else random.uniform(0, 360)
        self.scale = scale
        self.geometry = HouseGeometry.get_instance()
        self.base_width = HOUSE_WALL_LENGTH * scale
        self.base_depth = HOUSE_WALL_WIDTH * scale
        self.wall_height = HOUSE_WALL_HEIGHT * scale
        self.roof_height = HOUSE_ROOF_HEIGHT * scale
        self.radius = max(self.base_width, self.base_depth) * 0.5
        self.collision_radius = self.radius * 1.04
        self.ground_y = get_height(base_x, base_z)
        self.center_y = self.ground_y + self.wall_height * 0.5
        self.top_y = self.ground_y + self.wall_height + self.roof_height
        # The doorway is a full-height gap centred on the local +Z axis.
        self.door_half_width = HOUSE_DOOR_WIDTH * 0.5 * scale

    def get_collision_center(self):
        return (self.base_x, self.center_y, self.base_z)

    def to_local(self, x, z):
        """Convert a world XZ point into the hut's rotated local frame."""
        dx = x - self.base_x
        dz = z - self.base_z
        rad = math.radians(self.rotation_y)
        c, s = math.cos(rad), math.sin(rad)
        return c * dx - s * dz, s * dx + c * dz

    def vertical_overlap(self, point_y, body_height=1.5):
        """Whether a body ending at ``point_y`` overlaps the hut vertically.

        Player positions are eye-level, so the body spans
        ``[point_y - body_height, point_y]``.  Walls are blocked up to the
        roof apex so the player cannot jump over the hut wall into it.
        """
        body_top = point_y
        body_bottom = point_y - max(float(body_height), 0.1)
        return body_top > self.ground_y and body_bottom < self.top_y

    def point_in_door(self, x, z, radius=0.0):
        """Whether a circular body centred at ``x, z`` fits through the door."""
        local_x, local_z = self.to_local(x, z)
        clearance = self.door_half_width - float(radius)
        if clearance <= 0.0 or local_z <= 0.0:
            return False
        distance = math.hypot(local_x, local_z)
        if abs(distance - self.radius) > max(float(radius), 0.35):
            return False
        return abs(local_x) <= clearance

    def wall_intersects(self, x, z, radius=0.5):
        """Whether a circle at ``x, z`` touches the cylindrical wall ring."""
        dx = x - self.base_x
        dz = z - self.base_z
        distance = math.hypot(dx, dz)
        if distance >= self.radius + radius or distance <= self.radius - radius:
            return False
        if self.point_in_door(x, z, radius):
            return False
        return True
    def draw(self, shader, view, projection, light_dir, light_intensity):
        y = get_height(self.base_x, self.base_z)
        if y < 0.1:
            return

        # Save OpenGL state.
        blend_was_on = glIsEnabled(GL_BLEND)
        depth_test_was_on = glIsEnabled(GL_DEPTH_TEST)
        cull_face_was_on = glIsEnabled(GL_CULL_FACE)

        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_vec3("uLightDir", light_dir)
        shader.set_float("uLightIntensity", light_intensity)

        rad = math.radians(self.rotation_y)
        c = math.cos(rad)
        s = math.sin(rad)
        model = numpy.array([
            [c * self.scale, 0, s * self.scale, 0],
            [0, self.scale, 0, 0],
            [-s * self.scale, 0, c * self.scale, 0],
            [0, 0, 0, 1]
        ], dtype=numpy.float32)
        model[0, 3] = self.base_x
        model[1, 3] = y
        model[2, 3] = self.base_z

        shader.set_mat4("uModel", model)

        # 1. Draw opaque parts - blending must be OFF.
        glDisable(GL_BLEND)
        glBindVertexArray(self.geometry.get_vao_opaque())
        glDrawElements(GL_TRIANGLES, self.geometry.get_vertex_count_opaque(),
                       GL_UNSIGNED_INT, None)

        # 2. Draw transparent windows with depth testing enabled but depth
        #    writes disabled.
        if self.geometry.get_vao_windows() is not None:
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glDepthMask(GL_FALSE)
            glDisable(GL_CULL_FACE)

            glBindVertexArray(self.geometry.get_vao_windows())
            glDrawElements(GL_TRIANGLES, self.geometry.get_vertex_count_windows(),
                           GL_UNSIGNED_INT, None)

            glDepthMask(GL_TRUE)
            if cull_face_was_on:
                glEnable(GL_CULL_FACE)

        if blend_was_on:
            glEnable(GL_BLEND)
        else:
            glDisable(GL_BLEND)

        if not depth_test_was_on:
            glDisable(GL_DEPTH_TEST)

        glBindVertexArray(0)


class HouseManager:
    def __init__(self, chunk_manager, chunk_size=16, spacing=1.0,
                 house_probability=0.2):
        self.chunk_manager = chunk_manager
        self.shader = Shader(HOUSE_VERTEX_SHADER_SRC, HOUSE_FRAGMENT_SHADER_SRC)
        self.houses = {}          # chunk_key -> list of House objects
        self.loaded_chunks = set()
        self.house_probability = house_probability
        self.avoid_managers = ()
        self.exclude_chunks = set()

    def _should_chunk_have_house(self, cx, cz):
        """Deterministic check whether chunk (cx, cz) contains a house."""
        rng = random.Random((cx * 73856093) ^ (cz * 19349663))
        return rng.random() < self.house_probability

    def _blocked(self, x, z, radius):
        for manager in getattr(self, 'avoid_managers', ()) or ():
            checker = getattr(manager, 'overlaps_circle', None)
            if callable(checker) and checker(x, z, radius):
                return True
        return False

    def _generate_houses_for_chunk(self, chunk_key, chunk):
        """Generate a hut for a chunk (called once when the chunk loads)."""
        cx, cz = chunk_key
        if chunk_key in getattr(self, 'exclude_chunks', set()):
            return []
        if not self._should_chunk_have_house(cx, cz):
            return []

        chunk_size = self.chunk_manager.chunk_size
        spacing = self.chunk_manager.spacing
        phys_size = (chunk_size - 1) * spacing
        origin_x = cx * phys_size
        origin_z = cz * phys_size

        # Same seed for consistent placement inside the chunk.
        rng = random.Random((cx * 73856093) ^ (cz * 19349663))
        scale = rng.uniform(0.8, 1.2)
        rotation = rng.uniform(0, 360)
        radius = max(HOUSE_WALL_LENGTH, HOUSE_WALL_WIDTH) * 0.5 * scale
        margin = radius + 0.45
        if phys_size <= margin * 2.0:
            return []
        for _ in range(10):
            base_x = origin_x + rng.uniform(margin, phys_size - margin)
            base_z = origin_z + rng.uniform(margin, phys_size - margin)
            if self._blocked(base_x, base_z, radius * 1.05):
                continue
            return [House(base_x, base_z, rotation, scale)]
        return []

    def update(self):
        current_chunks = set(self.chunk_manager.chunks.keys())

        # Remove houses from unloaded chunks.
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.houses.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)

        # Add houses for newly loaded chunks.
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                chunk = self.chunk_manager.chunks[chunk_key]
                if not hasattr(chunk, 'houses'):
                    chunk.houses = []   # extend chunk data structure
                if chunk_key not in self.houses:
                    new_houses = self._generate_houses_for_chunk(chunk_key, chunk)
                    if new_houses:
                        chunk.houses = [{'x': h.base_x, 'z': h.base_z,
                                         'rotation_y': h.rotation_y,
                                         'scale': h.scale}
                                        for h in new_houses]
                        self.houses[chunk_key] = new_houses
                    else:
                        self.houses[chunk_key] = []
                self.loaded_chunks.add(chunk_key)

    def overlaps_circle(self, x, z, radius):
        for houses_list in self.houses.values():
            for house in houses_list:
                margin = house.collision_radius + radius
                dx = x - house.base_x
                dz = z - house.base_z
                if dx * dx + dz * dz < margin * margin:
                    return True
        return False

    def point_inside(self, point, margin=0.0):
        """Whether an XZ point lies inside a hut's interior footprint."""
        if isinstance(point, (tuple, list, numpy.ndarray)) and len(point) >= 3:
            px, pz = float(point[0]), float(point[2])
        else:
            px, pz = float(point[0]), float(point[1])
        for house in self._iter_houses():
            if math.hypot(px - house.base_x, pz - house.base_z) < house.radius - margin:
                return True
        return False

    def collides_with_solid_footprint(self, point, player_radius=0.5,
                                      player_height=1.5):
        """Treat a hut as a solid disc (used by navigation when outside)."""
        px, py, pz = point
        for house in self._iter_houses():
            if not house.vertical_overlap(py, player_height):
                continue
            dx = px - house.base_x
            dz = pz - house.base_z
            limit = house.radius + player_radius
            if dx * dx + dz * dz < limit * limit:
                return True
        return False

    def navigation_collides(self, point, player_radius=0.5, player_height=1.5,
                            start=None, goal=None):
        """AI navigation test: walls are solid except for an intended visit.

        When the mover or its destination is inside a particular hut, that hut
        uses the hollow wall-ring test (so the doorway is usable).  Otherwise
        the whole footprint is solid, which makes the AI walk around huts
        instead of trying to cut through them.
        """
        px, py, pz = point
        start_x = start_z = goal_x = goal_z = None
        if start is not None:
            if len(start) >= 3:
                start_x, start_z = float(start[0]), float(start[2])
            else:
                start_x, start_z = float(start[0]), float(start[1])
        if goal is not None:
            if len(goal) >= 3:
                goal_x, goal_z = float(goal[0]), float(goal[2])
            else:
                goal_x, goal_z = float(goal[0]), float(goal[1])
        for house in self._iter_houses():
            if not house.vertical_overlap(py, player_height):
                continue
            start_inside = (start_x is not None and
                            math.hypot(start_x - house.base_x,
                                       start_z - house.base_z) < house.radius)
            goal_inside = (goal_x is not None and
                           math.hypot(goal_x - house.base_x,
                                      goal_z - house.base_z) < house.radius)
            if start_inside or goal_inside:
                if house.wall_intersects(px, pz, player_radius):
                    return True
            else:
                dx = px - house.base_x
                dz = pz - house.base_z
                limit = house.radius + player_radius
                if dx * dx + dz * dz < limit * limit:
                    return True
        return False

    def draw(self, view, projection, light_dir, light_intensity):
        for houses_list in self.houses.values():
            for house in houses_list:
                house.draw(self.shader, view, projection, light_dir, light_intensity)

    def shutdown(self):
        self.houses.clear()
        self.loaded_chunks.clear()

    def _iter_houses(self):
        for houses_list in getattr(self, 'houses', {}).values():
            for house in houses_list:
                yield house

    def collides_with_point(self, point, player_radius=0.5,
                            player_height=1.5):
        """Whether a body at ``point`` overlaps any hut wall.

        Huts are hollow: only the cylindrical wall ring blocks movement and
        the doorway is an angular gap.  ``point`` is the eye/head position and
        the body extends down by ``player_height``.  Older callers that pass a
        mob ground position still work because their body overlaps the wall
        vertically as well.
        """
        px, py, pz = point
        for house in self._iter_houses():
            if not house.vertical_overlap(py, player_height):
                continue
            if house.wall_intersects(px, pz, player_radius):
                return True
        return False

    @staticmethod
    def _wall_push_target(house, x, z, radius, previous=None):
        """Return an XZ point just clear of one hut's wall ring."""
        dx = x - house.base_x
        dz = z - house.base_z
        distance = math.hypot(dx, dz)
        inside = distance < house.radius
        if previous is not None:
            pdx = previous[0] - house.base_x
            pdz = previous[1] - house.base_z
            previous_distance = math.hypot(pdx, pdz)
            if previous_distance < house.radius - radius * 0.25:
                inside = True
            elif previous_distance > house.radius + radius * 0.25:
                inside = False
        target_distance = (max(0.0, house.radius - radius) if inside
                           else house.radius + radius)
        if distance > 1e-7:
            direction_x = dx / distance
            direction_z = dz / distance
        elif previous is not None:
            pdx = previous[0] - house.base_x
            pdz = previous[1] - house.base_z
            previous_distance = math.hypot(pdx, pdz)
            if previous_distance > 1e-7:
                direction_x = pdx / previous_distance
                direction_z = pdz / previous_distance
            else:
                direction_x, direction_z = 1.0, 0.0
        else:
            direction_x, direction_z = 1.0, 0.0
        return (house.base_x + direction_x * target_distance,
                house.base_z + direction_z * target_distance)

    def _resolve_house_overlaps(self, previous, candidate, radius,
                                body_height):
        """Push a candidate XZ position out of every touching wall ring."""
        position = numpy.array(candidate, dtype=float)
        for _ in range(4):
            changed = False
            for house in self._iter_houses():
                if not house.vertical_overlap(position[1], body_height):
                    continue
                if not house.wall_intersects(position[0], position[2], radius):
                    continue
                new_x, new_z = self._wall_push_target(
                    house, position[0], position[2], radius,
                    previous=(previous[0], previous[2]))
                position[0] = new_x
                position[2] = new_z
                changed = True
            if not changed:
                break
        return position

    def _door_assist_target(self, origin, target, radius, body_height,
                            goal=None):
        """Bend an AI move that crosses a wall toward the nearest doorway."""
        move_x = target[0] - origin[0]
        move_z = target[2] - origin[2]
        move_length = math.hypot(move_x, move_z)
        if move_length < 1e-7:
            return target
        if goal is not None:
            if len(goal) >= 3:
                goal_x, goal_z = float(goal[0]), float(goal[2])
            else:
                goal_x, goal_z = float(goal[0]), float(goal[1])
        else:
            goal_x = goal_z = None
        for house in self._iter_houses():
            if not house.vertical_overlap(origin[1], body_height):
                continue
            origin_dx = origin[0] - house.base_x
            origin_dz = origin[2] - house.base_z
            origin_distance = math.hypot(origin_dx, origin_dz)
            origin_inside = origin_distance < house.radius
            goal_inside = (
                goal_x is not None and
                math.hypot(goal_x - house.base_x,
                           goal_z - house.base_z) < house.radius)
            if origin_inside and goal_inside:
                # The AI actually wants to be in this hut; let it move around
                # the interior while the wall-ring collider keeps it inside.
                continue
            in_door = house.point_in_door(origin[0], origin[2], radius)
            if in_door:
                if goal_inside:
                    # The destination is in this hut: let normal movement
                    # pass into (or around) its doorway.
                    continue
                # The destination is outside: finish walking out through the
                # doorway instead of turning back into the room or re-entering.
                rad = math.radians(house.rotation_y)
                outward_x = math.sin(rad)
                outward_z = math.cos(rad)
                assisted = numpy.array(origin, dtype=float)
                assisted[0] = origin[0] + outward_x * move_length * 1.2
                assisted[2] = origin[2] + outward_z * move_length * 1.2
                assisted[1] = target[1]
                return assisted
            # If this frame's move would actually touch the wall ring, slide
            # along the wall toward the doorway.  Moves that stay in the open
            # room are left untouched.
            candidate_x = origin[0] + move_x
            candidate_z = origin[2] + move_z
            candidate_collides = house.wall_intersects(
                candidate_x, candidate_z, radius)
            near_wall = origin_distance > house.radius - radius - 0.35
            if origin_inside:
                # Auto-play uses the safe route: once it stands close to the
                # inner wall it follows the wall toward the doorway.  It may
                # wiggle a little before the wall, but it can never stall at
                # the wall or circle forever.
                if not near_wall and not candidate_collides:
                    continue
            elif not candidate_collides:
                continue
            local_x, local_z = house.to_local(origin[0], origin[2])
            if math.hypot(local_x, local_z) < 1e-5:
                # Exactly at the centre: walk toward the local +Z doorway.
                tangent_local_x, tangent_local_z = 0.0, 1.0
            else:
                theta = math.atan2(local_x, local_z)
                sign = -1.0 if theta > 0.0 else 1.0
                tangent_local_x = sign * math.cos(theta)
                tangent_local_z = -sign * math.sin(theta)
            rad = math.radians(house.rotation_y)
            c, s = math.cos(rad), math.sin(rad)
            tangent_world_x = c * tangent_local_x + s * tangent_local_z
            tangent_world_z = -s * tangent_local_x + c * tangent_local_z
            assisted = numpy.array(origin, dtype=float)
            assisted[0] = origin[0] + tangent_world_x * move_length * 1.2
            assisted[2] = origin[2] + tangent_world_z * move_length * 1.2
            assisted[1] = target[1]
            return assisted
        return target

    def resolve_body_movement(self, origin, target, radius=0.5,
                              body_height=1.5, door_assist=False, goal=None):
        """Swept, sliding movement around hollow huts with a door gap.

        The path is sub-divided finely enough that a fast frame cannot step
        completely across the wall ring.  When ``door_assist`` is enabled
        (auto-play), a desired move that crosses a wall is redirected along
        the wall toward the doorway instead of stalling at it.
        """
        start = numpy.array(origin, dtype=float)
        ai_goal = goal
        goal = numpy.array(target, dtype=float)
        if door_assist:
            goal = self._door_assist_target(
                start, goal, radius, body_height, goal=ai_goal)
        delta = goal - start
        horizontal = math.hypot(delta[0], delta[2])
        if horizontal < 1e-9:
            # Even a stationary body is nudged out if a save / teleport left
            # it embedded in a wall ring.
            resolved = self._resolve_house_overlaps(
                start, start.copy(), radius, body_height)
            resolved[1] = target[1]
            return resolved
        max_step = max(0.10, radius * 0.5)
        steps = max(1, int(math.ceil(horizontal / max_step)))
        step = delta / steps
        position = start.copy()
        for _ in range(steps):
            previous = position.copy()
            candidate = previous + step
            position = self._resolve_house_overlaps(
                previous, candidate, radius, body_height)
        position[1] = target[1]
        return position

    def resolve_collision(self, point, radius=0.5, max_iter=5,
                          body_height=1.5):
        """Push a mobile entity out of hut wall rings (not out of the room)."""
        p = numpy.array(point, dtype=float)
        for _ in range(max_iter):
            collided = False
            for house in self._iter_houses():
                if not house.vertical_overlap(p[1], body_height):
                    continue
                if not house.wall_intersects(p[0], p[2], radius):
                    continue
                new_x, new_z = self._wall_push_target(
                    house, p[0], p[2], radius)
                p[0] = new_x
                p[2] = new_z
                collided = True
            if not collided:
                break
        return p
