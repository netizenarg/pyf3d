"""Shared procedural mesh helpers for the jungle environment.

All jungle meshes use one interleaved vertex layout so the shaders stay
small and every model can share the same wind / lighting / fog plumbing:

    location 0: vec3 position
    location 1: vec3 normal
    location 2: vec4 colour
    location 3: vec2 texture coordinate
    location 4: float sway weight (0 = rigid, 1 = moves freely in the wind)

The project intentionally ships no external assets: every shape is generated
by code at start-up and uploaded once to the GPU.
"""

import ctypes
import math

import numpy
from OpenGL.GL import *

VERTEX_FLOATS = 13
VERTEX_STRIDE = VERTEX_FLOATS * 4


def _normalize(v):
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    if length < 1e-9:
        return (0.0, 1.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _mix(c0, c1, t):
    return tuple(c0[i] + (c1[i] - c0[i]) * t for i in range(len(c0)))


def rgba(color):
    """Return ``color`` as a 4-tuple."""
    if len(color) == 3:
        return (float(color[0]), float(color[1]), float(color[2]), 1.0)
    return tuple(float(c) for c in color[:4])


class MeshBuilder:
    """Accumulates vertices / indices and uploads them to an OpenGL VAO."""

    def __init__(self):
        self.vertices = []
        self.indices = []

    # ------------------------------------------------------------------ core
    @property
    def vertex_count(self):
        return len(self.vertices) // VERTEX_FLOATS

    def add_vertex(self, position, normal, color, uv=(0.0, 0.0), sway=0.0):
        self.vertices.extend((
            float(position[0]), float(position[1]), float(position[2]),
            float(normal[0]), float(normal[1]), float(normal[2]),
            float(color[0]), float(color[1]), float(color[2]), float(color[3]),
            float(uv[0]), float(uv[1]), float(sway),
        ))
        return self.vertex_count - 1

    def add_indexed_triangle(self, a, b, c):
        self.indices.extend((a, b, c))

    def add_indexed_quad(self, a, b, c, d):
        self.indices.extend((a, b, c, a, c, d))

    def append_builder(self, other):
        offset = self.vertex_count
        self.vertices.extend(other.vertices)
        self.indices.extend(index + offset for index in other.indices)
        return self

    # ------------------------------------------------------------- primitives
    def add_tube(self, points, radii, colors, segments=10, sway=None,
                 cap_start=True, cap_end=True, uv_repeat=1.0):
        """Add a tapered, smoothly shaded tube through ``points``.

        ``points`` is a polyline (at least two points), ``radii`` and
        ``colors`` hold one value per point, and ``sway`` optionally holds the
        wind weight per point.  Frames are parallel-transported so bent trunks
        and branches do not twist.
        """
        n = len(points)
        if n < 2:
            return
        if not isinstance(radii, (list, tuple)):
            radii = [radii] * n
        if len(radii) == 1:
            radii = list(radii) * n
        if len(colors) == 1:
            colors = [colors[0]] * n
        if sway is None:
            sway = [0.0] * n
        elif not isinstance(sway, (list, tuple)):
            sway = [sway] * n
        elif len(sway) == 1:
            sway = list(sway) * n

        points = [tuple(float(v) for v in p) for p in points]
        tangents = []
        for i in range(n):
            if i == 0:
                t = _sub(points[1], points[0])
            elif i == n - 1:
                t = _sub(points[-1], points[-2])
            else:
                t = _sub(points[i + 1], points[i - 1])
            tangents.append(_normalize(t))

        t0 = tangents[0]
        ref = (0.0, 0.0, 1.0) if abs(t0[2]) < 0.9 else (1.0, 0.0, 0.0)
        e1 = _normalize(_cross(t0, ref))
        e2 = _normalize(_cross(t0, e1))

        ring_start = self.vertex_count
        for i in range(n):
            t = tangents[i]
            if i > 0:
                # Parallel transport the frame onto the new tangent.
                e1 = _normalize(_sub(e1, tuple(t[k] * _dot(e1, t) for k in range(3))))
                e2 = _normalize(_cross(t, e1))
            color = rgba(colors[i])
            radius = max(float(radii[i]), 1e-5)
            for j in range(segments + 1):
                angle = 2.0 * math.pi * j / segments
                cs, sn = math.cos(angle), math.sin(angle)
                normal = _normalize((
                    e1[0] * cs + e2[0] * sn,
                    e1[1] * cs + e2[1] * sn,
                    e1[2] * cs + e2[2] * sn,
                ))
                pos = (
                    points[i][0] + normal[0] * radius,
                    points[i][1] + normal[1] * radius,
                    points[i][2] + normal[2] * radius,
                )
                self.add_vertex(pos, normal, color,
                                (j / segments, i / max(1, n - 1) * uv_repeat),
                                sway[i])

        for i in range(n - 1):
            row = ring_start + i * (segments + 1)
            next_row = row + (segments + 1)
            for j in range(segments):
                a = row + j
                b = row + j + 1
                c = next_row + j
                d = next_row + j + 1
                self.indices.extend((a, b, c, b, d, c))

        if cap_start and radii[0] > 1e-4:
            center = self.add_vertex(points[0],
                                     tuple(-v for v in t0),
                                     rgba(colors[0]), (0.5, 0.5), sway[0])
            row = ring_start
            for j in range(segments):
                self.indices.extend((center, row + j + 1, row + j))
        if cap_end and radii[-1] > 1e-4:
            tn = tangents[-1]
            center = self.add_vertex(points[-1], tn, rgba(colors[-1]),
                                     (0.5, 0.5), sway[-1])
            row = ring_start + (n - 1) * (segments + 1)
            for j in range(segments):
                self.indices.extend((center, row + j, row + j + 1))

    def add_cone(self, base, tip, radius, color_base, color_tip=None,
                 segments=9, sway_base=0.0, sway_tip=0.0):
        base = tuple(float(v) for v in base)
        tip = tuple(float(v) for v in tip)
        color_base = rgba(color_base)
        color_tip = rgba(color_tip if color_tip is not None else color_base)
        self.add_tube([base, tip], [radius, 0.001],
                      [color_base, color_tip], segments=segments,
                      sway=[sway_base, sway_tip])

    def add_ellipsoid(self, center, radii, color, color_top=None, stacks=7,
                      slices=10, sway=0.0, noise=0.0, color_variation=0.0,
                      flatten_bottom=None, uv_scale=(1.0, 1.0)):
        """Add a smooth ellipsoid, optionally squashed / organically noisy.

        ``flatten_bottom`` may be a world-space Y value: vertices below it are
        clamped to that height, which is handy for boulders that must sit on
        the ground.
        """
        if isinstance(radii, (int, float)):
            radii = (radii, radii, radii)
        rx, ry, rz = (max(float(r), 1e-4) for r in radii)
        cx, cy, cz = (float(v) for v in center)
        color_bottom = rgba(color)
        color_top = rgba(color_top) if color_top is not None else color_bottom
        start_index = self.vertex_count
        for i in range(stacks + 1):
            theta = math.pi * i / stacks
            sin_theta = math.sin(theta)
            cos_theta = math.cos(theta)
            for j in range(slices + 1):
                phi = 2.0 * math.pi * j / slices
                nx = sin_theta * math.cos(phi)
                ny = cos_theta
                nz = sin_theta * math.sin(phi)
                bump = 1.0
                if noise:
                    bump += noise * (
                        math.sin(phi * 3.0 + theta * 2.1) * 0.55 +
                        math.sin(phi * 5.0 - theta * 3.3) * 0.30 +
                        math.cos(theta * 4.0) * 0.15
                    )
                px = nx * rx * bump
                py = ny * ry * bump
                pz = nz * rz * bump
                if flatten_bottom is not None:
                    py = max(py, (flatten_bottom - cy))
                normal = _normalize((nx / rx, ny / ry, nz / rz))
                t = max(0.0, min(1.0, (ny + 1.0) * 0.5))
                shade = 1.0
                if color_variation:
                    shade += color_variation * math.sin(phi * 4.0 + theta * 3.0)
                base_color = _mix(color_bottom, color_top, t)
                vertex_color = (
                    max(0.0, min(1.0, base_color[0] * shade)),
                    max(0.0, min(1.0, base_color[1] * shade)),
                    max(0.0, min(1.0, base_color[2] * shade)),
                    base_color[3],
                )
                self.add_vertex((cx + px, cy + py, cz + pz), normal, vertex_color,
                                (j / slices * uv_scale[0], i / stacks * uv_scale[1]),
                                sway)
        for i in range(stacks):
            for j in range(slices):
                a = start_index + i * (slices + 1) + j
                b = a + 1
                c = a + slices + 1
                d = c + 1
                self.indices.extend((a, c, b, b, c, d))

    def add_blade(self, base, height, width, bend, color_base, color_tip,
                  side=None, segments=4, sway_base=0.0, sway_tip=1.0):
        """Add a tapered, curved ribbon (grass blade / palm frond)."""
        base = tuple(float(v) for v in base)
        bend = (float(bend[0]), 0.0, float(bend[2]))
        if side is None:
            if abs(bend[0]) + abs(bend[2]) > 1e-6:
                side = _normalize((-bend[2], 0.0, bend[0]))
            else:
                side = (1.0, 0.0, 0.0)
        side = _normalize(side)
        color_base = rgba(color_base)
        color_tip = rgba(color_tip)
        row_indices = []
        for i in range(segments + 1):
            t = i / segments
            center = (
                base[0] + bend[0] * t * t,
                base[1] + height * t - 0.25 * height * t * t,
                base[2] + bend[2] * t * t,
            )
            tangent = _normalize((2.0 * bend[0] * t,
                                  height - 0.5 * height * t,
                                  2.0 * bend[2] * t))
            normal = _normalize(_cross(tangent, side))
            half = width * (1.0 - 0.88 * t) * 0.5
            color = _mix(color_base, color_tip, t)
            sway = sway_base + (sway_tip - sway_base) * t
            left = (center[0] - side[0] * half, center[1] - side[1] * half,
                    center[2] - side[2] * half)
            right = (center[0] + side[0] * half, center[1] + side[1] * half,
                     center[2] + side[2] * half)
            l = self.add_vertex(left, normal, color, (0.0, t), sway)
            r = self.add_vertex(right, normal, color, (1.0, t), sway)
            row_indices.append((l, r))
        for i in range(segments):
            l0, r0 = row_indices[i]
            l1, r1 = row_indices[i + 1]
            self.indices.extend((l0, l1, r0, r0, l1, r1))

    def add_disc(self, center_x, center_z, radius_x, radius_z, y,
                 color_center, color_edge, radial_segments=32, rings=7,
                 sway_center=1.0, sway_edge=0.25, shape=None):
        """Add an (optionally irregular) horizontal disc used for water."""
        color_center = rgba(color_center)
        color_edge = rgba(color_edge)
        center_index = self.add_vertex(
            (center_x, y, center_z), (0.0, 1.0, 0.0), color_center,
            (0.5, 0.5), sway_center)
        ring_starts = []
        for r_index in range(1, rings + 1):
            fraction = r_index / rings
            ring_starts.append(self.vertex_count)
            for j in range(radial_segments + 1):
                angle = 2.0 * math.pi * j / radial_segments
                shape_factor = shape(angle) if shape is not None else 1.0
                x = radius_x * fraction * math.cos(angle) * shape_factor
                z = radius_z * fraction * math.sin(angle) * shape_factor
                color = _mix(color_center, color_edge, fraction)
                sway = sway_center + (sway_edge - sway_center) * fraction
                uv = (0.5 + 0.5 * x / max(radius_x, 1e-4),
                      0.5 + 0.5 * z / max(radius_z, 1e-4))
                self.add_vertex((center_x + x, y, center_z + z),
                                (0.0, 1.0, 0.0), color, uv, sway)
        first_row = ring_starts[0]
        for j in range(radial_segments):
            self.indices.extend((center_index, first_row + j, first_row + j + 1))
        for r_index in range(len(ring_starts) - 1):
            inner = ring_starts[r_index]
            outer = ring_starts[r_index + 1]
            for j in range(radial_segments):
                a = inner + j
                b = inner + j + 1
                c = outer + j
                d = outer + j + 1
                self.indices.extend((a, c, b, b, c, d))

    def add_flat_ring(self, radius_inner, radius_outer, y, color_inner,
                      color_outer, segments=32):
        """A horizontal opaque ring (shore / basin lip)."""
        color_inner = rgba(color_inner)
        color_outer = rgba(color_outer)
        i0 = self.vertex_count
        for radius, color in ((radius_inner, color_inner), (radius_outer, color_outer)):
            for j in range(segments + 1):
                angle = 2.0 * math.pi * j / segments
                x = radius * math.cos(angle)
                z = radius * math.sin(angle)
                self.add_vertex((x, y, z), (0.0, 1.0, 0.0), color,
                                (j / segments, 0.0 if radius == radius_inner else 1.0),
                                0.0)
        for j in range(segments):
            a = i0 + j
            b = a + 1
            c = i0 + segments + 1 + j
            d = c + 1
            self.indices.extend((a, c, b, b, c, d))

    def add_skirt(self, center_x, center_z, radius_x, radius_z, y_top,
                  y_bottom, color_top, color_bottom, segments=32, shape=None):
        """A short radial wall around a water body, hiding terrain gaps.

        The top edge follows the same optional ``shape`` function as
        :meth:`add_disc`; the bottom edge drops by ``y_top - y_bottom``.
        """
        color_top = rgba(color_top)
        color_bottom = rgba(color_bottom)
        i0 = self.vertex_count
        for row, (y, color) in enumerate(((y_top, color_top),
                                          (y_bottom, color_bottom))):
            for j in range(segments + 1):
                angle = 2.0 * math.pi * j / segments
                factor = shape(angle) if shape is not None else 1.0
                x = radius_x * math.cos(angle) * factor
                z = radius_z * math.sin(angle) * factor
                normal = _normalize((math.cos(angle), 0.0, math.sin(angle)))
                self.add_vertex((center_x + x, y, center_z + z), normal,
                                color, (j / segments, float(row)), 0.0)
        for j in range(segments):
            a = i0 + j
            b = a + 1
            c = i0 + segments + 1 + j
            d = c + 1
            self.indices.extend((a, b, c, b, d, c))

    # ---------------------------------------------------------------- upload
    def upload(self):
        if not self.indices:
            return None, 0
        vertex_array = numpy.asarray(self.vertices, dtype=numpy.float32)
        index_array = numpy.asarray(self.indices, dtype=numpy.uint32)
        vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        ebo = glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertex_array.nbytes, vertex_array, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, index_array.nbytes, index_array, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, VERTEX_STRIDE, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, VERTEX_STRIDE, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, VERTEX_STRIDE, ctypes.c_void_p(6 * 4))
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, VERTEX_STRIDE, ctypes.c_void_p(10 * 4))
        glEnableVertexAttribArray(3)
        glVertexAttribPointer(4, 1, GL_FLOAT, GL_FALSE, VERTEX_STRIDE, ctypes.c_void_p(12 * 4))
        glEnableVertexAttribArray(4)
        glBindVertexArray(0)
        return vao, len(self.indices)


def build_transform_matrix(base_x, base_y, base_z, rotation_y=0.0, scale=1.0,
                           scale_y=None, scale_x=None, scale_z=None):
    """Build a row-major model matrix (the shader helper transposes it)."""
    if scale_y is None:
        scale_y = scale
    if scale_x is None:
        scale_x = scale
    if scale_z is None:
        scale_z = scale
    rad = math.radians(rotation_y)
    c, s = math.cos(rad), math.sin(rad)
    matrix = numpy.array([
        [c * scale_x, 0.0, s * scale_z, 0.0],
        [0.0, scale_y, 0.0, 0.0],
        [-s * scale_x, 0.0, c * scale_z, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=numpy.float32)
    matrix[0, 3] = base_x
    matrix[1, 3] = base_y
    matrix[2, 3] = base_z
    return matrix
