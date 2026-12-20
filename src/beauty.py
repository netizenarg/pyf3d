"""Procedural beauty items left behind by expired health boxes.

A health box that is not picked up within its ground lifetime is removed and
replaced at the same spot by one of four small decorative models:

* ``BeautyFlower`` - a static stem with leaves and a ring of petals,
* ``BeautyMushroom`` - a static capped mushroom with pale spots,
* ``BeautyButterfly`` - a small butterfly that beats its wings and follows a
  closed infinity-shaped loop around its spawn point,
* ``BeautyDragonfly`` - a dragonfly with long, translucent oval wings that
  beats them twice as fast and follows the same kind of flight loop.

All geometry is generated in code (the project deliberately ships no model,
texture or animation assets).  The models are drawn with a tiny per-vertex
colour shader from :mod:`shaders.beauty_shdr`.
"""

import ctypes
import math
import random

import numpy
from OpenGL.GL import *

from camera import get_height
from loot import Loot
from shaders.beauty_shdr import (
    BEAUTY_FRAGMENT_SHADER_SRC,
    BEAUTY_VERTEX_SHADER_SRC,
)
from shaders.shader import Shader


# ---------------------------------------------------------------------------
# Small procedural mesh builder
# ---------------------------------------------------------------------------
def _normalize(vector):
    length = numpy.linalg.norm(vector)
    if length < 1e-8:
        return numpy.array([0.0, 1.0, 0.0], dtype=float)
    return vector / length


def _rot_y(angle):
    c = math.cos(angle)
    s = math.sin(angle)
    return numpy.array([
        [c, 0.0, s],
        [0.0, 1.0, 0.0],
        [-s, 0.0, c],
    ], dtype=float)


class _MeshBuilder:
    """Collects position/normal/colour vertices and triangle indices."""

    def __init__(self):
        self.vertices = []
        self.indices = []

    def _add(self, position, normal, color):
        index = len(self.vertices)
        self.vertices.append([
            float(position[0]), float(position[1]), float(position[2]),
            float(normal[0]), float(normal[1]), float(normal[2]),
            float(color[0]), float(color[1]), float(color[2]),
        ])
        return index

    def triangle(self, p0, p1, p2, color):
        p0 = numpy.asarray(p0, dtype=float)
        p1 = numpy.asarray(p1, dtype=float)
        p2 = numpy.asarray(p2, dtype=float)
        normal = _normalize(numpy.cross(p1 - p0, p2 - p0))
        i0 = self._add(p0, normal, color)
        i1 = self._add(p1, normal, color)
        i2 = self._add(p2, normal, color)
        self.indices.extend((i0, i1, i2))

    def flat_oval(self, center, radius_x, radius_z, color, segments=24,
                  normal=(0.0, 1.0, 0.0)):
        """Add a flat horizontal oval (used for the dragonfly wings)."""
        center = numpy.asarray(center, dtype=float)
        normal = _normalize(numpy.asarray(normal, dtype=float))
        center_index = self._add(center, normal, color)
        ring = []
        for index in range(segments):
            angle = 2.0 * math.pi * index / segments
            point = center + numpy.array([
                math.cos(angle) * radius_x,
                0.0,
                math.sin(angle) * radius_z,
            ], dtype=float)
            ring.append(self._add(point, normal, color))
        for index in range(segments):
            next_index = (index + 1) % segments
            self.indices.extend((center_index, ring[index], ring[next_index]))

    def ellipsoid(self, center, radii, color, rotation=None,
                  stacks=6, slices=10):
        """Add a low-poly ellipsoid, optionally rotated around its centre."""
        center = numpy.asarray(center, dtype=float)
        radii = numpy.asarray(radii, dtype=float)
        start = len(self.vertices)
        for stack in range(stacks + 1):
            theta = math.pi * stack / stacks
            sin_theta = math.sin(theta)
            cos_theta = math.cos(theta)
            for slice_index in range(slices + 1):
                phi = 2.0 * math.pi * slice_index / slices
                direction = numpy.array([
                    sin_theta * math.cos(phi),
                    cos_theta,
                    sin_theta * math.sin(phi),
                ], dtype=float)
                position = direction * radii
                normal = direction / radii
                normal = _normalize(normal)
                if rotation is not None:
                    position = rotation @ position
                    normal = rotation @ normal
                self._add(center + position, normal, color)
        for stack in range(stacks):
            for slice_index in range(slices):
                first = start + stack * (slices + 1) + slice_index
                second = first + slices + 1
                self.indices.extend((
                    first, second, first + 1,
                    second, second + 1, first + 1,
                ))

    def cylinder(self, y0, y1, radius_bottom, radius_top, color,
                 sides=10, center_x=0.0, center_z=0.0, caps=True):
        """Add a (possibly tapered) vertical cylinder."""
        start = len(self.vertices)
        for side in range(sides + 1):
            angle = 2.0 * math.pi * side / sides
            nx = math.cos(angle)
            nz = math.sin(angle)
            normal = numpy.array([nx, 0.0, nz], dtype=float)
            self._add((center_x + nx * radius_bottom, y0,
                       center_z + nz * radius_bottom), normal, color)
            self._add((center_x + nx * radius_top, y1,
                       center_z + nz * radius_top), normal, color)
        for side in range(sides):
            first = start + side * 2
            second = start + (side + 1) * 2
            self.indices.extend((
                first, first + 1, second,
                first + 1, second + 1, second,
            ))
        if caps:
            bottom_center = self._add((center_x, y0, center_z),
                                      (0.0, -1.0, 0.0), color)
            for side in range(sides):
                first = start + side * 2
                second = start + (side + 1) * 2
                self.indices.extend((bottom_center, second, first))
            top_center = self._add((center_x, y1, center_z),
                                   (0.0, 1.0, 0.0), color)
            for side in range(sides):
                first = start + side * 2 + 1
                second = start + (side + 1) * 2 + 1
                self.indices.extend((top_center, first, second))

    def dome(self, y0, radius, height, color, bottom_color=None, slices=14,
             rings=6):
        """Add an open-bottomed dome (used for the mushroom cap)."""
        start = len(self.vertices)
        for ring in range(rings + 1):
            phi = (math.pi / 2.0) * ring / rings
            sin_phi = math.sin(phi)
            cos_phi = math.cos(phi)
            for slice_index in range(slices + 1):
                angle = 2.0 * math.pi * slice_index / slices
                nx = cos_phi * math.cos(angle)
                nz = cos_phi * math.sin(angle)
                position = (nx * radius, y0 + height * sin_phi,
                            nz * radius)
                normal = _normalize(numpy.array([
                    nx / max(radius, 1e-6),
                    sin_phi / max(height, 1e-6),
                    nz / max(radius, 1e-6),
                ], dtype=float))
                self._add(position, normal, color)
        for ring in range(rings):
            for slice_index in range(slices):
                first = start + ring * (slices + 1) + slice_index
                second = first + slices + 1
                self.indices.extend((
                    first, second, first + 1,
                    second, second + 1, first + 1,
                ))
        if bottom_color is not None:
            center = self._add((0.0, y0, 0.0), (0.0, -1.0, 0.0), bottom_color)
            for slice_index in range(slices):
                first = start + slice_index
                second = start + slice_index + 1
                self.indices.extend((center, second, first))


# ---------------------------------------------------------------------------
# Model geometry
# ---------------------------------------------------------------------------
def _build_flower():
    builder = _MeshBuilder()
    stem_color = (0.20, 0.60, 0.25)
    leaf_color = (0.30, 0.74, 0.32)
    builder.cylinder(0.0, 0.42, 0.032, 0.022, stem_color, sides=7)

    # Two leaves angled out from the stem.
    builder.ellipsoid((0.12, 0.16, 0.02), (0.13, 0.026, 0.055),
                      leaf_color, rotation=_rot_y(0.30),
                      stacks=4, slices=8)
    builder.ellipsoid((-0.11, 0.10, -0.02), (0.115, 0.026, 0.05),
                      leaf_color, rotation=_rot_y(-0.40),
                      stacks=4, slices=8)

    # A ring of petals around the centre.
    petal_count = 7
    for index in range(petal_count):
        angle = 2.0 * math.pi * index / petal_count + 0.18
        distance = 0.14
        center = (math.cos(angle) * distance, 0.45,
                  -math.sin(angle) * distance)
        color = ((1.0, 0.44, 0.72) if index % 2 == 0
                 else (1.0, 0.64, 0.82))
        builder.ellipsoid(center, (0.155, 0.028, 0.085), color,
                          rotation=_rot_y(angle), stacks=4, slices=8)

    # Yellow centre of the flower.
    builder.ellipsoid((0.0, 0.47, 0.0), (0.075, 0.055, 0.075),
                      (1.0, 0.82, 0.22), stacks=5, slices=10)
    return builder


def _build_mushroom():
    builder = _MeshBuilder()
    stem_color = (0.94, 0.88, 0.76)
    cap_color = (0.86, 0.20, 0.16)
    underside_color = (0.74, 0.62, 0.50)
    spot_color = (1.0, 0.95, 0.85)

    builder.cylinder(0.0, 0.32, 0.082, 0.062, stem_color, sides=10)
    cap_y = 0.28
    cap_radius = 0.33
    cap_height = 0.26
    builder.dome(cap_y, cap_radius, cap_height, cap_color,
                 bottom_color=underside_color, slices=14, rings=6)

    # Pale spots sitting on the cap surface.
    spots = (
        (0.25, 0.50, 0.050),
        (1.45, 0.72, 0.044),
        (2.75, 0.38, 0.055),
        (4.00, 0.62, 0.046),
        (5.25, 0.28, 0.040),
    )
    for angle, fraction, radius in spots:
        x = math.cos(angle) * cap_radius * fraction
        z = math.sin(angle) * cap_radius * fraction
        y = cap_y + cap_height * math.sqrt(max(0.0, 1.0 - fraction * fraction))
        builder.ellipsoid((x, y + 0.006, z),
                          (radius, radius * 0.30, radius),
                          spot_color, stacks=3, slices=6)
    return builder


def _build_butterfly_body():
    builder = _MeshBuilder()
    body_color = (0.13, 0.08, 0.06)
    head_color = (0.20, 0.13, 0.08)
    eye_color = (0.03, 0.02, 0.02)
    # The body lies horizontally along the local Z axis so the wings can
    # hinge along it and flap up/down relative to the ground.
    builder.ellipsoid((0.0, 0.0, -0.03), (0.036, 0.036, 0.20),
                      body_color, stacks=6, slices=8)
    builder.ellipsoid((0.0, 0.005, 0.21), (0.052, 0.050, 0.060),
                      head_color, stacks=4, slices=8)
    for side in (-1.0, 1.0):
        builder.ellipsoid((0.036 * side, 0.022, 0.245),
                          (0.018, 0.018, 0.018), eye_color,
                          stacks=3, slices=6)
    return builder


def _build_butterfly_wing():
    """One horizontal wing on the +X side mirrored for the left side."""
    builder = _MeshBuilder()
    outer_color = (1.0, 0.40, 0.10)
    inner_color = (1.0, 0.60, 0.20)
    pattern_color = (1.0, 0.82, 0.32)

    # Forewing (towards +Z, the head).
    builder.triangle((0.02, 0.0, 0.06), (0.40, 0.0, 0.30),
                     (0.44, 0.0, 0.12), outer_color)
    builder.triangle((0.02, 0.0, 0.06), (0.44, 0.0, 0.12),
                     (0.34, 0.0, 0.00), inner_color)
    # Hindwing (towards -Z).
    builder.triangle((0.02, 0.0, -0.02), (0.34, 0.0, 0.00),
                     (0.28, 0.0, -0.22), outer_color)
    builder.triangle((0.02, 0.0, -0.02), (0.28, 0.0, -0.22),
                     (0.06, 0.0, -0.15), inner_color)
    # Small bright patches on the wing plane.
    builder.triangle((0.15, 0.002, 0.08), (0.33, 0.002, 0.16),
                     (0.31, 0.002, 0.06), pattern_color)
    builder.triangle((0.12, 0.002, -0.04), (0.24, 0.002, -0.05),
                     (0.20, 0.002, -0.14), pattern_color)
    return builder


def _build_dragonfly_body():
    builder = _MeshBuilder()
    abdomen_color = (0.12, 0.42, 0.55)
    thorax_color = (0.18, 0.62, 0.76)
    head_color = (0.14, 0.50, 0.63)
    eye_color = (0.04, 0.17, 0.20)

    # Long slender abdomen, thorax and head, all along the local Z axis.
    builder.ellipsoid((0.0, 0.0, -0.30), (0.026, 0.026, 0.26),
                      abdomen_color, stacks=5, slices=8)
    builder.ellipsoid((0.0, 0.0, 0.02), (0.060, 0.055, 0.13),
                      thorax_color, stacks=5, slices=10)
    builder.ellipsoid((0.0, 0.005, 0.19), (0.060, 0.050, 0.060),
                      head_color, stacks=4, slices=8)
    for side in (-1.0, 1.0):
        builder.ellipsoid((0.038 * side, 0.026, 0.215),
                          (0.032, 0.032, 0.030), eye_color,
                          stacks=3, slices=6)
    return builder


def _build_dragonfly_forewing():
    """Long, narrow oval forewing on the +X side."""
    builder = _MeshBuilder()
    builder.flat_oval((0.36, 0.0, 0.10), 0.36, 0.085,
                      (0.55, 0.82, 0.98), segments=26)
    return builder


def _build_dragonfly_hindwing():
    """Long, narrow oval hindwing on the +X side."""
    builder = _MeshBuilder()
    builder.flat_oval((0.32, 0.0, -0.07), 0.32, 0.070,
                      (0.48, 0.76, 0.95), segments=26)
    return builder


_MESH_BUILDERS = {
    'flower': _build_flower,
    'mushroom': _build_mushroom,
    'butterfly_body': _build_butterfly_body,
    'butterfly_wing': _build_butterfly_wing,
    'dragonfly_body': _build_dragonfly_body,
    'dragonfly_forewing': _build_dragonfly_forewing,
    'dragonfly_hindwing': _build_dragonfly_hindwing,
}


# ---------------------------------------------------------------------------
# Renderer (OpenGL resources are created lazily)
# ---------------------------------------------------------------------------
class _BeautyRenderer:
    _instance = None
    LIGHT_DIR = numpy.array([0.45, 0.80, 0.55], dtype=float)

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        self.shader = Shader(BEAUTY_VERTEX_SHADER_SRC,
                             BEAUTY_FRAGMENT_SHADER_SRC)
        self.meshes = {}

    def _get_mesh(self, name):
        if name in self.meshes:
            return self.meshes[name]
        builder = _MESH_BUILDERS[name]()
        vertices = numpy.array(builder.vertices, dtype=numpy.float32)
        indices = numpy.array(builder.indices, dtype=numpy.uint32)
        vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        ebo = glGenBuffers(1)
        glBindVertexArray(vao)
        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices,
                     GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices,
                     GL_STATIC_DRAW)
        stride = 9 * 4
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride,
                              ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride,
                              ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, stride,
                              ctypes.c_void_p(6 * 4))
        glEnableVertexAttribArray(2)
        glBindVertexArray(0)
        self.meshes[name] = (vao, len(indices))
        return self.meshes[name]

    def _draw_mesh(self, name, model, alpha=1.0):
        vao, index_count = self._get_mesh(name)
        self.shader.set_mat4("uModel", model)
        self.shader.set_float("uAlpha", float(alpha))
        glBindVertexArray(vao)
        glDrawElements(GL_TRIANGLES, index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)

    @staticmethod
    def _rot_y(angle):
        c = math.cos(angle)
        s = math.sin(angle)
        return numpy.array([
            [c, 0.0, s, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [-s, 0.0, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=numpy.float32)

    @staticmethod
    def _rot_z(angle):
        c = math.cos(angle)
        s = math.sin(angle)
        return numpy.array([
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=numpy.float32)

    @staticmethod
    def _scale(scale):
        mat = numpy.eye(4, dtype=numpy.float32)
        mat[0, 0] = mat[1, 1] = mat[2, 2] = scale
        return mat

    def _draw_wing_pair(self, model, wing_name, angle, alpha):
        # Both wings rise and fall together.  The left wing is the right-wing
        # mesh mirrored around the body axis with the opposite flap angle.
        self._draw_mesh(wing_name, model @ self._rot_z(angle), alpha)
        self._draw_mesh(wing_name, model @ self._rot_z(math.pi - angle), alpha)

    def draw(self, item, view, proj):
        self.shader.use()
        self.shader.set_mat4("uView", view)
        self.shader.set_mat4("uProjection", proj)
        self.shader.set_vec3("uLightDir", self.LIGHT_DIR)
        self.shader.set_float("uLightIntensity", 1.0)

        position = item.position
        base = numpy.eye(4, dtype=numpy.float32)
        base[0, 3] = position[0]
        base[1, 3] = position[1]
        base[2, 3] = position[2]
        model = base @ self._rot_y(item.yaw) @ self._scale(item.draw_scale)

        if item.kind == 'butterfly':
            self._draw_mesh('butterfly_body', model)
            self._draw_wing_pair(model, 'butterfly_wing',
                                 item.wing_angle, 1.0)
        elif item.kind == 'dragonfly':
            self._draw_mesh('dragonfly_body', model)
            # Dragonfly wings are long, thin and semi-transparent.
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glDepthMask(GL_FALSE)
            self._draw_wing_pair(model, 'dragonfly_forewing',
                                 item.wing_angle, item.WING_ALPHA)
            self._draw_wing_pair(model, 'dragonfly_hindwing',
                                 item.wing_angle, item.WING_ALPHA)
            glDepthMask(GL_TRUE)
            glDisable(GL_BLEND)
        else:
            # Flowers and mushrooms are static world objects sitting directly
            # on the terrain surface.
            self._draw_mesh(item.kind, model)


# ---------------------------------------------------------------------------
# Loot items
# ---------------------------------------------------------------------------
class Beauty(Loot):
    """Base class for non-pickup decorative items left by expired drops."""

    kind = 'flower'
    draw_scale = 0.95
    display_size = 0.7
    flying = False
    #: Deliberately immortal (timer = -1) and not pickupable.
    lifetime = -1.0

    def __init__(self, position):
        super().__init__(position, pickup_timer=0.0, active=True,
                         lifetime=-1.0)
        self.name = 'beauty_' + self.kind
        self.loot_kind = 'beauty'
        self.pickupable = False
        self.size = self.display_size
        self.phase = random.uniform(0.0, 2.0 * math.pi)
        self.elapsed = 0.0
        self.base_yaw = random.uniform(0.0, 2.0 * math.pi)
        self.yaw = self.base_yaw
        self.wing_angle = 0.0
        self.bob_offset = 0.0
        self.home_position = self.position.copy()

    def update(self, dt):
        # Loot.update leaves the timer untouched because lifetime is -1.
        Loot.update(self, dt)

    def on_pickup(self, player):
        return False

    def draw(self, view, proj):
        _BeautyRenderer.get_instance().draw(self, view, proj)


class StaticBeauty(Beauty):
    """Decorative plant fixed to the terrain surface (no movement)."""

    def __init__(self, position):
        super().__init__(position)
        self.position[1] = get_height(self.position[0], self.position[2])
        self.home_position = self.position.copy()
        # A random but fixed yaw keeps repeated spawns from looking identical.
        self.yaw = self.base_yaw

    def update(self, dt):
        Loot.update(self, dt)


class FlyingBeauty(Beauty):
    """Insect that flies a smooth closed loop around its spawn point."""

    flying = True
    #: Wing beat rate in radians per second (~2.5 beats per second).
    WING_BEAT_SPEED = 16.0
    WING_BEAT_AMPLITUDE = math.radians(55.0)
    WING_REST_ANGLE = math.radians(6.0)
    WING_ALPHA = 1.0
    # Lemniscate of Gerono: x = A*sin(t), z = B*sin(t)*cos(t).  It is a
    # smooth closed infinity loop whose crossing point is the spawn point.
    PATH_AMPLITUDE_X = 0.80
    PATH_AMPLITUDE_Z = 0.55
    PATH_SPEED = 1.0
    HOVER_BOB_SPEED = 2.1
    HOVER_BOB_AMPLITUDE = 0.05

    def __init__(self, position):
        super().__init__(position)
        self.home_position = self.position.copy()
        # Start at the loop's crossing point (the spawn point) so a newly
        # spawned insect begins exactly where the item was dropped.
        self.flight_phase = 0.0
        self.wing_phase = random.uniform(0.0, 2.0 * math.pi)
        self.bob_offset = 0.0
        self._place_on_path()
        self.wing_angle = (self.WING_REST_ANGLE
                           + math.sin(self.wing_phase)
                           * self.WING_BEAT_AMPLITUDE)

    def _place_on_path(self):
        phase = self.flight_phase
        home = self.home_position
        # Infinity / lemniscate loop around the spawn point.
        x = home[0] + self.PATH_AMPLITUDE_X * math.sin(phase)
        z = home[2] + self.PATH_AMPLITUDE_Z * math.sin(phase) * math.cos(phase)
        y = home[1] + self.bob_offset
        self.position = numpy.array([x, y, z], dtype=float)

        # Face along the path tangent (the model's forward is +Z).
        dx = self.PATH_AMPLITUDE_X * math.cos(phase)
        dz = self.PATH_AMPLITUDE_Z * math.cos(2.0 * phase)
        self.yaw = math.atan2(dx, dz)

    def update(self, dt):
        Loot.update(self, dt)
        self.elapsed += dt
        self.flight_phase = ((self.flight_phase + self.PATH_SPEED * dt)
                             % (2.0 * math.pi))
        self.wing_phase = ((self.wing_phase + self.WING_BEAT_SPEED * dt)
                           % (2.0 * math.pi))
        self.bob_offset = (math.sin(self.elapsed * self.HOVER_BOB_SPEED
                                    + self.phase)
                           * self.HOVER_BOB_AMPLITUDE)
        self._place_on_path()
        self.wing_angle = (self.WING_REST_ANGLE
                           + math.sin(self.wing_phase)
                           * self.WING_BEAT_AMPLITUDE)


class BeautyFlower(StaticBeauty):
    """Flower model: green stem, two leaves and a ring of pink petals."""

    kind = 'flower'
    draw_scale = 0.95
    display_size = 0.7


class BeautyMushroom(StaticBeauty):
    """Mushroom model: pale stem and a spotted red cap."""

    kind = 'mushroom'
    draw_scale = 0.90
    display_size = 0.65


class BeautyButterfly(FlyingBeauty):
    """Small butterfly model that flies a loop with beating horizontal wings."""

    kind = 'butterfly'
    draw_scale = 0.65
    display_size = 0.45
    WING_BEAT_SPEED = 16.0
    WING_BEAT_AMPLITUDE = math.radians(55.0)
    PATH_AMPLITUDE_X = 0.80
    PATH_AMPLITUDE_Z = 0.55
    PATH_SPEED = 1.0


class BeautyDragonfly(FlyingBeauty):
    """Dragonfly with long translucent oval wings beating twice as fast."""

    kind = 'dragonfly'
    draw_scale = 0.62
    display_size = 0.55
    # Explicitly twice the butterfly's wing-beat frequency.
    WING_BEAT_SPEED = 2.0 * BeautyButterfly.WING_BEAT_SPEED
    WING_BEAT_AMPLITUDE = math.radians(48.0)
    WING_ALPHA = 0.45
    PATH_AMPLITUDE_X = 1.0
    PATH_AMPLITUDE_Z = 0.70
    PATH_SPEED = 1.25


BEAUTY_TYPES = (BeautyFlower, BeautyMushroom, BeautyButterfly, BeautyDragonfly)


def spawn_random_beauty(position, rng=None):
    """Create one random beauty item at ``position``."""
    rng = rng or random
    beauty_class = rng.choice(BEAUTY_TYPES)
    return beauty_class(position)
