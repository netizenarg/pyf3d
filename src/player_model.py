"""Intrinsic, anatomy-driven hero model.

The base hero (levels 0-1) is the original angular, box-built humanoid.
From level 2 the mutation genome reshapes the model itself instead of adding
floating decorations:

* limbs are rebuilt as smooth tapered tubes with joints,
* the torso is a smooth lathed volume with a waist and chest,
* the head is reshaped and receives a sculpted face,
* the body plan can randomly switch between humanoid, beast, aquatic, flying
  and golem anatomy,
* no aura, floating orbs, capes, banners, gems or runes are added.

Geometry is generated entirely in code and uploaded as a single smooth-shaded
mesh.  The public API (``draw``, ``change_model_weapon``, ``add_model``) is
unchanged.
"""

import ctypes
import math
import time

import numpy

from OpenGL.GL import *

from shaders.shader import Shader
from shaders.player_hero_shdr import (
    PLAYER_HERO_VERTEX_SHADER_SRC,
    PLAYER_HERO_FRAGMENT_SHADER_SRC,
)
from player_mutation import base_genome, ensure_genome


_FLOATS_PER_VERTEX = 10  # position(3) normal(3) colour(3) glow(1)
_STRIDE = _FLOATS_PER_VERTEX * 4


# ---------------------------------------------------------------------------
# Small vector helpers
# ---------------------------------------------------------------------------
def _normalize(v):
    length = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    if length < 1e-9:
        return (0.0, 1.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _lerp(a, b, t):
    return (
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    )


def _rotate(point, yaw=0.0, pitch=0.0, roll=0.0):
    x, y, z = point
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        x, y = c * x - s * y, s * x + c * y
    if pitch:
        c, s = math.cos(pitch), math.sin(pitch)
        y, z = c * y - s * z, s * y + c * z
    if yaw:
        c, s = math.cos(yaw), math.sin(yaw)
        x, z = c * x + s * z, -s * x + c * z
    return (x, y, z)


# ---------------------------------------------------------------------------
# Mesh accumulator
# ---------------------------------------------------------------------------
class _MeshData:
    """Collects smooth-shaded and flat-shaded primitives."""

    def __init__(self):
        self.vertices = []
        self.indices = []

    def vertex(self, position, normal, color, glow):
        self.vertices.extend((
            position[0], position[1], position[2],
            normal[0], normal[1], normal[2],
            color[0], color[1], color[2],
            glow,
        ))
        return len(self.vertices) // _FLOATS_PER_VERTEX - 1

    # -- smooth surfaces -------------------------------------------------
    def add_smooth_surface(self, positions, triangles, color, glow=0.0, centers=None):
        """Append one closed/open surface with per-vertex averaged normals."""
        if not positions or not triangles:
            return
        normals = [[0.0, 0.0, 0.0] for _ in positions]
        for tri in triangles:
            a, b, c = tri
            pa, pb, pc = positions[a], positions[b], positions[c]
            n = _cross(_sub(pb, pa), _sub(pc, pa))
            for index in tri:
                normals[index][0] += n[0]
                normals[index][1] += n[1]
                normals[index][2] += n[2]

        base = len(self.vertices) // _FLOATS_PER_VERTEX
        for index, position in enumerate(positions):
            normal = _normalize(normals[index])
            if centers is not None:
                outward = _sub(position, centers[index])
                if _dot(normal, outward) < 0.0:
                    normal = (-normal[0], -normal[1], -normal[2])
            self.vertex(position, normal, color, glow)
        for tri in triangles:
            self.indices.extend((base + tri[0], base + tri[1], base + tri[2]))

    def add_ellipsoid(self, center, radii, color, glow=0.0, segments=16, rings=10):
        rx, ry, rz = radii
        positions = []
        for i in range(rings + 1):
            theta = math.pi * i / rings
            sin_theta, cos_theta = math.sin(theta), math.cos(theta)
            for j in range(segments + 1):
                phi = 2.0 * math.pi * j / segments
                positions.append((
                    center[0] + rx * sin_theta * math.cos(phi),
                    center[1] + ry * cos_theta,
                    center[2] + rz * sin_theta * math.sin(phi),
                ))
        triangles = []
        for i in range(rings):
            for j in range(segments):
                a = i * (segments + 1) + j
                b = a + segments + 1
                c = b + 1
                d = a + 1
                triangles.append((a, b, c))
                triangles.append((a, c, d))
        self.add_smooth_surface(positions, triangles, color, glow,
                                centers=[center] * len(positions))

    def add_lathe(self, profile, color, glow=0.0, segments=18, scale_z=0.7):
        """Surface of revolution around Y; profile is [(radius, y), ...]."""
        if len(profile) < 2:
            return
        positions = []
        centers = []
        for radius, y in profile:
            for j in range(segments + 1):
                phi = 2.0 * math.pi * j / segments
                positions.append((radius * math.cos(phi), y, radius * math.sin(phi) * scale_z))
                centers.append((0.0, y, 0.0))
        triangles = []
        rows = len(profile) - 1
        for i in range(rows):
            for j in range(segments):
                a = i * (segments + 1) + j
                b = a + segments + 1
                c = b + 1
                d = a + 1
                triangles.append((a, b, c))
                triangles.append((a, c, d))
        self.add_smooth_surface(positions, triangles, color, glow, centers=centers)

    def add_tube(self, points, radii, color, glow=0.0, segments=12,
                 width_scale=1.0, thickness_scale=1.0, up_hint=None):
        """Smooth tapered tube following a polyline, with parallel transport."""
        if len(points) < 2:
            return
        if not isinstance(radii, (list, tuple)):
            radii = [radii] * len(points)
        if len(radii) < len(points):
            radii = list(radii) + [radii[-1]] * (len(points) - len(radii))

        tangents = []
        for i in range(len(points)):
            if i == 0:
                tangent = _sub(points[1], points[0])
            elif i == len(points) - 1:
                tangent = _sub(points[-1], points[-2])
            else:
                tangent = _sub(points[i + 1], points[i - 1])
            tangents.append(_normalize(tangent))

        frames = []
        previous_normal = None
        for tangent in tangents:
            normal = None
            if previous_normal is not None:
                projected = _sub(previous_normal, _mul(tangent, _dot(previous_normal, tangent)))
                if math.sqrt(_dot(projected, projected)) >= 1e-6:
                    normal = _normalize(projected)

            if normal is None:
                hint = up_hint if up_hint is not None else (0.0, 1.0, 0.0)
                if abs(_dot(hint, tangent)) > 0.95:
                    hint = (1.0, 0.0, 0.0)
                normal = _normalize(_cross(hint, tangent))
            binormal = _normalize(_cross(tangent, normal))
            frames.append((normal, binormal))
            previous_normal = normal

        positions = []
        centers = []
        for i, (center, radius) in enumerate(zip(points, radii)):
            normal, binormal = frames[i]
            for j in range(segments + 1):
                phi = 2.0 * math.pi * j / segments
                offset = _add(
                    _mul(normal, math.cos(phi) * radius * width_scale),
                    _mul(binormal, math.sin(phi) * radius * thickness_scale),
                )
                positions.append(_add(center, offset))
                centers.append(center)

        triangles = []
        rows = len(points) - 1
        for i in range(rows):
            for j in range(segments):
                a = i * (segments + 1) + j
                b = a + segments + 1
                c = b + 1
                d = a + 1
                triangles.append((a, b, c))
                triangles.append((a, c, d))
        self.add_smooth_surface(positions, triangles, color, glow, centers=centers)

    def add_blade_between(self, start, end, width, thickness, color, glow=0.0,
                          up_hint=(0.0, 1.0, 0.0), segments=10, rings=6):
        """Smooth flattened ellipsoid spanning start -> end (fin/feather/ear)."""
        center = _mul(_add(start, end), 0.5)
        length = math.sqrt(_dot(_sub(end, start), _sub(end, start)))
        if length < 1e-6:
            return
        tangent = _normalize(_sub(end, start))
        up = _sub(up_hint, _mul(tangent, _dot(up_hint, tangent)))
        if math.sqrt(_dot(up, up)) < 1e-6:
            up = (0.0, 0.0, 1.0)
            up = _sub(up, _mul(tangent, _dot(up, tangent)))
        up = _normalize(up)
        side = _normalize(_cross(tangent, up))

        rx, ry, rz = width * 0.5, thickness * 0.5, length * 0.5
        local_positions = []
        for i in range(rings + 1):
            theta = math.pi * i / rings
            sin_theta, cos_theta = math.sin(theta), math.cos(theta)
            for j in range(segments + 1):
                phi = 2.0 * math.pi * j / segments
                local_positions.append((
                    rx * sin_theta * math.cos(phi),
                    ry * cos_theta,
                    rz * sin_theta * math.sin(phi),
                ))
        triangles = []
        for i in range(rings):
            for j in range(segments):
                a = i * (segments + 1) + j
                b = a + segments + 1
                c = b + 1
                d = a + 1
                triangles.append((a, b, c))
                triangles.append((a, c, d))

        positions = [
            _add(center, _add(_add(_mul(side, p[0]), _mul(up, p[1])), _mul(tangent, p[2])))
            for p in local_positions
        ]
        self.add_smooth_surface(positions, triangles, color, glow,
                                centers=[center] * len(positions))

    # -- flat / angular primitives --------------------------------------
    def add_box(self, center, size, color, glow=0.0, yaw=0.0, pitch=0.0, roll=0.0,
                top=1.0, bottom=1.0):
        hx, hy, hz = size[0] / 2.0, size[1] / 2.0, size[2] / 2.0
        local = (
            (-hx * bottom, -hy, -hz * bottom),
            (hx * bottom, -hy, -hz * bottom),
            (hx * bottom, -hy, hz * bottom),
            (-hx * bottom, -hy, hz * bottom),
            (-hx * top, hy, -hz * top),
            (hx * top, hy, -hz * top),
            (hx * top, hy, hz * top),
            (-hx * top, hy, hz * top),
        )
        corners = []
        for point in local:
            rotated = _rotate(point, yaw, pitch, roll)
            corners.append((center[0] + rotated[0], center[1] + rotated[1], center[2] + rotated[2]))
        c = corners
        self._quad(c[3], c[2], c[6], c[7], color, glow)
        self._quad(c[1], c[0], c[4], c[5], color, glow)
        self._quad(c[0], c[3], c[7], c[4], color, glow)
        self._quad(c[2], c[1], c[5], c[6], color, glow)
        self._quad(c[4], c[7], c[6], c[5], color, glow)
        self._quad(c[0], c[1], c[2], c[3], color, glow)

    def _quad(self, p0, p1, p2, p3, color, glow=0.0):
        normal = _normalize(_cross(_sub(p1, p0), _sub(p2, p0)))
        base = self.vertex(p0, normal, color, glow)
        self.vertex(p1, normal, color, glow)
        self.vertex(p2, normal, color, glow)
        self.vertex(p3, normal, color, glow)
        self.indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    # -- finalisation ----------------------------------------------------
    def arrays(self, scale=(1.0, 1.0, 1.0)):
        if not self.vertices:
            return numpy.zeros((0, _FLOATS_PER_VERTEX), dtype=numpy.float32), \
                   numpy.zeros((0,), dtype=numpy.uint32)
        vertices = numpy.asarray(self.vertices, dtype=numpy.float32).reshape(-1, _FLOATS_PER_VERTEX)
        if scale != (1.0, 1.0, 1.0):
            sx, sy, sz = scale
            vertices[:, 0] *= sx
            vertices[:, 1] *= sy
            vertices[:, 2] *= sz
            normals = vertices[:, 3:6] / numpy.asarray([sx, sy, sz], dtype=numpy.float32)
            lengths = numpy.linalg.norm(normals, axis=1)
            lengths[lengths < 1e-8] = 1.0
            vertices[:, 3:6] = normals / lengths[:, None]
        indices = numpy.asarray(self.indices, dtype=numpy.uint32)
        return vertices, indices


# ---------------------------------------------------------------------------
# Anatomy builder
# ---------------------------------------------------------------------------
class _HeroBuilder:
    def __init__(self, genome):
        self.genome = genome
        self.mesh = _MeshData()
        self.cls = genome.get("class", "humanoid")
        self.level = int(genome.get("level", 1))
        self.smoothness = float(genome.get("smoothness", 0.0))
        self.p = genome["proportions"]
        self.f = genome["face"]
        self.h = genome["head"]
        self.b = genome["body"]
        self.limbs = genome["limbs"]
        palette = genome["palette"]
        self.col = {key: tuple(value) for key, value in palette.items()}
        self.seg = max(9, min(22, 9 + int(self.smoothness * 12)))
        self.limb_seg = max(8, self.seg - 4)

    # -- top level -------------------------------------------------------
    def build(self):
        if self.level < 2:
            self._build_base_angular()
        elif self.cls == "beast":
            self._build_beast()
        elif self.cls == "aquatic":
            self._build_aquatic()
        elif self.cls == "flying":
            self._build_flying()
        elif self.cls == "golem":
            self._build_golem()
        else:
            self._build_humanoid()
        return self.mesh.arrays(scale=(self.p["build"], self.p["height"], self.p["build"]))

    # -- primitive wrappers ---------------------------------------------
    def ellipsoid(self, center, radii, color, glow=0.0, segments=None, rings=None):
        self.mesh.add_ellipsoid(
            center, radii, color, glow,
            segments=segments or self.seg,
            rings=rings or max(6, self.seg // 2),
        )

    def tube(self, points, radii, color, glow=0.0, segments=None,
             width_scale=1.0, thickness_scale=1.0, up_hint=None):
        self.mesh.add_tube(points, radii, color, glow,
                           segments=segments or self.limb_seg,
                           width_scale=width_scale,
                           thickness_scale=thickness_scale,
                           up_hint=up_hint)

    def lathe(self, profile, color, glow=0.0, scale_z=0.7):
        self.mesh.add_lathe(profile, color, glow, segments=self.seg, scale_z=scale_z)

    def blade(self, start, end, width, thickness, color, glow=0.0, up_hint=(0.0, 1.0, 0.0)):
        self.mesh.add_blade_between(start, end, width, thickness, color, glow,
                                    up_hint=up_hint,
                                    segments=max(8, self.limb_seg - 2),
                                    rings=max(5, self.seg // 3))

    def box(self, center, size, color, glow=0.0, top=1.0, bottom=1.0, yaw=0.0):
        self.mesh.add_box(center, size, color, glow, yaw=yaw, top=top, bottom=bottom)

    def claw(self, base, tip, radius, color, glow=0.0):
        self.tube([base, tip], [radius, 0.002], color, glow, segments=7)

    # -- shared anatomy --------------------------------------------------
    def _shoulder_offset(self):
        return 0.23 * self.p["shoulder"]

    def _hip_offset(self):
        return 0.11 * self.p["hip"]

    def _arm_points(self, side):
        sx = side * self._shoulder_offset()
        ey = 1.08
        ex = side * (0.30 + self.p["stance"] * 0.15)
        wy = 0.82
        wx = side * 0.35
        shoulder = (sx, 1.34, 0.0)
        elbow = (ex, ey, 0.01)
        wrist = (wx, wy, 0.04)
        arm_len = self.p["arm_length"]
        elbow = _lerp(shoulder, elbow, arm_len)
        wrist = _lerp(shoulder, wrist, arm_len)
        hand = _lerp(wrist, (wx, 0.71, 0.05), arm_len)
        return shoulder, elbow, wrist, hand

    def _leg_points(self, side):
        hx = side * self._hip_offset()
        hip = (hx, 0.83, 0.0)
        knee = (side * 0.13 + side * self.p["stance"] * 0.20, 0.46, 0.01)
        ankle = (side * 0.14 + side * self.p["stance"] * 0.30, 0.10, 0.02)
        leg_len = self.p["leg_length"]
        knee = _lerp(hip, knee, leg_len)
        ankle = _lerp(hip, ankle, leg_len)
        return hip, knee, ankle

    def _add_hand(self, wrist, side, anatomy_name="humanoid"):
        body = self.col["body"]
        secondary = self.col["secondary"]
        palm = _add(wrist, (0.0, -0.035, 0.015))
        self.ellipsoid(palm, (0.050, 0.065, 0.032), body)
        for index in range(4):
            x = palm[0] + (index - 1.5) * 0.021
            base = (x, palm[1] - 0.035, palm[2] + 0.010)
            tip = (x + side * 0.004, palm[1] - 0.100 - abs(index - 1.5) * 0.006,
                   palm[2] + 0.035)
            self.tube([base, tip], [0.010, 0.006], body, segments=6)
        thumb_base = (palm[0] + side * 0.040, palm[1] - 0.005, palm[2] + 0.02)
        thumb_tip = (palm[0] + side * 0.062, palm[1] - 0.045, palm[2] + 0.045)
        self.tube([thumb_base, thumb_tip], [0.011, 0.006], body, segments=6)
        if anatomy_name == "aquatic":
            # Webbing between the fingers.
            self.blade((palm[0] - 0.030, palm[1] - 0.060, palm[2] + 0.025),
                       (palm[0] + 0.030, palm[1] - 0.060, palm[2] + 0.025),
                       0.070, 0.010, secondary, up_hint=(0.0, 0.0, 1.0))

    def _add_foot(self, ankle, side, anatomy_name="humanoid"):
        body = self.col["body"]
        claw = self.col["claw"]
        forward = 0.075
        if anatomy_name == "golem":
            self.ellipsoid((ankle[0], 0.070, ankle[2] + forward * 1.2),
                           (0.130, 0.075, 0.190), body)
            return
        self.ellipsoid((ankle[0], 0.060, ankle[2] + forward),
                       (0.075, 0.052, 0.150), body)
        if anatomy_name == "flying":
            for index in range(3):
                x = ankle[0] + (index - 1) * 0.035
                base = (x, 0.060, ankle[2] + 0.13)
                mid = (x, 0.045, ankle[2] + 0.21)
                tip = (x, 0.035, ankle[2] + 0.27)
                self.tube([base, mid, tip], [0.018, 0.012, 0.004], body, segments=6)
                self.claw(tip, (x, 0.020, ankle[2] + 0.31), 0.008, claw)
            self.claw((ankle[0], 0.055, ankle[2] - 0.02),
                      (ankle[0], 0.035, ankle[2] - 0.10), 0.009, claw)
        else:
            for index in range(3):
                x = ankle[0] + (index - 1) * 0.032
                self.tube([(x, 0.055, ankle[2] + 0.12), (x, 0.045, ankle[2] + 0.20)],
                          [0.017, 0.012], body, segments=6)
            if anatomy_name == "beast" and self.limbs["claws"] > 0.25:
                for index in range(3):
                    x = ankle[0] + (index - 1) * 0.032
                    self.claw((x, 0.050, ankle[2] + 0.19),
                              (x, 0.030, ankle[2] + 0.25), 0.010 * self.limbs["claws"], claw)

    # -- face ------------------------------------------------------------
    def _surface_z(self, center, radii, x, y):
        rx, ry, rz = radii
        nx = (x - center[0]) / max(rx, 1e-6)
        ny = (y - center[1]) / max(ry, 1e-6)
        return center[2] + rz * math.sqrt(max(0.0, 1.0 - nx * nx - ny * ny))

    def _add_eyes(self, center, radii, lateral=0.38, glow=0.25):
        f = self.f
        col = self.col
        rx, ry, rz = radii
        eye_y = center[1] + ry * 0.08
        eye_x = rx * lateral * f["eye_spacing"]
        size = f["eye_size"]
        for side in (-1, 1):
            x = side * eye_x
            tilt = side * f["eye_tilt"] * 0.045
            y = eye_y + tilt
            z = self._surface_z(center, radii, x, y)
            er = 0.035 * size
            self.ellipsoid((x, y, z + er * 0.20),
                           (er, er * 1.10, er * 0.45), col["sclera"], glow=0.03,
                           segments=max(8, self.seg // 2), rings=5)
            self.ellipsoid((x, y, z + er * 0.52),
                           (er * 0.52, er * 0.62, er * 0.26), col["eye"],
                           glow=glow, segments=max(8, self.seg // 2), rings=5)
            self.ellipsoid((x, y, z + er * 0.62),
                           (er * 0.24, er * 0.28, er * 0.13), (0.02, 0.02, 0.02),
                           segments=8, rings=4)
            # Eyebrow ridge.
            inner = (x - side * er * 0.9, y + er * (1.35 + f["brow"] * 0.35), z + er * 0.05)
            outer = (x + side * er * 1.2, y + er * (1.15 + f["brow"] * 0.25), z - er * 0.10)
            self.tube([inner, outer], [0.011 * f["brow"], 0.008 * f["brow"]],
                      col["secondary"], segments=7)

    def _add_nose_and_mouth(self, center, radii, muzzle=None):
        f = self.f
        col = self.col
        rx, ry, rz = radii
        mouth_y = center[1] - ry * (0.34 + f["mouth"] * 0.06)

        if muzzle is not None:
            mcenter, mradii = muzzle
            mouth_y = mcenter[1] - mradii[1] * 0.28
            front = mcenter[2] + mradii[2]
            nose_z = front - 0.005
            nose_y = mcenter[1] + mradii[1] * 0.16
            self.ellipsoid((0.0, nose_y, nose_z),
                           (0.026 * f["nose"], 0.022 * f["nose"], 0.020 * f["nose"]),
                           col["secondary"], segments=10, rings=5)
            for side in (-1, 1):
                self.ellipsoid((side * 0.012, nose_y - 0.003, nose_z + 0.012),
                               (0.007, 0.006, 0.005), (0.05, 0.04, 0.035),
                               segments=6, rings=4)
        else:
            bridge_y = center[1] + ry * 0.02
            bridge_z = self._surface_z(center, radii, 0.0, bridge_y)
            nose_y = center[1] - ry * 0.09
            nose_z = self._surface_z(center, radii, 0.0, nose_y)
            self.tube([(0.0, bridge_y, bridge_z + 0.01), (0.0, nose_y, nose_z + 0.012)],
                      [0.012 * f["nose"], 0.024 * f["nose"]], col["body"], segments=8)
            self.ellipsoid((0.0, nose_y - 0.008, nose_z + 0.020),
                           (0.024 * f["nose"], 0.032 * f["nose"], 0.024 * f["nose"]),
                           col["body"], segments=10, rings=5)
            for side in (-1, 1):
                self.ellipsoid((side * 0.012 * f["nose"], nose_y - 0.016, nose_z + 0.036),
                               (0.007, 0.006, 0.004), col["mouth"], segments=6, rings=4)

        if f["beak"] > 0.35:
            base_y = center[1] - ry * 0.02
            base_z = self._surface_z(center, radii, 0.0, base_y)
            tip_z = base_z + rz * (0.55 + f["beak"] * 0.25)
            self.tube([
                (0.0, base_y + 0.012, base_z),
                (0.0, base_y - 0.006, base_z + (tip_z - base_z) * 0.55),
                (0.0, base_y - 0.030 * f["beak"], tip_z),
            ], [0.045 * f["beak"], 0.028 * f["beak"], 0.005], col["claw"],
                segments=10)
            self.tube([
                (0.0, base_y - 0.020, base_z),
                (0.0, base_y - 0.035, base_z + (tip_z - base_z) * 0.45),
            ], [0.034 * f["beak"], 0.006], col["secondary"], segments=9)
            return

        # Mouth line, slightly curved.
        points = []
        count = 7
        for index in range(count):
            t = index / (count - 1)
            x = (t - 0.5) * rx * 0.85 * f["mouth"]
            y = mouth_y + (abs(t - 0.5) * 2.0) * ry * 0.035
            z = self._surface_z(center, radii, x, y) + 0.008
            points.append((x, y, z))
        self.tube(points, [0.008 * f["mouth"]] * count, col["mouth"], segments=7)

        teeth = int(f.get("teeth", 0) or 0)
        if teeth > 0:
            tooth_size = float(f.get("tooth_size", 1.0) or 1.0)
            for index in range(teeth):
                t = (index + 0.5) / teeth
                x = (t - 0.5) * rx * 0.78 * f["mouth"]
                y = mouth_y + (abs(t - 0.5) * 2.0) * ry * 0.035 - ry * 0.012
                z = self._surface_z(center, radii, x, y) + 0.014
                self.ellipsoid(
                    (x, y, z),
                    (rx * 0.052 * tooth_size, ry * 0.078 * tooth_size, 0.010),
                    col["sclera"], segments=6, rings=4,
                )

        if f["fang"] > 0.2:
            for side in (-1, 1):
                x = side * rx * 0.34 * f["mouth"]
                y = mouth_y - ry * 0.01
                z = self._surface_z(center, radii, x, y) + 0.012
                self.claw((x, y, z), (x, y - 0.045 * f["fang"], z + 0.008),
                          0.010 * f["fang"], col["sclera"])

    def _add_ears(self, center, radii):
        col = self.col
        f = self.f
        rx, ry, rz = radii
        crest = self.h.get("crest", "none")
        if self.cls == "aquatic":
            for side in (-1, 1):
                start = (side * rx * 0.95, center[1] + ry * 0.10, center[2] - rz * 0.05)
                end = (side * (rx + 0.16 * f["ear"]), center[1] + ry * 0.36,
                       center[2] - rz * 0.35)
                self.blade(start, end, 0.11 * f["ear"], 0.016, col["secondary"],
                           up_hint=(0.0, 1.0, 0.0))
        elif self.cls == "beast":
            for side in (-1, 1):
                base = (side * rx * 0.78, center[1] + ry * 0.55, center[2] - rz * 0.05)
                tip = (side * (rx * 1.06 + 0.05 * f["ear"]),
                       center[1] + ry * (1.15 + 0.18 * f["ear"]),
                       center[2] - rz * 0.20)
                self.tube([base, _lerp(base, tip, 0.55), tip],
                          [0.040 * f["ear"], 0.028 * f["ear"], 0.008], col["body"], segments=8)
                self.blade(base, _lerp(base, tip, 0.85), 0.07 * f["ear"], 0.014,
                           col["secondary"], up_hint=(0.0, 1.0, 0.0))
        elif self.cls == "flying":
            for side in (-1, 1):
                base = (side * rx * 0.90, center[1] + ry * 0.25, center[2] - rz * 0.10)
                tip = (side * (rx * 1.20), center[1] + ry * 0.48, center[2] - rz * 0.48)
                self.blade(base, tip, 0.075 * f["ear"], 0.014, col["secondary"],
                           up_hint=(0.0, 1.0, 0.0))
        elif self.cls == "golem":
            return
        else:
            for side in (-1, 1):
                x = side * (rx * 0.98)
                y = center[1] + ry * 0.02
                z = center[2] - rz * 0.02
                self.ellipsoid((x, y, z), (0.020 * f["ear"], 0.048 * f["ear"], 0.032),
                               col["body"], segments=8, rings=5)
                self.ellipsoid((x + side * 0.004, y, z + 0.014),
                               (0.010, 0.026 * f["ear"], 0.010), col["secondary"],
                               segments=6, rings=4)
                if crest == "ears":
                    self.blade((x, y + 0.03, z), (x + side * 0.03, y + 0.14, z - 0.01),
                               0.05, 0.012, col["body"], up_hint=(0.0, 1.0, 0.0))

    def _add_hair(self, center, radii):
        col = self.col
        rx, ry, rz = radii
        style = self.h.get("hair", "short")
        if style == "none":
            return
        # Cap sits high and back so the face stays open.
        self.ellipsoid((0.0, center[1] + ry * 0.68, center[2] - rz * 0.12),
                       (rx * 1.03, ry * 0.42, rz * 0.96), col["secondary"])
        self.ellipsoid((0.0, center[1] + ry * 0.05, center[2] - rz * 0.56),
                       (rx * 0.96, ry * 0.90, rz * 0.58), col["secondary"])
        if style == "long":
            for side in (-1, 1):
                self.tube([
                    (side * rx * 0.78, center[1] + ry * 0.30, center[2] - rz * 0.50),
                    (side * rx * 0.86, center[1] - ry * 0.45, center[2] - rz * 0.62),
                    (side * rx * 0.78, center[1] - ry * 1.65, center[2] - rz * 0.45),
                ], [0.055, 0.045, 0.014], col["secondary"], segments=8)
        elif style == "braid":
            self.tube([
                (0.0, center[1] + ry * 0.15, center[2] - rz * 0.82),
                (0.0, center[1] - ry * 0.55, center[2] - rz * 1.02),
                (0.0, center[1] - ry * 1.55, center[2] - rz * 0.88),
            ], [0.050, 0.040, 0.012], col["secondary"], segments=9)
            self.ellipsoid((0.0, center[1] - ry * 1.65, center[2] - rz * 0.86),
                           (0.030, 0.045, 0.030), col["body"], segments=8, rings=5)
        elif style == "feathers":
            for index in range(3):
                x = (index - 1) * rx * 0.30
                self.blade((x, center[1] + ry * 0.82, center[2] - rz * 0.22),
                           (x * 1.4, center[1] + ry * 1.18, center[2] - rz * 0.92),
                           0.085, 0.014, col["secondary"], up_hint=(0.0, 1.0, 0.0))
        elif style == "mane":
            self._add_mane(center, radii)

    def _add_mane(self, center, radii):
        col = self.col
        rx, ry, rz = radii
        for index in range(9):
            angle = 2.0 * math.pi * index / 9.0
            start = (math.cos(angle) * rx * 0.95, center[1] - ry * 0.35,
                     center[2] + math.sin(angle) * rz * 0.85)
            end = (math.cos(angle) * (rx + 0.12), center[1] - ry * 1.15,
                   center[2] + math.sin(angle) * (rz + 0.12) - 0.08)
            self.blade(start, end, 0.085, 0.030, col["secondary"],
                       up_hint=(math.cos(angle), 0.0, math.sin(angle)))

    def _add_head_crest(self, center, radii):
        crest = self.h.get("crest", "none")
        size = self.h.get("crest_size", 1.0)
        col = self.col
        rx, ry, rz = radii
        if crest in ("none", "ears", "mane"):
            return
        if crest == "horns":
            for side in (-1, 1):
                base = (side * rx * 0.68, center[1] + ry * 0.70, center[2] - rz * 0.18)
                mid = (side * rx * 0.95, center[1] + ry * (1.05 + 0.20 * size),
                       center[2] - rz * 0.30)
                tip = (side * rx * 1.08, center[1] + ry * (1.30 + 0.35 * size),
                       center[2] - rz * 0.48)
                self.tube([base, mid, tip],
                          [0.040 * size, 0.026 * size, 0.004],
                          col["secondary"] if self.cls != "golem" else col["body"],
                          segments=9)
        elif crest == "fin":
            self.blade((0.0, center[1] + ry * 0.78, center[2] - rz * 0.25),
                       (0.0, center[1] + ry * (1.28 + 0.35 * size), center[2] - rz * 0.95),
                       0.13 * size, 0.020, col["secondary"], up_hint=(0.0, 1.0, 0.0))
            for side in (-1, 1):
                self.blade((side * rx * 0.30, center[1] + ry * 0.60, center[2] - rz * 0.20),
                           (side * rx * 0.62, center[1] + ry * 1.02, center[2] - rz * 0.82),
                           0.08 * size, 0.016, col["secondary"], up_hint=(0.0, 1.0, 0.0))
        elif crest == "feathers":
            for index in range(4):
                x = (index - 1.5) * rx * 0.28
                self.blade((x, center[1] + ry * 0.80, center[2] - rz * 0.20),
                           (x * 1.6, center[1] + ry * (1.05 + 0.30 * size),
                            center[2] - rz * (0.75 + 0.10 * index)),
                           0.09 * size, 0.014, col["secondary"], up_hint=(0.0, 1.0, 0.0))
        elif crest == "crest":
            self.blade((0.0, center[1] + ry * 0.78, center[2] - rz * 0.30),
                       (0.0, center[1] + ry * 1.20, center[2] - rz * 0.85),
                       0.10 * size, 0.018, col["secondary"], up_hint=(0.0, 1.0, 0.0))
        elif crest == "brow" and self.cls == "golem":
            self.tube([
                (-rx * 0.55, center[1] + ry * 0.30, center[2] + rz * 0.72),
                (0.0, center[1] + ry * 0.36, center[2] + rz * 0.82),
                (rx * 0.55, center[1] + ry * 0.30, center[2] + rz * 0.72),
            ], [0.020, 0.028, 0.020], col["secondary"], segments=9)

    def _add_humanoid_head(self, center):
        head = self.p["head"]
        shape = self.h.get("shape", "oval")
        rx, ry, rz = 0.155 * head, 0.205 * head, 0.175 * head
        if shape == "long":
            ry *= 1.12
            rx *= 0.94
            rz *= 0.96
        elif shape == "round":
            rx *= 1.07
            ry *= 0.95
            rz *= 1.06
        elif shape == "heart":
            rx *= 1.04
            ry *= 1.02
            rz *= 1.02
        radii = (rx, ry, rz)
        self.ellipsoid(center, radii, self.col["body"])
        jaw_drop = 0.72 if shape == "heart" else 0.78
        self.ellipsoid(
            (0.0, center[1] - ry * 0.42, center[2] + rz * 0.22),
            (rx * jaw_drop * self.f["jaw"], ry * 0.42, rz * 0.74 * self.f["cheek"]),
            self.col["body"],
        )
        for side in (-1, 1):
            self.ellipsoid((side * rx * 0.48, center[1] - ry * 0.22,
                            center[2] + rz * 0.42),
                           (rx * 0.34, ry * 0.28, rz * 0.42), self.col["body"],
                           segments=10, rings=6)
        self._add_eyes(center, radii, lateral=0.36)
        if self.f.get("muzzle", 0.0) > 0.30:
            muzzle_len = 0.10 + 0.10 * self.f["muzzle"]
            muzzle_center = (0.0, center[1] - ry * 0.18, center[2] + rz * 0.76)
            muzzle_radii = (rx * 0.70, ry * 0.50, muzzle_len * 0.92)
            self.ellipsoid(muzzle_center, muzzle_radii, self.col["body"])
            self._add_nose_and_mouth(center, radii, muzzle=(muzzle_center, muzzle_radii))
        else:
            self._add_nose_and_mouth(center, radii)
        self._add_ears(center, radii)
        self._add_hair(center, radii)
        self._add_head_crest(center, radii)

    def _add_beast_head(self, head_center):
        head = self.p["head"]
        shape = self.h.get("shape", "canine")
        rx, ry, rz = 0.125 * head, 0.140 * head, 0.150 * head
        if shape == "feline":
            rx *= 1.04
            ry *= 0.96
            rz *= 0.94
        elif shape == "bovine":
            rx *= 0.98
            ry *= 1.04
            rz *= 1.02
        elif shape == "draconic":
            rx *= 1.02
            ry *= 1.06
            rz *= 1.08
        radii = (rx, ry, rz)
        self.ellipsoid(head_center, radii, self.col["body"])
        muzzle_len = 0.10 + 0.10 * self.f["muzzle"]
        muzzle_center = (0.0, head_center[1] - ry * 0.20,
                         head_center[2] + rz * 0.78)
        muzzle_radii = (rx * 0.72, ry * 0.52, muzzle_len * 0.92)
        self.ellipsoid(muzzle_center, muzzle_radii, self.col["body"])
        self.ellipsoid((0.0, head_center[1] - ry * 0.62,
                        head_center[2] + rz * 0.60),
                       (rx * 0.62, ry * 0.34, rz * 0.64), self.col["body"])
        self._add_eyes(head_center, radii, lateral=0.46, glow=0.30)
        self._add_nose_and_mouth(head_center, radii, muzzle=(muzzle_center, muzzle_radii))
        self._add_ears(head_center, radii)
        self._add_head_crest(head_center, radii)

    def _add_aquatic_head(self, center):
        head = self.p["head"]
        shape = self.h.get("shape", "mer")
        rx, ry, rz = 0.165 * head, 0.195 * head, 0.185 * head
        if shape == "eel":
            rx *= 0.88
            ry *= 0.96
            rz *= 1.10
        elif shape == "cetacean":
            rx *= 1.06
            ry *= 1.02
            rz *= 1.10
        radii = (rx, ry, rz)
        self.ellipsoid(center, radii, self.col["body"])
        self.ellipsoid((0.0, center[1] - ry * 0.38, center[2] + rz * 0.30),
                       (rx * 0.82 * self.f["jaw"], ry * 0.42, rz * 0.82),
                       self.col["body"])
        self._add_eyes(center, radii, lateral=0.44, glow=0.35)
        self._add_nose_and_mouth(center, radii)
        self._add_ears(center, radii)
        self._add_head_crest(center, radii)
        # Gill slits on the neck.
        for side in (-1, 1):
            for index in range(3):
                self.blade(
                    (side * rx * 0.55, center[1] - ry * (0.62 + index * 0.16),
                     center[2] - rz * 0.42),
                    (side * rx * 0.72, center[1] - ry * (0.68 + index * 0.16),
                     center[2] - rz * 0.62),
                    0.045, 0.008, self.col["secondary"], up_hint=(0.0, 1.0, 0.0),
                )

    def _add_flying_head(self, center):
        head = self.p["head"]
        shape = self.h.get("shape", "avian")
        rx, ry, rz = 0.145 * head, 0.185 * head, 0.165 * head
        if shape == "owl":
            rx *= 1.10
            ry *= 1.04
            rz *= 1.06
        elif shape == "harpy":
            rx *= 0.94
            ry *= 1.04
            rz *= 1.00
        radii = (rx, ry, rz)
        self.ellipsoid(center, radii, self.col["body"])
        self.ellipsoid((0.0, center[1] - ry * 0.42, center[2] + rz * 0.28),
                       (rx * 0.76, ry * 0.40, rz * 0.72), self.col["body"])
        self._add_eyes(center, radii, lateral=0.40, glow=0.30)
        if self.f.get("muzzle", 0.0) > 0.30:
            muzzle_len = 0.10 + 0.10 * self.f["muzzle"]
            muzzle_center = (0.0, center[1] - ry * 0.18, center[2] + rz * 0.76)
            muzzle_radii = (rx * 0.70, ry * 0.50, muzzle_len * 0.92)
            self.ellipsoid(muzzle_center, muzzle_radii, self.col["body"])
            self._add_nose_and_mouth(center, radii, muzzle=(muzzle_center, muzzle_radii))
        else:
            self._add_nose_and_mouth(center, radii)
        self._add_ears(center, radii)
        if self.h.get("hair") != "feathers":
            self._add_hair(center, radii)
        self._add_head_crest(center, radii)

    def _add_golem_head(self, center):
        head = self.p["head"]
        shape = self.h.get("shape", "boulder")
        rx, ry, rz = 0.185 * head, 0.205 * head, 0.180 * head
        if shape == "monolith":
            rx *= 0.92
            ry *= 1.10
            rz *= 0.96
        elif shape == "carved":
            rx *= 1.06
            ry *= 0.96
            rz *= 1.04
        radii = (rx, ry, rz)
        self.ellipsoid(center, radii, self.col["body"])
        self.ellipsoid((0.0, center[1] - ry * 0.44, center[2] + rz * 0.28),
                       (rx * 0.82 * self.f["jaw"], ry * 0.46, rz * 0.82),
                       self.col["secondary"])
        # Recessed eye sockets with glowing eyes.
        eye_y = center[1] + ry * 0.02
        eye_x = rx * 0.42 * self.f["eye_spacing"]
        for side in (-1, 1):
            x = side * eye_x
            z = self._surface_z(center, radii, x, eye_y)
            self.ellipsoid((x, eye_y, z - 0.006),
                           (0.048, 0.040, 0.025), (0.04, 0.04, 0.035),
                           segments=10, rings=5)
            self.ellipsoid((x, eye_y, z + 0.010),
                           (0.025 * self.f["eye_size"], 0.020 * self.f["eye_size"], 0.012),
                           self.col["eye"], glow=1.1, segments=9, rings=5)
        # Heavy brow.
        self.tube([
            (-eye_x * 1.6, eye_y + 0.055, self._surface_z(center, radii, -eye_x, eye_y) + 0.006),
            (0.0, eye_y + 0.070, self._surface_z(center, radii, 0.0, eye_y) + 0.012),
            (eye_x * 1.6, eye_y + 0.055, self._surface_z(center, radii, eye_x, eye_y) + 0.006),
        ], [0.020, 0.026, 0.020], self.col["secondary"], segments=8)
        # Nose block.
        nose_y = center[1] - ry * 0.14
        nose_z = self._surface_z(center, radii, 0.0, nose_y)
        self.ellipsoid((0.0, nose_y, nose_z + 0.015),
                       (0.035, 0.045, 0.030), self.col["secondary"],
                       segments=8, rings=5)
        # Mouth crack.
        crack_y = center[1] - ry * 0.42
        crack = []
        for index in range(6):
            t = index / 5.0
            x = (t - 0.5) * rx * 0.76
            y = crack_y + (0.012 if index % 2 else -0.004)
            z = self._surface_z(center, radii, x, y) + 0.010
            crack.append((x, y, z))
        self.tube(crack, [0.010] * 6, self.col["mouth"], segments=6)
        self._add_head_crest(center, radii)

    # -- optional anatomy features --------------------------------------
    def _add_back_wings(self, y, z, span_scale=1.0):
        """Wings for non-flying classes whose description asks for them."""
        if self.limbs.get("wings", 0.0) <= 0.2:
            return
        body = self.col["body"]
        secondary = self.col["secondary"]
        span = self.p["wing_span"] * self.limbs["wings"] * span_scale
        for side in (-1, 1):
            shoulder = (side * 0.16 * self.p["shoulder"], y, z)
            elbow = (side * 0.55 * span, y + 0.10, z + 0.02)
            wrist = (side * 0.95 * span, y + 0.02, z - 0.04)
            tip = (side * 1.18 * span, y - 0.12, z - 0.10)
            self.ellipsoid(shoulder, (0.068, 0.068, 0.068), body,
                           segments=9, rings=5)
            self.tube([shoulder, elbow], [0.052, 0.038], body,
                      segments=self.limb_seg)
            self.ellipsoid(elbow, (0.038, 0.038, 0.038), body,
                           segments=9, rings=5)
            self.tube([elbow, wrist], [0.036, 0.024], body,
                      segments=self.limb_seg)
            self.tube([wrist, tip], [0.022, 0.005], body,
                      segments=max(8, self.limb_seg - 2))
            for index in range(5):
                t = index / 4.0
                if t < 0.6:
                    base = _lerp(elbow, wrist, t / 0.6)
                else:
                    base = _lerp(wrist, tip, (t - 0.6) / 0.4)
                end = _add(base, (side * 0.03, -0.08 - 0.10 * t, -0.23 - 0.12 * t))
                self.blade(base, end, 0.072 + 0.045 * t, 0.012, secondary,
                           up_hint=(0.0, 1.0, 0.0))

    # -- class bodies ----------------------------------------------------
    def _build_base_angular(self):
        body = self.col["body"]
        hair = self.col["secondary"]
        eye = self.col["eye"]
        sclera = self.col["sclera"]
        mouth = self.col["mouth"]

        for side in (-1, 1):
            x = side * 0.17
            self.box((x, 0.40, 0.0), (0.19, 0.78, 0.23), body)
            self.box((x, 0.075, 0.055), (0.23, 0.15, 0.34), body)
            self.box((x, 0.72, 0.0), (0.21, 0.20, 0.25), body, top=0.94)
            self.box((x, 0.12, 0.20), (0.19, 0.10, 0.12), body)

        self.box((0.0, 0.88, 0.0), (0.44, 0.22, 0.28), body)
        self.box((0.0, 1.18, 0.0), (0.48, 0.46, 0.30), body, top=1.12, bottom=0.92)
        self.box((0.0, 1.37, 0.0), (0.52, 0.14, 0.32), body, top=0.92)
        self.box((0.0, 1.46, 0.0), (0.16, 0.12, 0.16), body)

        for side in (-1, 1):
            self.box((side * 0.33, 1.36, 0.0), (0.18, 0.16, 0.22), body, top=0.88)
            x = side * 0.37
            self.box((x, 1.17, 0.0), (0.16, 0.45, 0.18), body)
            self.box((x, 0.92, 0.0), (0.15, 0.18, 0.17), body, top=0.96)
            self.box((x, 0.73, 0.02), (0.14, 0.16, 0.18), body)

        center = (0.0, 1.67, 0.0)
        radii = (0.18, 0.20, 0.18)
        self.box(center, (0.36, 0.40, 0.36), body)
        self.box((0.0, 1.845, -0.005), (0.37, 0.075, 0.37), hair, top=0.90)
        self.box((0.0, 1.67, -0.175), (0.32, 0.28, 0.045), hair)
        for side in (-1, 1):
            self.box((side * 0.18, 1.67, 0.0), (0.032, 0.09, 0.07), body)
            self.box((side * 0.078, 1.705, 0.176), (0.062, 0.040, 0.020), sclera)
            self.box((side * 0.078, 1.705, 0.190), (0.028, 0.026, 0.012), eye)
            self.box((side * 0.080, 1.760, 0.178), (0.095, 0.020, 0.020), hair, yaw=0.06)
        self.box((0.0, 1.655, 0.188), (0.040, 0.075, 0.040), body)
        self.box((0.0, 1.585, 0.182), (0.125, 0.020, 0.020), mouth)
        self.box((0.0, 1.575, 0.176), (0.075, 0.012, 0.012), body)

    def _build_humanoid(self):
        body = self.col["body"]
        p = self.p
        hip = p["hip"]
        waist = p["waist"]
        chest = p["torso"] * self.b["chest"]
        shoulder = p["shoulder"]
        hunch = self.b["hunch"] * 0.10

        profile = [
            (0.185 * hip, 0.80),
            (0.205 * hip, 0.86),
            (0.195 * hip, 0.92),
            (0.152 * waist, 0.99),
            (0.160 * waist, 1.06),
            (0.185 * chest, 1.13),
            (0.225 * chest, 1.22),
            (0.235 * chest, 1.29),
            (0.212 * shoulder, 1.35),
            (0.158 * shoulder, 1.40),
            (0.105, 1.44),
        ]
        self.lathe(profile, body, scale_z=0.62)
        self.ellipsoid((0.0, 0.835, 0.0), (0.205 * hip, 0.125, 0.150),
                       body, segments=self.seg, rings=6)
        # Chest volume.
        self.ellipsoid((0.0 + hunch * 0.02, 1.245, 0.045 + hunch),
                       (0.180 * chest, 0.155, 0.140), body,
                       segments=self.seg, rings=6)
        self.tube([(0.0, 1.395, hunch * 0.4), (0.0, 1.50, hunch * 0.8)],
                  [0.075 * p["neck"], 0.082 * p["neck"]], body, segments=self.limb_seg)

        head_center = (0.0, 1.665, hunch * 1.3)
        self._add_humanoid_head(head_center)

        for side in (-1, 1):
            shoulder_p, elbow, wrist, hand = self._arm_points(side)
            shoulder_p = _add(shoulder_p, (0.0, 0.0, hunch * 0.8))
            elbow = _add(elbow, (0.0, 0.0, hunch * 1.0))
            wrist = _add(wrist, (0.0, 0.0, hunch * 1.2))
            hand = _add(hand, (0.0, 0.0, hunch * 1.2))
            self.ellipsoid(shoulder_p, (0.085, 0.090, 0.090), body,
                           segments=self.seg, rings=6)
            self.tube([shoulder_p, elbow], [0.075, 0.058], body, segments=self.limb_seg)
            self.ellipsoid(elbow, (0.058, 0.058, 0.058), body, segments=10, rings=5)
            self.tube([elbow, wrist], [0.055, 0.043], body, segments=self.limb_seg)
            self.ellipsoid(wrist, (0.043, 0.045, 0.043), body, segments=9, rings=5)
            self._add_hand(hand, side)

            hip_p, knee, ankle = self._leg_points(side)
            self.ellipsoid(hip_p, (0.105, 0.100, 0.100), body, segments=10, rings=5)
            self.tube([hip_p, knee], [0.100, 0.078], body, segments=self.limb_seg)
            self.ellipsoid(knee, (0.075, 0.075, 0.075), body, segments=10, rings=5)
            self.tube([knee, ankle], [0.075, 0.050], body, segments=self.limb_seg)
            self.ellipsoid(ankle, (0.052, 0.050, 0.052), body, segments=9, rings=5)
            self._add_foot(ankle, side)

        self._add_back_wings(1.30, -0.15)

    def _build_beast(self):
        body = self.col["body"]
        p = self.p
        hunch = self.b["hunch"] * 0.10
        self.tube([
            (0.0, 0.96, -0.60),
            (0.0, 1.00, -0.30),
            (0.0, 1.045, 0.0),
            (0.0, 1.02, 0.28),
            (0.0, 0.98, 0.46),
        ], [0.150, 0.190, 0.230 * self.b["chest"], 0.220, 0.170],
            body, segments=self.seg)
        self.ellipsoid((0.0, 0.99, 0.30), (0.220, 0.185, 0.190), body,
                       segments=self.seg, rings=7)
        self.ellipsoid((0.0, 0.95, -0.44), (0.190, 0.170, 0.180), body,
                       segments=self.seg, rings=7)

        neck_start = (0.0, 1.02, 0.46)
        neck_end = (0.0, 1.18 + hunch, 0.66)
        self.tube([neck_start, neck_end], [0.110 * p["neck"], 0.085 * p["neck"]],
                  body, segments=self.limb_seg)
        head_center = (0.0, 1.28 + hunch, 0.76)
        self._add_beast_head(head_center)

        for side in (-1, 1):
            # Front legs.
            shoulder = (side * 0.18, 0.98, 0.38)
            elbow = (side * 0.20, 0.56, 0.45)
            wrist = (side * 0.22, 0.13, 0.47)
            self.ellipsoid(shoulder, (0.085, 0.085, 0.085), body, segments=10, rings=5)
            self.tube([shoulder, elbow], [0.078, 0.055], body, segments=self.limb_seg)
            self.ellipsoid(elbow, (0.058, 0.058, 0.058), body, segments=9, rings=5)
            self.tube([elbow, wrist], [0.055, 0.042], body, segments=self.limb_seg)
            self._add_foot(wrist, side, "beast")
            # Hind legs.
            hip = (side * 0.17, 0.96, -0.44)
            knee = (side * 0.23, 0.58, -0.50)
            hock = (side * 0.20, 0.30, -0.62)
            foot = (side * 0.21, 0.13, -0.52)
            self.ellipsoid(hip, (0.095, 0.095, 0.095), body, segments=10, rings=5)
            self.tube([hip, knee], [0.090, 0.060], body, segments=self.limb_seg)
            self.ellipsoid(knee, (0.062, 0.062, 0.062), body, segments=9, rings=5)
            self.tube([knee, hock], [0.060, 0.042], body, segments=self.limb_seg)
            self.ellipsoid(hock, (0.045, 0.045, 0.045), body, segments=8, rings=4)
            self.tube([hock, foot], [0.042, 0.038], body, segments=self.limb_seg)
            self._add_foot(foot, side, "beast")

        if self.limbs["tail"] > 0.15:
            length = self.p["tail_length"]
            self.tube([
                (0.0, 1.00, -0.60),
                (0.0, 1.035, -0.72),
                (0.0, 1.09, -0.86 - 0.10 * length),
                (0.0, 1.16, -0.98 - 0.18 * length),
            ], [0.060, 0.048, 0.030, 0.012], body, segments=self.limb_seg)
            self.ellipsoid((0.0, 1.16, -0.98 - 0.18 * length),
                           (0.040, 0.045, 0.055), self.col["secondary"],
                           segments=10, rings=5)

        if self.h.get("hair") == "mane":
            self._add_mane((0.0, 1.12, 0.42), (0.18, 0.16, 0.15))
        self._add_back_wings(1.15, -0.32)

    def _build_aquatic(self):
        body = self.col["body"]
        secondary = self.col["secondary"]
        p = self.p
        hunch = self.b["hunch"] * 0.10

        profile = [
            (0.170 * p["hip"], 0.80),
            (0.195 * p["hip"], 0.86),
            (0.180 * p["hip"], 0.93),
            (0.145 * p["waist"], 1.00),
            (0.155 * p["waist"], 1.07),
            (0.185 * p["torso"] * self.b["chest"], 1.15),
            (0.225 * p["torso"] * self.b["chest"], 1.23),
            (0.230 * p["torso"] * self.b["chest"], 1.30),
            (0.205 * p["shoulder"], 1.36),
            (0.155 * p["shoulder"], 1.41),
            (0.105, 1.45),
        ]
        self.lathe(profile, body, scale_z=0.64)
        self.ellipsoid((0.0, 0.81, 0.0), (0.195 * p["hip"], 0.120, 0.145), body,
                       segments=self.seg, rings=6)
        self.tube([(0.0, 1.40, hunch * 0.4), (0.0, 1.52, hunch * 0.8)],
                  [0.072 * p["neck"], 0.082 * p["neck"]], body, segments=self.limb_seg)
        head_center = (0.0, 1.70, hunch * 1.2)
        self._add_aquatic_head(head_center)

        for side in (-1, 1):
            shoulder_p, elbow, wrist, hand = self._arm_points(side)
            shoulder_p = _add(shoulder_p, (0.0, -0.04, hunch * 0.8))
            elbow = _add(elbow, (0.0, 0.0, hunch * 1.0))
            wrist = _add(wrist, (0.0, 0.0, hunch * 1.2))
            hand = _add(hand, (0.0, 0.0, hunch * 1.2))
            self.ellipsoid(shoulder_p, (0.082, 0.085, 0.085), body,
                           segments=self.seg, rings=6)
            self.tube([shoulder_p, elbow], [0.070, 0.054], body, segments=self.limb_seg)
            self.ellipsoid(elbow, (0.054, 0.054, 0.054), body, segments=9, rings=5)
            self.tube([elbow, wrist], [0.052, 0.040], body, segments=self.limb_seg)
            self.ellipsoid(wrist, (0.040, 0.040, 0.040), body, segments=9, rings=5)
            self._add_hand(hand, side, "aquatic")
            # Forearm fin.
            self.blade(_add(elbow, (side * 0.015, 0.0, -0.045)),
                       _add(wrist, (side * 0.03, 0.03, -0.13)),
                       0.12 * max(0.4, self.limbs["fins"]), 0.016, secondary,
                       up_hint=(0.0, 1.0, 0.0))

        if self.limbs["tail"] > 0.15:
            length = p["tail_length"]
            tail_points = [
                (0.0, 0.80, 0.0),
                (0.0, 0.66, -0.06),
                (0.0, 0.50, -0.16),
                (0.0, 0.34, -0.30 - 0.05 * length),
                (0.0, 0.20, -0.50 - 0.10 * length),
                (0.0, 0.11, -0.72 - 0.16 * length),
            ]
            self.tube(tail_points, [0.195, 0.170, 0.140, 0.105, 0.070, 0.030],
                      body, segments=self.seg)
            tip = tail_points[-1]
            for side in (-1, 1):
                self.blade(tip, (side * 0.26, tip[1] + 0.01, tip[2] - 0.22),
                           0.16, 0.022, secondary, up_hint=(0.0, 1.0, 0.0))
            self.blade((0.0, 1.30, -0.16), (0.0, 1.04, -0.42), 0.10, 0.018,
                       secondary, up_hint=(0.0, 1.0, 0.0))

    def _build_flying(self):
        body = self.col["body"]
        secondary = self.col["secondary"]
        p = self.p
        hunch = self.b["hunch"] * 0.10

        profile = [
            (0.155 * p["hip"], 0.80),
            (0.175 * p["hip"], 0.86),
            (0.165 * p["hip"], 0.93),
            (0.130 * p["waist"], 1.00),
            (0.145 * p["waist"], 1.07),
            (0.175 * p["torso"] * self.b["chest"], 1.15),
            (0.215 * p["torso"] * self.b["chest"], 1.23),
            (0.225 * p["torso"] * self.b["chest"], 1.30),
            (0.205 * p["shoulder"], 1.36),
            (0.150 * p["shoulder"], 1.41),
            (0.100, 1.45),
        ]
        self.lathe(profile, body, scale_z=0.60)
        self.ellipsoid((0.0, 0.83, 0.0), (0.180 * p["hip"], 0.115, 0.140), body,
                       segments=self.seg, rings=6)
        self.tube([(0.0, 1.41, hunch * 0.4), (0.0, 1.52, hunch * 0.8)],
                  [0.065 * p["neck"], 0.075 * p["neck"]], body, segments=self.limb_seg)
        head_center = (0.0, 1.69, hunch * 1.2)
        self._add_flying_head(head_center)

        for side in (-1, 1):
            # Wing-arms: the arm itself becomes the wing.
            shoulder_p = (side * 0.20 * p["shoulder"], 1.35, hunch * 0.6)
            elbow = (side * 0.54 * p["wing_span"], 1.36, 0.02 + hunch)
            wrist = (side * 0.94 * p["wing_span"], 1.26, 0.0 + hunch)
            tip = (side * 1.18 * p["wing_span"], 1.12, -0.08 + hunch)
            self.ellipsoid(shoulder_p, (0.075, 0.080, 0.080), body,
                           segments=10, rings=5)
            self.tube([shoulder_p, elbow], [0.060, 0.045], body, segments=self.limb_seg)
            self.ellipsoid(elbow, (0.045, 0.045, 0.045), body, segments=9, rings=5)
            self.tube([elbow, wrist], [0.042, 0.030], body, segments=self.limb_seg)
            self.tube([wrist, tip], [0.028, 0.006], body, segments=max(8, self.limb_seg - 2))
            self.claw(tip, _add(tip, (side * 0.035, 0.005, 0.035)), 0.010, self.col["claw"])

            # Feathers trailing from the wing.
            for index in range(6):
                t = index / 5.0
                if t < 0.55:
                    base = _lerp(elbow, wrist, t / 0.55)
                else:
                    base = _lerp(wrist, tip, (t - 0.55) / 0.45)
                end = _add(base, (side * 0.03, -0.08 - 0.12 * t, -0.24 - 0.12 * t))
                self.blade(base, end, 0.075 + 0.055 * t, 0.012, secondary,
                           up_hint=(0.0, 1.0, 0.0))

            # Legs, with talons.
            hip_p, knee, ankle = self._leg_points(side)
            self.ellipsoid(hip_p, (0.092, 0.090, 0.090), body, segments=10, rings=5)
            self.tube([hip_p, knee], [0.085, 0.062], body, segments=self.limb_seg)
            self.ellipsoid(knee, (0.060, 0.060, 0.060), body, segments=9, rings=5)
            self.tube([knee, ankle], [0.058, 0.038], body, segments=self.limb_seg)
            self.ellipsoid(ankle, (0.040, 0.040, 0.040), body, segments=8, rings=4)
            self._add_foot(ankle, side, "flying")

        if self.limbs["tail"] > 0.15:
            for index in range(3):
                x = (index - 1) * 0.06
                self.blade((x, 0.86, -0.14), (x * 1.8, 0.68, -0.48),
                           0.085, 0.012, secondary, up_hint=(0.0, 1.0, 0.0))

    def _build_golem(self):
        body = self.col["body"]
        secondary = self.col["secondary"]
        p = self.p
        hunch = self.b["hunch"] * 0.08

        self.ellipsoid((0.0, 0.84, 0.0), (0.235 * p["hip"], 0.170, 0.190), secondary,
                       segments=self.seg, rings=7)
        self.ellipsoid((0.0, 1.03, 0.01), (0.270 * p["waist"], 0.190, 0.210), body,
                       segments=self.seg, rings=7)
        self.ellipsoid((0.0, 1.27, 0.02), (0.345 * p["torso"] * self.b["chest"],
                                           0.240, 0.235), body,
                       segments=self.seg, rings=8)
        self.ellipsoid((0.0, 1.43, hunch * 0.5), (0.390 * p["shoulder"], 0.145, 0.220),
                       secondary, segments=self.seg, rings=6)
        self.ellipsoid((0.0, 1.53, hunch * 0.8), (0.110 * p["neck"], 0.085, 0.110),
                       secondary, segments=10, rings=5)
        head_center = (0.0, 1.66, hunch * 1.2)
        self._add_golem_head(head_center)

        for side in (-1, 1):
            shoulder_p = (side * 0.36, 1.38, hunch * 0.6)
            elbow = (side * 0.50, 1.08, 0.02 + hunch)
            wrist = (side * 0.55, 0.80, 0.04 + hunch)
            self.ellipsoid(shoulder_p, (0.130, 0.125, 0.125), secondary,
                           segments=10, rings=6)
            self.tube([shoulder_p, elbow], [0.115, 0.095], body, segments=self.limb_seg)
            self.ellipsoid(elbow, (0.095, 0.095, 0.095), secondary, segments=9, rings=5)
            self.tube([elbow, wrist], [0.095, 0.082], body, segments=self.limb_seg)
            self.ellipsoid((wrist[0], wrist[1] - 0.06, wrist[2]),
                           (0.105, 0.110, 0.100), secondary, segments=10, rings=6)

            hip_p = (side * 0.17, 0.84, 0.0)
            knee = (side * 0.21, 0.47, 0.01)
            ankle = (side * 0.23, 0.11, 0.02)
            self.ellipsoid(hip_p, (0.140, 0.130, 0.130), secondary,
                           segments=10, rings=6)
            self.tube([hip_p, knee], [0.135, 0.110], body, segments=self.limb_seg)
            self.ellipsoid(knee, (0.110, 0.110, 0.105), secondary, segments=9, rings=5)
            self.tube([knee, ankle], [0.110, 0.095], body, segments=self.limb_seg)
            self._add_foot(ankle, side, "golem")
        self._add_back_wings(1.32, -0.22)


# ---------------------------------------------------------------------------
# Drawable model
# ---------------------------------------------------------------------------
class PlayerModel:
    """Drawable hero model.  Rebuilds its mesh whenever the genome changes."""

    def __init__(self, shader: Shader = None):
        self.shader = shader if shader is not None else Shader(
            PLAYER_HERO_VERTEX_SHADER_SRC, PLAYER_HERO_FRAGMENT_SHADER_SRC
        )
        self.vao = glGenVertexArrays(1)
        self.vbo = glGenBuffers(1)
        self.ebo = glGenBuffers(1)
        self.index_count = 0
        self.genome = None
        self.appended_models = []
        self.weapon_models = {}
        self.set_genome(base_genome())

    # ------------------------------------------------------------------
    def set_genome(self, genome):
        genome = ensure_genome(genome)
        if self.genome == genome:
            return
        self.genome = genome
        vertices, indices = _HeroBuilder(genome).build()
        self._upload(vertices, indices)
        self.index_count = len(indices)

    def _upload(self, vertices, indices):
        glBindVertexArray(self.vao)
        glBindBuffer(GL_ARRAY_BUFFER, self.vbo)
        if vertices.size:
            glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)
        else:
            glBufferData(GL_ARRAY_BUFFER, 0, None, GL_STATIC_DRAW)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        if indices.size:
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)
        else:
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, 0, None, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, _STRIDE, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, _STRIDE, ctypes.c_void_p(3 * 4))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, _STRIDE, ctypes.c_void_p(6 * 4))
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, _STRIDE, ctypes.c_void_p(9 * 4))
        glEnableVertexAttribArray(3)

        glBindVertexArray(0)
        glBindBuffer(GL_ARRAY_BUFFER, 0)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)

    # ------------------------------------------------------------------
    def add_model(self, model):
        self.appended_models.append(model)

    def change_model_weapon(self, model, hand):
        self.weapon_models[hand] = model

    def get_model_matrix(self, position, rotation_yaw):
        c = numpy.cos(rotation_yaw)
        s = numpy.sin(rotation_yaw)
        rot_y = numpy.array([
            [c, 0, s, 0],
            [0, 1, 0, 0],
            [-s, 0, c, 0],
            [0, 0, 0, 1]
        ], dtype=numpy.float32)
        trans = numpy.eye(4, dtype=numpy.float32)
        trans[0, 3] = position[0]
        trans[1, 3] = position[1]
        trans[2, 3] = position[2]
        return trans @ rot_y

    def draw(self, position, rotation_yaw, view, projection, light_dir, light_intensity,
             animate=True):
        bob = math.sin(time.monotonic() * 1.7) * 0.008 if animate else 0.0
        model_matrix = self.get_model_matrix(
            (position[0], position[1] + bob, position[2]), rotation_yaw
        )

        try:
            camera_position = numpy.linalg.inv(view)[:3, 3]
        except numpy.linalg.LinAlgError:
            camera_position = numpy.array([0.0, 0.0, 0.0], dtype=numpy.float32)

        glUseProgram(self.shader.program)
        self.shader.set_mat4("uView", view)
        self.shader.set_mat4("uProjection", projection)
        self.shader.set_vec3("uLightDir", light_dir)
        self.shader.set_float("uLightIntensity", light_intensity)
        self.shader.set_vec3("uCameraPos", camera_position)
        self.shader.set_mat4("uModel", model_matrix)

        if self.index_count:
            glBindVertexArray(self.vao)
            glDrawElements(GL_TRIANGLES, self.index_count, GL_UNSIGNED_INT, None)
            glBindVertexArray(0)

        for amodel in self.appended_models:
            amodel.draw(view, projection, model_matrix, amodel.offset)
        for hand, weapon_model in self.weapon_models.items():
            offset = self._weapon_attachment(weapon_model, hand)
            weapon_model.draw(view, projection, model_matrix, offset)

        glUseProgram(self.shader.program)

    @staticmethod
    def _weapon_attachment(weapon_model, hand):
        side = 1.0 if hand == 'right' else -1.0
        if getattr(weapon_model, 'name', '') == 'bazuka':
            return numpy.array([side * 0.33, 1.18, 0.30], dtype=numpy.float32)
        return numpy.array([side * 0.42, 0.92, 0.30], dtype=numpy.float32)
