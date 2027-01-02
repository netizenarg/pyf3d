"""Rocky waterfall landmark.

The area is built from two models:

* ``RockFormation`` - a mossy cliff with a central notch, built from many
  organically noisy boulders and a back wall.
* ``Waterfall``     - an animated, scrolling vertical water sheet that hangs in
  the notch and falls into a plunge pool.

The manager reserves the chunk that contains the player's origin for a home
waterfall, so a landmark is always nearby, and sprinkles rare extra areas into
the rest of the world.
"""

import math
import random

import numpy
from OpenGL.GL import *

from camera import get_height
from jungle_mesh import MeshBuilder, build_transform_matrix
from shaders.shader import Shader
from shaders.rock_formation_shdr import (
    ROCK_FORMATION_VERTEX_SHADER_SRC,
    ROCK_FORMATION_FRAGMENT_SHADER_SRC,
)
from shaders.waterfall_shdr import (
    WATERFALL_VERTEX_SHADER_SRC,
    WATERFALL_FRAGMENT_SHADER_SRC,
)
from shaders.water_shdr import WATER_VERTEX_SHADER_SRC, WATER_FRAGMENT_SHADER_SRC
from water import WaterBody

# Local-space layout of the landmark.
FORMATIONS_INFO = {
    "footprint": 3.25,
    "pool_offset_z": 2.55,
    "sheet_offset_z": 0.45,
    "sheet_top": 4.88,
    "sheet_half_width": 0.72,
}


def _build_rock_formation():
    builder = MeshBuilder()
    rock_low = (0.12, 0.13, 0.12, 1.0)
    rock_high = (0.36, 0.37, 0.33, 1.0)
    mid_low = (0.15, 0.16, 0.14, 1.0)
    mid_high = (0.33, 0.34, 0.30, 1.0)
    moss_low = (0.05, 0.19, 0.05, 1.0)
    moss_high = (0.17, 0.38, 0.10, 1.0)

    # Two flanking cliff faces, leaving a central notch for the waterfall.
    flank_specs = [
        (2.05, 0.50, -0.05, 1.15, 0.60, 1.05),
        (2.45, 1.40, 0.20, 1.05, 0.85, 0.98),
        (1.75, 2.20, -0.50, 0.95, 0.92, 0.88),
        (2.15, 3.15, -0.10, 1.00, 0.95, 0.92),
        (1.45, 4.05, -0.45, 0.85, 0.85, 0.80),
        (1.60, 4.95, -0.35, 0.88, 0.78, 0.82),
    ]
    for sign in (-1.0, 1.0):
        for x, y, z, rx, ry, rz in flank_specs:
            builder.add_ellipsoid(
                (sign * x, y, z + (0.10 if sign > 0 else -0.06)),
                (rx, ry, rz), rock_low, color_top=rock_high,
                stacks=8, slices=10, noise=0.17, color_variation=0.10,
                flatten_bottom=0.0,
            )

    # A broad back wall behind the falling water.
    builder.add_ellipsoid(
        (0.0, 2.65, -1.30), (1.95, 1.85, 0.78), mid_low,
        color_top=mid_high, stacks=8, slices=11, noise=0.14,
        color_variation=0.08, flatten_bottom=0.0,
    )
    # Top bridge / lip that the waterfall pours over.
    builder.add_ellipsoid(
        (0.0, 5.55, -0.55), (2.25, 0.62, 0.95), rock_low,
        color_top=rock_high, stacks=8, slices=12, noise=0.14,
        color_variation=0.10, flatten_bottom=0.0,
    )
    builder.add_ellipsoid(
        (0.0, 5.02, -0.18), (1.05, 0.30, 0.58), mid_low,
        color_top=mid_high, stacks=6, slices=10, noise=0.16,
        color_variation=0.08,
    )

    # Boulders that frame the plunge pool.
    for sign in (-1.0, 1.0):
        builder.add_ellipsoid(
            (sign * 2.50, 0.36, 1.30), (0.86, 0.46, 0.76), mid_low,
            color_top=mid_high, stacks=7, slices=9, noise=0.18,
            color_variation=0.10, flatten_bottom=0.0,
        )
        builder.add_ellipsoid(
            (sign * 1.35, 0.22, 1.42), (0.44, 0.28, 0.40), rock_low,
            color_top=rock_high, stacks=6, slices=8, noise=0.18,
            color_variation=0.10, flatten_bottom=0.0,
        )

    # Mossy caps on ledges.
    moss_caps = [
        ((0.0, 6.12, -0.55), (1.95, 0.115, 0.78)),
        ((1.55, 3.98, -0.05), (0.62, 0.10, 0.55)),
        ((-1.55, 3.98, 0.00), (0.62, 0.10, 0.55)),
        ((2.20, 2.28, 0.10), (0.52, 0.09, 0.44)),
        ((-2.20, 2.28, 0.04), (0.52, 0.09, 0.44)),
        ((2.50, 0.83, 1.30), (0.60, 0.10, 0.52)),
        ((-2.50, 0.83, 1.30), (0.60, 0.10, 0.52)),
    ]
    for center, radii in moss_caps:
        builder.add_ellipsoid(
            center, radii, moss_low, color_top=moss_high,
            stacks=5, slices=9, noise=0.14, color_variation=0.12,
        )

    # Small ferns / bushes growing from the top.
    rng = random.Random(1234)
    for _ in range(18):
        angle = rng.uniform(0.0, 2.0 * math.pi)
        radius = rng.uniform(0.15, 1.65)
        x = math.cos(angle) * radius
        z = -0.55 + math.sin(angle) * radius * 0.40
        if abs(x) < 0.25:
            continue
        builder.add_blade(
            (x, 6.12, z), height=rng.uniform(0.25, 0.50),
            width=rng.uniform(0.10, 0.18),
            bend=(math.cos(angle) * 0.28, 0.0, math.sin(angle) * 0.22),
            color_base=(0.06, 0.24, 0.06, 1.0),
            color_tip=(0.24, 0.48, 0.14, 1.0),
            segments=3, sway_base=0.0, sway_tip=0.15,
        )
    return builder


def _build_waterfall():
    builder = MeshBuilder()
    columns = 12
    rows = 16
    half_width = FORMATIONS_INFO["sheet_half_width"]
    row_start = builder.vertex_count
    for i in range(rows + 1):
        v = i / rows
        y = v
        # A gentle forward bow near the bottom and a slight ripple.
        z = 0.07 * (1.0 - v)
        for j in range(columns + 1):
            u = j / columns
            x = -half_width + 2.0 * half_width * u
            # Small horizontal ripple so the sheet is not a flat billboard.
            x += math.sin(v * 11.0 + u * 5.0) * 0.012
            color = (
                0.78 + 0.10 * math.sin(u * 8.0 + v * 5.0),
                0.91 + 0.05 * math.sin(u * 7.0 + v * 4.0),
                0.98,
                1.0,
            )
            builder.add_vertex((x, y, z), (0.0, 0.0, 1.0), color, (u, v), 1.0)
    for i in range(rows):
        for j in range(columns):
            a = row_start + i * (columns + 1) + j
            b = a + 1
            c = a + columns + 1
            d = c + 1
            builder.indices.extend((a, c, b, b, c, d))
    return builder


class RockFormationGeometry:
    _instance = None
    _vao = None
    _vertex_count = 0

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if RockFormationGeometry._vao is not None:
            return
        builder = _build_rock_formation()
        RockFormationGeometry._vao, RockFormationGeometry._vertex_count = builder.upload()

    @classmethod
    def get_vao(cls):
        return cls._vao

    @classmethod
    def get_vertex_count(cls):
        return cls._vertex_count


class WaterfallGeometry:
    _instance = None
    _vao = None
    _vertex_count = 0

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if WaterfallGeometry._vao is not None:
            return
        builder = _build_waterfall()
        WaterfallGeometry._vao, WaterfallGeometry._vertex_count = builder.upload()

    @classmethod
    def get_vao(cls):
        return cls._vao

    @classmethod
    def get_vertex_count(cls):
        return cls._vertex_count


class RockFormation:
    def __init__(self, base_x, base_z, rotation_y=0.0, scale=1.0):
        self.base_x = float(base_x)
        self.base_z = float(base_z)
        self.rotation_y = float(rotation_y)
        self.scale = float(scale)
        self.base_y = get_height(self.base_x, self.base_z)
        self.geometry = RockFormationGeometry.get_instance()
        self.model = build_transform_matrix(
            self.base_x, self.base_y, self.base_z, self.rotation_y, self.scale)

    def draw_bound(self, shader):
        shader.set_mat4("uModel", self.model)
        glBindVertexArray(self.geometry.get_vao())
        glDrawElements(GL_TRIANGLES, self.geometry.get_vertex_count(),
                       GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


class Waterfall:
    def __init__(self, base_x, base_z, base_y, rotation_y=0.0, scale=1.0,
                 height=4.5):
        self.base_x = float(base_x)
        self.base_z = float(base_z)
        self.base_y = float(base_y)
        self.rotation_y = float(rotation_y)
        self.scale = float(scale)
        self.height = max(0.5, float(height))
        self.geometry = WaterfallGeometry.get_instance()
        self.model = build_transform_matrix(
            self.base_x, self.base_y, self.base_z, self.rotation_y, self.scale,
            scale_x=self.scale, scale_y=self.height, scale_z=self.scale)

    def draw_bound(self, shader):
        shader.set_mat4("uModel", self.model)
        glBindVertexArray(self.geometry.get_vao())
        glDrawElements(GL_TRIANGLES, self.geometry.get_vertex_count(),
                       GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


class WaterfallArea:
    """Formation + waterfall sheet + plunge pool."""

    def __init__(self, base_x, base_z, rotation_y=0.0, scale=1.0):
        info = FORMATIONS_INFO
        self.base_x = float(base_x)
        self.base_z = float(base_z)
        self.rotation_y = float(rotation_y)
        self.scale = float(scale)
        self.formation = RockFormation(base_x, base_z, rotation_y, scale)

        rad = math.radians(rotation_y)
        c, s = math.cos(rad), math.sin(rad)

        def world_offset(local_x, local_z):
            return (base_x + c * local_x + s * local_z,
                    base_z - s * local_x + c * local_z)

        pool_x, pool_z = world_offset(0.0, info["pool_offset_z"] * scale)
        self.pool = WaterBody(
            pool_x, pool_z, rotation_y=rotation_y, scale=scale * 0.90,
            variant="lagoon",
        )
        sheet_x, sheet_z = world_offset(0.0, info["sheet_offset_z"] * scale)
        sheet_bottom = self.pool.base_y + 0.02
        sheet_top = self.formation.base_y + info["sheet_top"] * scale
        self.waterfall = Waterfall(
            sheet_x, sheet_z, sheet_bottom, rotation_y, scale,
            height=max(0.8, sheet_top - sheet_bottom),
        )
        self.radius = (info["footprint"] + 1.15) * scale


class WaterfallManager:
    def __init__(self, chunk_manager, origin=(0.0, 0.0),
                 extra_probability=0.035,
                 fog_color=(0.1, 0.2, 0.3), fog_start=1e9, fog_end=2e9):
        self.chunk_manager = chunk_manager
        self.rock_shader = Shader(
            ROCK_FORMATION_VERTEX_SHADER_SRC, ROCK_FORMATION_FRAGMENT_SHADER_SRC)
        self.water_shader = Shader(
            WATER_VERTEX_SHADER_SRC, WATER_FRAGMENT_SHADER_SRC)
        self.waterfall_shader = Shader(
            WATERFALL_VERTEX_SHADER_SRC, WATERFALL_FRAGMENT_SHADER_SRC)
        self.areas = {}
        self.loaded_chunks = set()
        self.time = 0.0
        self.extra_probability = float(extra_probability)
        self.origin = (float(origin[0]), float(origin[1]))
        self.fog_color = numpy.array(fog_color, dtype=numpy.float32)
        self.fog_start = float(fog_start)
        self.fog_end = float(fog_end)
        self.avoid_managers = ()
        self.home_chunk = self._chunk_for_point(*self.origin)
        self.exclude_chunks = {self.home_chunk}

    def _chunk_for_point(self, x, z):
        phys_size = max(
            1e-6,
            (self.chunk_manager.chunk_size - 1) * self.chunk_manager.spacing)
        return (int(math.floor(x / phys_size)), int(math.floor(z / phys_size)))

    def _blocked_by_others(self, x, z, radius):
        for manager in getattr(self, 'avoid_managers', ()) or ():
            checker = getattr(manager, 'overlaps_circle', None)
            if callable(checker) and checker(x, z, radius):
                return True
        return False

    def _find_spot(self, chunk_key, home):
        cx, cz = chunk_key
        chunk_size = self.chunk_manager.chunk_size
        spacing = self.chunk_manager.spacing
        phys_size = (chunk_size - 1) * spacing
        origin_x = cx * phys_size
        origin_z = cz * phys_size
        rng = random.Random(
            (cx * 73856093) ^ (cz * 19349663) ^ 0x2545F491)
        scale = rng.uniform(0.86, 1.10)
        margin = min(4.65 * scale, max(1.0, phys_size * 0.5 - 0.25))
        if phys_size <= margin * 2.0 + 0.1:
            return None
        low_x, high_x = origin_x + margin, origin_x + phys_size - margin
        low_z, high_z = origin_z + margin, origin_z + phys_size - margin
        mid_x = (low_x + high_x) * 0.5
        mid_z = (low_z + high_z) * 0.5
        if home:
            candidates = [
                (mid_x, mid_z),
                (low_x, low_z), (high_x, low_z),
                (low_x, high_z), (high_x, high_z),
                (mid_x, low_z), (mid_x, high_z),
                (low_x, mid_z), (high_x, mid_z),
                (low_x + (high_x - low_x) * 0.25, low_z + (high_z - low_z) * 0.75),
                (low_x + (high_x - low_x) * 0.75, low_z + (high_z - low_z) * 0.25),
            ]
            origin_x0, origin_z0 = self.origin
            candidates.sort(
                key=lambda p: abs(math.hypot(p[0] - origin_x0, p[1] - origin_z0) - 6.7))
            for x, z in candidates:
                # The home chunk is reserved for the landmark; do not let
                # other features reject it.
                return x, z, scale
            return None
        for _ in range(14):
            x = rng.uniform(low_x, high_x)
            z = rng.uniform(low_z, high_z)
            if self._blocked_by_others(x, z, 4.3 * scale):
                continue
            return x, z, scale
        return None

    def _generate_for_chunk(self, chunk_key):
        rng = random.Random(
            (chunk_key[0] * 73856093) ^ (chunk_key[1] * 19349663) ^ 0x2545F491)
        home = chunk_key == self.home_chunk
        if not home and rng.random() > self.extra_probability:
            return []
        spot = self._find_spot(chunk_key, home)
        if spot is None:
            return []
        x, z, scale = spot
        rotation = rng.uniform(0.0, 360.0)
        return [WaterfallArea(x, z, rotation, scale)]

    def update(self, dt=0.0):
        self.time = getattr(self, 'time', 0.0) + max(0.0, float(dt or 0.0))
        current_chunks = set(self.chunk_manager.chunks.keys())
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.areas.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                self.areas[chunk_key] = self._generate_for_chunk(chunk_key)
                self.loaded_chunks.add(chunk_key)

    def overlaps_circle(self, x, z, radius):
        for areas in self.areas.values():
            for area in areas:
                margin = area.radius + radius
                dx = x - area.base_x
                dz = z - area.base_z
                if dx * dx + dz * dz < margin * margin:
                    return True
        return False

    def _set_common(self, shader, view, projection, light_dir=None,
                    light_intensity=None, camera_pos=None):
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        if light_dir is not None:
            shader.set_vec3("uLightDir", light_dir)
        if light_intensity is not None:
            shader.set_float("uLightIntensity", light_intensity)
        if camera_pos is None:
            camera_pos = (0.0, 0.0, 0.0)
        shader.set_vec3("uCameraPos", camera_pos)
        shader.set_vec3("uFogColor", getattr(self, 'fog_color', (0.1, 0.2, 0.3)))
        shader.set_float("uFogStart", getattr(self, 'fog_start', 1e9))
        shader.set_float("uFogEnd", getattr(self, 'fog_end', 2e9))
        return shader

    def draw(self, view, projection, light_dir, light_intensity, camera_pos=None):
        all_areas = [area for areas in self.areas.values() for area in areas]
        if not all_areas:
            return
        blend_was_on = glIsEnabled(GL_BLEND)
        cull_was_on = glIsEnabled(GL_CULL_FACE)
        depth_mask_was_on = glGetBooleanv(GL_DEPTH_WRITEMASK)

        # Opaque rock formations.
        glDepthMask(GL_TRUE)
        glDisable(GL_BLEND)
        rock_shader = self._set_common(
            self.rock_shader, view, projection, light_dir, light_intensity,
            camera_pos)
        for area in all_areas:
            area.formation.draw_bound(rock_shader)

        # Transparent plunge pools and waterfall sheets.
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        glDisable(GL_CULL_FACE)
        water_shader = self._set_common(
            self.water_shader, view, projection, light_dir, light_intensity,
            camera_pos)
        water_shader.set_float("uTime", getattr(self, 'time', 0.0))
        water_shader.set_float("uWaveHeight", 1.0)
        for area in all_areas:
            area.pool.draw_bound(water_shader)

        fall_shader = self._set_common(
            self.waterfall_shader, view, projection, camera_pos=camera_pos)
        fall_shader.set_float("uTime", getattr(self, 'time', 0.0))
        for area in all_areas:
            area.waterfall.draw_bound(fall_shader)

        glDepthMask(bool(depth_mask_was_on))
        if cull_was_on:
            glEnable(GL_CULL_FACE)
        if not blend_was_on:
            glDisable(GL_BLEND)

    def shutdown(self):
        self.areas.clear()
        self.loaded_chunks.clear()


RockyAreaManager = WaterfallManager
RockyArea = WaterfallArea
