"""Three spring / water-source models.

* ``rock_spring``   - a bubbling spring cupped by mossy boulders
* ``bamboo_spring`` - a bamboo spout pouring into a small basin
* ``geyser``        - a rocky vent with an animated surging water column
"""

import math
import random

import numpy
from OpenGL.GL import *

from camera import get_height
from jungle_mesh import MeshBuilder, build_transform_matrix
from shaders.shader import Shader
from shaders.spring_shdr import SPRING_VERTEX_SHADER_SRC, SPRING_FRAGMENT_SHADER_SRC

SPRING_VARIANTS = ("rock_spring", "bamboo_spring", "geyser")

SPRING_INFO = {
    "rock_spring": {"footprint": 1.10, "height": 0.85},
    "bamboo_spring": {"footprint": 1.10, "height": 2.05},
    "geyser": {"footprint": 1.00, "height": 2.00},
}


def _spring_colors():
    rock_low = (0.17, 0.18, 0.17, 1.0)
    rock_high = (0.37, 0.38, 0.33, 1.0)
    moss_low = (0.06, 0.22, 0.06, 1.0)
    moss_high = (0.20, 0.42, 0.12, 1.0)
    water_deep = (0.05, 0.34, 0.42, 1.0)
    water_shallow = (0.26, 0.62, 0.64, 1.0)
    water_foam = (0.82, 0.96, 1.0, 1.0)
    return (rock_low, rock_high, moss_low, moss_high,
            water_deep, water_shallow, water_foam)


def _add_boulder_ring(builder, count, radius, y, seed, scale=1.0,
                      mossy=True):
    rock_low, rock_high, moss_low, moss_high, _, _, _ = _spring_colors()
    rng = random.Random(seed)
    for index in range(count):
        angle = 2.0 * math.pi * index / count + rng.uniform(-0.2, 0.2)
        r = radius * rng.uniform(0.82, 1.15)
        size = rng.uniform(0.20, 0.32) * scale
        center = (math.cos(angle) * r, y * rng.uniform(0.7, 1.15),
                  math.sin(angle) * r)
        builder.add_ellipsoid(
            center, (size, size * rng.uniform(0.65, 0.9), size * rng.uniform(0.85, 1.1)),
            rock_low, color_top=rock_high, stacks=7, slices=9,
            noise=0.18, color_variation=0.12, flatten_bottom=0.0,
        )
        if mossy and rng.random() < 0.55:
            builder.add_ellipsoid(
                (center[0], center[1] + size * 0.68, center[2]),
                (size * 0.62, size * 0.16, size * 0.58),
                moss_low, color_top=moss_high, stacks=5, slices=8,
                noise=0.14, color_variation=0.12,
            )


def _build_rock_spring():
    builder = MeshBuilder()
    _, _, _, _, water_deep, water_shallow, water_foam = _spring_colors()
    _add_boulder_ring(builder, 8, 0.72, 0.20, seed=101)

    shape = lambda a: 1.0 + 0.10 * math.sin(3.0 * a) + 0.05 * math.sin(5.0 * a + 0.7)
    builder.add_skirt(0.0, 0.0, 0.66, 0.66, 0.085, -0.30,
                      (0.16, 0.12, 0.07, 1.0), (0.06, 0.05, 0.035, 1.0),
                      segments=28, shape=shape)
    builder.add_disc(0.0, 0.0, 0.62, 0.62, 0.10, water_deep, water_shallow,
                     radial_segments=28, rings=6, sway_center=1.0,
                     sway_edge=0.30, shape=shape)
    # Central upwelling fountain.
    builder.add_tube(
        [(0.0, 0.08, 0.0), (0.0, 0.30, 0.0), (0.0, 0.52, 0.0), (0.0, 0.68, 0.0)],
        [0.19, 0.13, 0.075, 0.028],
        [water_deep, water_shallow, water_foam, water_foam],
        segments=10, sway=[0.75, 0.95, 1.0, 1.0], cap_start=False,
        uv_repeat=2.0,
    )
    builder.add_ellipsoid(
        (0.0, 0.73, 0.0), (0.09, 0.10, 0.09), water_foam,
        color_top=(1.0, 1.0, 1.0, 1.0), stacks=4, slices=7, sway=1.0,
    )
    return builder


def _add_bamboo_stalk(builder, base, height, lean_x, lean_z, radius=0.062,
                      seed=0):
    rng = random.Random(seed)
    light = (0.55, 0.63, 0.24, 1.0)
    mid = (0.38, 0.52, 0.18, 1.0)
    dark = (0.26, 0.38, 0.13, 1.0)
    node_colors = (light, mid, dark)
    segments = 6
    points, radii, colors = [], [], []
    for i in range(segments + 1):
        t = i / segments
        points.append((base[0] + lean_x * t * t, base[1] + height * t,
                       base[2] + lean_z * t * t))
        radii.append(radius * (1.0 - 0.30 * t))
        colors.append(node_colors[i % len(node_colors)])
    builder.add_tube(points, radii, colors, segments=8, uv_repeat=3.0)
    # Raised nodes.
    node_count = max(2, int(height / 0.38))
    for k in range(1, node_count + 1):
        t = k / (node_count + 1)
        cx = base[0] + lean_x * t * t
        cy = base[1] + height * t
        cz = base[2] + lean_z * t * t
        r = radius * (1.0 - 0.30 * t) * 1.32
        builder.add_tube(
            [(cx, cy - 0.022, cz), (cx, cy + 0.022, cz)],
            [r, r], [light, light],
            segments=8, cap_start=False, cap_end=False,
        )
    return (points[-1], colors)


def _build_bamboo_spring():
    builder = MeshBuilder()
    _, _, _, _, water_deep, water_shallow, water_foam = _spring_colors()
    _add_boulder_ring(builder, 5, 0.66, 0.15, seed=211, scale=0.78)

    shape = lambda a: 1.0 + 0.09 * math.sin(2.0 * a + 0.3) + 0.05 * math.sin(4.0 * a)
    builder.add_disc(0.0, 0.0, 0.58, 0.58, 0.09, water_deep, water_shallow,
                     radial_segments=26, rings=5, sway_center=0.9,
                     sway_edge=0.25, shape=shape)
    builder.add_skirt(0.0, 0.0, 0.61, 0.61, 0.08, -0.28,
                      (0.17, 0.13, 0.08, 1.0), (0.06, 0.05, 0.035, 1.0),
                      segments=26, shape=shape)

    tops = []
    stalks = [
        ((-0.48, 0.0, -0.34), 1.55, -0.16, 0.10),
        ((-0.18, 0.0, -0.58), 1.95, 0.08, 0.05),
        ((0.30, 0.0, -0.48), 1.42, 0.12, 0.14),
        ((0.52, 0.0, -0.16), 1.68, 0.18, -0.08),
    ]
    for index, (base, height, lx, lz) in enumerate(stalks):
        top, _ = _add_bamboo_stalk(builder, base, height, lx, lz,
                                   radius=0.060 + 0.008 * (index % 2),
                                   seed=300 + index)
        tops.append(top)

    # A carved spout reaching out over the basin.
    spout_base = (0.30, 1.18, -0.48)
    spout_tip = (0.06, 1.02, -0.02)
    builder.add_tube(
        [spout_base, ((spout_base[0] + spout_tip[0]) * 0.5,
                      1.13, (spout_base[2] + spout_tip[2]) * 0.5), spout_tip],
        [0.072, 0.066, 0.056],
        [(0.40, 0.53, 0.19, 1.0), (0.55, 0.63, 0.24, 1.0),
         (0.42, 0.54, 0.20, 1.0)],
        segments=8, uv_repeat=2.0,
    )
    # Falling stream from spout to basin: aSway > 0.15 triggers flow shading.
    builder.add_tube(
        [spout_tip, (spout_tip[0], 0.70, spout_tip[2]),
         (spout_tip[0], 0.42, spout_tip[2]), (spout_tip[0], 0.12, spout_tip[2])],
        [0.048, 0.040, 0.036, 0.045],
        [water_foam, water_shallow, water_shallow, water_foam],
        segments=8, sway=[1.0, 1.0, 1.0, 1.0],
        cap_start=False, cap_end=False, uv_repeat=3.0,
    )
    builder.add_ellipsoid(
        (spout_tip[0], 0.14, spout_tip[2]), (0.16, 0.07, 0.16),
        water_shallow, color_top=water_foam, stacks=5, slices=9, sway=1.0,
    )

    # A few bamboo leaves.
    leaf_base = (0.0, 0.19, 0.05, 1.0)
    leaf_tip = (0.0, 0.42, 0.13, 1.0)
    for index, top in enumerate(tops[:3]):
        angle = index * 1.7 + 0.4
        builder.add_blade(
            (top[0], top[1] - 0.08, top[2]),
            height=0.20, width=0.16,
            bend=(math.cos(angle) * 0.42, 0.0, math.sin(angle) * 0.42),
            color_base=leaf_base, color_tip=leaf_tip,
            segments=4, sway_base=0.0, sway_tip=0.12,
        )
    return builder


def _build_geyser():
    builder = MeshBuilder()
    rock_low, rock_high, moss_low, moss_high, water_deep, water_shallow, water_foam = _spring_colors()
    _add_boulder_ring(builder, 7, 0.58, 0.19, seed=407, scale=1.0)

    # Dark rocky vent.
    builder.add_ellipsoid(
        (0.0, 0.20, 0.0), (0.42, 0.18, 0.42), (0.11, 0.10, 0.09, 1.0),
        color_top=(0.24, 0.22, 0.19, 1.0), stacks=6, slices=10,
        noise=0.12, color_variation=0.08, flatten_bottom=0.0,
    )
    builder.add_disc(0.0, 0.0, 0.19, 0.19, 0.33,
                     (0.015, 0.035, 0.045, 1.0),
                     (0.05, 0.10, 0.11, 1.0),
                     radial_segments=20, rings=3, sway_center=1.0,
                     sway_edge=1.0)
    # Main surging water column.
    builder.add_tube(
        [(0.0, 0.32, 0.0), (0.0, 0.80, 0.0), (0.0, 1.25, 0.0),
         (0.0, 1.62, 0.0), (0.0, 1.86, 0.0)],
        [0.14, 0.12, 0.095, 0.065, 0.022],
        [water_deep, water_shallow, water_shallow, water_foam, water_foam],
        segments=12, sway=[0.80, 1.0, 1.0, 1.0, 1.0],
        cap_start=False, uv_repeat=3.5,
    )
    # A wider, lighter spray sheath around the lower column.
    builder.add_tube(
        [(0.0, 0.34, 0.0), (0.0, 0.58, 0.0), (0.0, 0.78, 0.0)],
        [0.30, 0.22, 0.10],
        [(0.55, 0.78, 0.83, 1.0), (0.68, 0.86, 0.90, 1.0),
         (0.78, 0.92, 0.96, 1.0)],
        segments=12, sway=[0.9, 1.0, 1.0],
        cap_start=False, cap_end=False, uv_repeat=2.0,
    )
    builder.add_ellipsoid(
        (0.0, 1.90, 0.0), (0.12, 0.12, 0.12), water_foam,
        color_top=(1.0, 1.0, 1.0, 1.0), stacks=4, slices=8, sway=1.0,
    )
    # Small moss cap on one boulder for a jungle touch.
    builder.add_ellipsoid(
        (0.50, 0.44, 0.16), (0.18, 0.06, 0.16), moss_low,
        color_top=moss_high, stacks=5, slices=8, noise=0.12,
        color_variation=0.12,
    )
    return builder


_SPRING_BUILDERS = {
    "rock_spring": _build_rock_spring,
    "bamboo_spring": _build_bamboo_spring,
    "geyser": _build_geyser,
}


class SpringGeometry:
    _instance = None
    _variants = {}

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if SpringGeometry._variants:
            return
        for variant in SPRING_VARIANTS:
            builder = _SPRING_BUILDERS[variant]()
            vao, count = builder.upload()
            info = dict(SPRING_INFO[variant])
            info.update(vao=vao, vertex_count=count)
            SpringGeometry._variants[variant] = info

    @classmethod
    def get(cls, variant):
        cls.get_instance()
        if variant not in cls._variants:
            variant = SPRING_VARIANTS[0]
        return cls._variants[variant]


class Spring:
    def __init__(self, base_x, base_z, rotation_y=None, scale=1.0,
                 variant="rock_spring"):
        if variant not in SPRING_VARIANTS:
            variant = SPRING_VARIANTS[0]
        self.base_x = float(base_x)
        self.base_z = float(base_z)
        self.variant = variant
        self.rotation_y = rotation_y if rotation_y is not None else random.uniform(0, 360)
        self.scale = float(scale)
        self.info = SPRING_INFO[variant]
        self.geometry = SpringGeometry.get(variant)
        self.base_y = get_height(self.base_x, self.base_z)
        self.visible = self.base_y >= -4.0
        self.footprint = self.info["footprint"] * self.scale
        self.model = build_transform_matrix(
            self.base_x, self.base_y, self.base_z, self.rotation_y, self.scale)

    def draw_bound(self, shader):
        if not self.visible:
            return
        shader.set_mat4("uModel", self.model)
        glBindVertexArray(self.geometry["vao"])
        glDrawElements(GL_TRIANGLES, self.geometry["vertex_count"],
                       GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


class RockSpring(Spring):
    def __init__(self, base_x, base_z, **kwargs):
        kwargs["variant"] = "rock_spring"
        super().__init__(base_x, base_z, **kwargs)


class BambooSpring(Spring):
    def __init__(self, base_x, base_z, **kwargs):
        kwargs["variant"] = "bamboo_spring"
        super().__init__(base_x, base_z, **kwargs)


class Geyser(Spring):
    def __init__(self, base_x, base_z, **kwargs):
        kwargs["variant"] = "geyser"
        super().__init__(base_x, base_z, **kwargs)


class SpringManager:
    def __init__(self, chunk_manager, probability=0.38,
                 fog_color=(0.1, 0.2, 0.3), fog_start=1e9, fog_end=2e9):
        self.chunk_manager = chunk_manager
        self.shader = Shader(SPRING_VERTEX_SHADER_SRC, SPRING_FRAGMENT_SHADER_SRC)
        self.springs = {}
        self.loaded_chunks = set()
        self.time = 0.0
        self.probability = float(probability)
        self.fog_color = numpy.array(fog_color, dtype=numpy.float32)
        self.fog_start = float(fog_start)
        self.fog_end = float(fog_end)
        self.wall_manager = None
        self.avoid_managers = ()
        self.exclude_chunks = set()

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
        if chunk_key in getattr(self, 'exclude_chunks', ()):
            return []
        rng = random.Random(
            (cx * 73856093) ^ (cz * 19349663) ^ 0x68E31DA4)
        if rng.random() > self.probability:
            return []
        # Rows cycle through rock / bamboo / geyser springs.
        variant = SPRING_VARIANTS[cz % len(SPRING_VARIANTS)]
        chunk_size = self.chunk_manager.chunk_size
        spacing = self.chunk_manager.spacing
        phys_size = (chunk_size - 1) * spacing
        origin_x = cx * phys_size
        origin_z = cz * phys_size
        scale = rng.uniform(0.85, 1.20)
        radius = SPRING_INFO[variant]["footprint"] * scale + 0.3
        if phys_size <= radius * 2.0:
            return []
        x = origin_x + rng.uniform(radius, phys_size - radius)
        z = origin_z + rng.uniform(radius, phys_size - radius)
        rotation = rng.uniform(0.0, 360.0)
        if self._blocked(x, z, radius):
            return []
        return [Spring(x, z, rotation_y=rotation, scale=scale, variant=variant)]

    def update(self, dt=0.0):
        self.time = getattr(self, 'time', 0.0) + max(0.0, float(dt or 0.0))
        current_chunks = set(self.chunk_manager.chunks.keys())
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.springs.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                self.springs[chunk_key] = self._generate_for_chunk(chunk_key)
                self.loaded_chunks.add(chunk_key)

    def overlaps_circle(self, x, z, radius):
        for springs in self.springs.values():
            for spring in springs:
                margin = spring.footprint + radius
                dx = x - spring.base_x
                dz = z - spring.base_z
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
        for springs in self.springs.values():
            for spring in springs:
                spring.draw_bound(shader)

    def shutdown(self):
        self.springs.clear()
        self.loaded_chunks.clear()
