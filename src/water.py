"""Small animated jungle water bodies.

Three variants are generated procedurally:

* ``pond``   - a round still pool
* ``lagoon`` - an elongated tropical lagoon
* ``pool``   - a compact spring-fed pool

Surfaces are transparent, wave-animated discs with a rigid muddy bank skirt;
everything is shaded by ``water_shdr.py``.
"""

import math
import random

import numpy
from OpenGL.GL import *

from camera import get_height
from jungle_mesh import MeshBuilder, build_transform_matrix
from shaders.shader import Shader
from shaders.water_shdr import WATER_VERTEX_SHADER_SRC, WATER_FRAGMENT_SHADER_SRC

WATER_BODY_VARIANTS = ("pond", "lagoon", "pool")

WATER_BODY_INFO = {
    "pond": {
        "radius_x": 2.05, "radius_z": 1.85,
        "deep": (0.025, 0.20, 0.23, 0.92),
        "shallow": (0.14, 0.40, 0.33, 0.58),
        "shape": lambda a: 1.0 + 0.09 * math.sin(3.0 * a + 0.4)
        + 0.05 * math.sin(5.0 * a - 1.1),
    },
    "lagoon": {
        "radius_x": 3.15, "radius_z": 1.75,
        "deep": (0.015, 0.17, 0.28, 0.94),
        "shallow": (0.08, 0.43, 0.44, 0.56),
        "shape": lambda a: 1.0 + 0.08 * math.sin(2.0 * a + 0.7)
        + 0.05 * math.sin(5.0 * a + 2.0),
    },
    "pool": {
        "radius_x": 1.55, "radius_z": 1.35,
        "deep": (0.035, 0.24, 0.20, 0.92),
        "shallow": (0.19, 0.47, 0.31, 0.60),
        "shape": lambda a: 1.0 + 0.16 * math.sin(2.0 * a + 0.5)
        + 0.07 * math.sin(4.0 * a - 0.6),
    },
}


class WaterGeometry:
    _instance = None
    _variants = {}

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self):
        if WaterGeometry._variants:
            return
        for variant in WATER_BODY_VARIANTS:
            WaterGeometry._variants[variant] = self._build(variant)

    def _build(self, variant):
        info = WATER_BODY_INFO[variant]
        builder = MeshBuilder()
        rx, rz = info["radius_x"], info["radius_z"]
        shape = info["shape"]
        # Basin bank / muddy skirt.
        builder.add_skirt(
            0.0, 0.0, rx * 1.02, rz * 1.02, -0.015, -0.85,
            (0.19, 0.15, 0.09, 1.0), (0.07, 0.06, 0.04, 1.0),
            segments=40, shape=shape,
        )
        # Water surface.
        builder.add_disc(
            0.0, 0.0, rx, rz, 0.0,
            info["deep"], info["shallow"],
            radial_segments=40, rings=8,
            sway_center=1.0, sway_edge=0.30, shape=shape,
        )
        vao, count = builder.upload()
        return {
            "vao": vao, "vertex_count": count,
            "radius_x": rx, "radius_z": rz, "shape": shape,
        }

    @classmethod
    def get(cls, variant):
        cls.get_instance()
        if variant not in cls._variants:
            variant = WATER_BODY_VARIANTS[0]
        return cls._variants[variant]


class WaterBody:
    """A single water body instance placed on the terrain."""

    def __init__(self, base_x, base_z, rotation_y=None, scale=1.0,
                 variant="pond"):
        if variant not in WATER_BODY_VARIANTS:
            variant = WATER_BODY_VARIANTS[0]
        self.base_x = float(base_x)
        self.base_z = float(base_z)
        self.variant = variant
        self.rotation_y = rotation_y if rotation_y is not None else random.uniform(0, 360)
        self.scale = float(scale)
        self.info = WATER_BODY_INFO[variant]
        self.geometry = WaterGeometry.get(variant)
        rx, rz = self.info["radius_x"], self.info["radius_z"]
        # Sit just above the highest terrain sample under the pool so terrain
        # never pokes through the middle; the bank skirt hides the difference
        # at the shore.
        heights = [get_height(self.base_x, self.base_z)]
        for ring_fraction in (0.55, 0.95):
            for k in range(8):
                angle = 2.0 * math.pi * k / 8.0
                heights.append(get_height(
                    self.base_x + rx * ring_fraction * math.cos(angle),
                    self.base_z + rz * ring_fraction * math.sin(angle)))
        self.base_y = max(heights) + 0.035
        self.visible = True
        self.radius = max(rx, rz) * self.scale
        self.model = build_transform_matrix(
            self.base_x, self.base_y, self.base_z, self.rotation_y, self.scale)

    def draw_bound(self, shader):
        shader.set_mat4("uModel", self.model)
        glBindVertexArray(self.geometry["vao"])
        glDrawElements(GL_TRIANGLES, self.geometry["vertex_count"],
                       GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


class Pond(WaterBody):
    def __init__(self, base_x, base_z, **kwargs):
        kwargs["variant"] = "pond"
        super().__init__(base_x, base_z, **kwargs)


class Lagoon(WaterBody):
    def __init__(self, base_x, base_z, **kwargs):
        kwargs["variant"] = "lagoon"
        super().__init__(base_x, base_z, **kwargs)


class Pool(WaterBody):
    def __init__(self, base_x, base_z, **kwargs):
        kwargs["variant"] = "pool"
        super().__init__(base_x, base_z, **kwargs)


class WaterManager:
    """Spawns one small water body in some chunks."""

    def __init__(self, chunk_manager, probability=0.48,
                 fog_color=(0.1, 0.2, 0.3), fog_start=1e9, fog_end=2e9):
        self.chunk_manager = chunk_manager
        self.shader = Shader(WATER_VERTEX_SHADER_SRC, WATER_FRAGMENT_SHADER_SRC)
        self.water_bodies = {}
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
            (cx * 73856093) ^ (cz * 19349663) ^ 0x1B873593)
        if rng.random() > self.probability:
            return []
        # Columns cycle through pond / lagoon / pool so a small explored area
        # shows all three body types.
        variant = WATER_BODY_VARIANTS[cx % len(WATER_BODY_VARIANTS)]
        info = WATER_BODY_INFO[variant]
        chunk_size = self.chunk_manager.chunk_size
        spacing = self.chunk_manager.spacing
        phys_size = (chunk_size - 1) * spacing
        origin_x = cx * phys_size
        origin_z = cz * phys_size
        scale = rng.uniform(0.82, 1.25)
        radius_x = info["radius_x"] * scale
        radius_z = info["radius_z"] * scale
        margin_x = radius_x * 1.20 + 0.3
        margin_z = radius_z * 1.20 + 0.3
        if phys_size <= margin_x * 2.0 or phys_size <= margin_z * 2.0:
            return []
        x = origin_x + rng.uniform(margin_x, phys_size - margin_x)
        z = origin_z + rng.uniform(margin_z, phys_size - margin_z)
        rotation = rng.uniform(0.0, 360.0)
        body = WaterBody(x, z, rotation_y=rotation, scale=scale,
                         variant=variant)
        if self._blocked(x, z, body.radius * 1.10):
            return []
        return [body]

    def update(self, dt=0.0):
        self.time = getattr(self, 'time', 0.0) + max(0.0, float(dt or 0.0))
        current_chunks = set(self.chunk_manager.chunks.keys())
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.water_bodies.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                self.water_bodies[chunk_key] = self._generate_for_chunk(chunk_key)
                self.loaded_chunks.add(chunk_key)

    def overlaps_circle(self, x, z, radius):
        for bodies in self.water_bodies.values():
            for body in bodies:
                margin = body.radius * 1.08 + radius
                dx = x - body.base_x
                dz = z - body.base_z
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
        shader.set_float("uWaveHeight", 1.0)
        if camera_pos is None:
            camera_pos = (0.0, 0.0, 0.0)
        shader.set_vec3("uCameraPos", camera_pos)
        shader.set_vec3("uFogColor", getattr(self, 'fog_color', (0.1, 0.2, 0.3)))
        shader.set_float("uFogStart", getattr(self, 'fog_start', 1e9))
        shader.set_float("uFogEnd", getattr(self, 'fog_end', 2e9))
        return shader

    def draw(self, view, projection, light_dir, light_intensity, camera_pos=None):
        blend_was_on = glIsEnabled(GL_BLEND)
        cull_was_on = glIsEnabled(GL_CULL_FACE)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glDepthMask(GL_FALSE)
        glDisable(GL_CULL_FACE)
        shader = self._bind_shader(view, projection, light_dir,
                                   light_intensity, camera_pos)
        for bodies in self.water_bodies.values():
            for body in bodies:
                body.draw_bound(shader)
        glDepthMask(GL_TRUE)
        if cull_was_on:
            glEnable(GL_CULL_FACE)
        if not blend_was_on:
            glDisable(GL_BLEND)

    def shutdown(self):
        self.water_bodies.clear()
        self.loaded_chunks.clear()


WaterBodyManager = WaterManager
