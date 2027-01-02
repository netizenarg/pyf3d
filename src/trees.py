"""Jungle tree models.

Three procedurally generated species are provided, each with its own shader
program:

* ``kapok``  - emergent rainforest giant with buttress roots and a tiered crown
* ``banyan`` - wide shade tree with hanging aerial roots
* ``palm``   - leaning palm with a crown of long fronds

The original ``Tree`` API (position, chunk bookkeeping, wall clearing) is kept
so saved chunks and existing game code keep working.
"""

import math
import random

import numpy
from OpenGL.GL import *

from camera import get_height
from jungle_mesh import MeshBuilder, build_transform_matrix
from shaders.shader import Shader
from shaders.jungle_tree_shdr import TREE_SHADER_SOURCES

TREE_MODEL_NAMES = ("kapok", "banyan", "palm")

# Local-space metadata used for placement / clearing margins.
TREE_MODEL_INFO = {
    "kapok": {"height": 7.6, "footprint": 2.15},
    "banyan": {"height": 5.9, "footprint": 3.15},
    "palm": {"height": 5.5, "footprint": 2.05},
}


def _rand_style(seed):
    rng = random.Random(seed)
    return TREE_MODEL_NAMES[rng.randrange(len(TREE_MODEL_NAMES))]


def _build_kapok():
    builder = MeshBuilder()
    dark_bark = (0.22, 0.16, 0.10, 1.0)
    bark = (0.35, 0.25, 0.15, 1.0)
    light_bark = (0.47, 0.35, 0.22, 1.0)

    trunk_points = [
        (0.0, 0.0, 0.0), (0.06, 1.0, 0.02), (0.02, 2.4, -0.04),
        (-0.04, 3.7, 0.03), (-0.02, 4.9, 0.0),
    ]
    builder.add_tube(
        trunk_points,
        [0.50, 0.41, 0.33, 0.26, 0.17],
        [dark_bark, bark, bark, light_bark, light_bark],
        segments=10, sway=[0.0, 0.015, 0.05, 0.12, 0.25],
    )

    # Flaring buttress roots.
    for k in range(5):
        angle = 2.0 * math.pi * k / 5.0 + 0.3
        dx, dz = math.cos(angle), math.sin(angle)
        builder.add_tube(
            [(dx * 0.26, 0.58, dz * 0.26),
             (dx * 0.78, 0.26, dz * 0.78),
             (dx * 1.28, 0.02, dz * 1.28)],
            [0.21, 0.12, 0.025],
            [dark_bark, bark, dark_bark],
            segments=7, sway=[0.03, 0.01, 0.0],
        )

    # Heavy upper branches.
    branch_specs = [
        (0.35, 3.55, 1.85, 4.45), (1.55, 3.75, 1.65, 4.85),
        (2.75, 3.65, 1.80, 4.55), (3.95, 3.85, 1.70, 4.75),
        (5.15, 3.60, 1.75, 5.00),
    ]
    for angle, y0, reach, tip_y in branch_specs:
        dx, dz = math.cos(angle), math.sin(angle)
        builder.add_tube(
            [(dx * 0.15, y0, dz * 0.15),
             (dx * reach * 0.55, y0 + 0.45, dz * reach * 0.55),
             (dx * reach, tip_y, dz * reach)],
            [0.15, 0.10, 0.045],
            [bark, bark, light_bark],
            segments=7, sway=[0.10, 0.32, 0.58],
        )

    canopy_bottom = (0.06, 0.27, 0.09, 1.0)
    canopy_top = (0.23, 0.53, 0.16, 1.0)
    canopy = [
        ((0.0, 6.10, 0.0), (1.75, 0.72, 1.75), 0.85),
        ((1.25, 5.72, 0.55), (1.28, 0.60, 1.25), 0.82),
        ((-1.35, 5.82, -0.40), (1.30, 0.62, 1.28), 0.82),
        ((0.35, 5.88, -1.25), (1.25, 0.58, 1.25), 0.84),
        ((-0.45, 5.92, 1.20), (1.28, 0.60, 1.25), 0.84),
        ((0.0, 6.68, 0.10), (1.12, 0.54, 1.12), 0.96),
        ((0.85, 6.30, -0.60), (0.95, 0.46, 0.95), 0.92),
    ]
    for center, radii, sway in canopy:
        builder.add_ellipsoid(
            center, radii, canopy_bottom, color_top=canopy_top,
            stacks=7, slices=10, sway=sway, noise=0.09,
            color_variation=0.12,
        )
    return builder


def _build_banyan():
    builder = MeshBuilder()
    dark_bark = (0.20, 0.15, 0.10, 1.0)
    bark = (0.33, 0.25, 0.16, 1.0)
    light_bark = (0.45, 0.35, 0.23, 1.0)

    builder.add_tube(
        [(0.0, 0.0, 0.0), (0.08, 1.2, 0.04), (-0.03, 2.4, -0.02),
         (0.02, 3.25, 0.0)],
        [0.62, 0.52, 0.42, 0.32],
        [dark_bark, bark, bark, light_bark],
        segments=11, sway=[0.0, 0.01, 0.04, 0.12],
    )
    # A second fused trunk makes the silhouette gnarled.
    builder.add_tube(
        [(0.36, 0.0, 0.28), (0.31, 1.05, 0.24), (0.16, 2.25, 0.08)],
        [0.28, 0.23, 0.16],
        [dark_bark, bark, light_bark],
        segments=9, sway=[0.0, 0.01, 0.08],
    )

    root_specs = []
    for k in range(6):
        angle = 2.0 * math.pi * k / 6.0 + 0.15
        dx, dz = math.cos(angle), math.sin(angle)
        root_specs.append((angle, 3.55, 2.15 + 0.25 * (k % 2)))
        builder.add_tube(
            [(dx * 0.18, 2.95 + (k % 2) * 0.22, dz * 0.18),
             (dx * 1.15, 3.15 + (k % 2) * 0.15, dz * 1.15),
             (dx * 2.15, 3.55 + (k % 2) * 0.25, dz * 2.15)],
            [0.15, 0.10, 0.05],
            [bark, bark, light_bark],
            segments=7, sway=[0.10, 0.30, 0.55],
        )

    # Prop roots descending from the branches to the ground.
    for index, (angle, _, reach) in enumerate(root_specs):
        dx, dz = math.cos(angle), math.sin(angle)
        mid_angle = angle + 0.18 * (1 if index % 2 else -1)
        mx, mz = math.cos(mid_angle), math.sin(mid_angle)
        builder.add_tube(
            [(dx * reach, 3.45 + 0.12 * (index % 2), dz * reach),
             (mx * reach * 1.03, 1.85, mz * reach * 1.03),
             (dx * reach * 1.06, 0.02, dz * reach * 1.06)],
            [0.058, 0.048, 0.040],
            [light_bark, bark, dark_bark],
            segments=6, sway=[0.22, 0.06, 0.0],
        )

    # A few dangling aerial roots that stop above the ground.
    vine_angles = (0.7, 2.2, 3.4, 4.7, 5.6)
    for index, angle in enumerate(vine_angles):
        dx, dz = math.cos(angle), math.sin(angle)
        reach = 1.45 + 0.25 * (index % 3)
        length = 1.35 + 0.28 * (index % 2)
        builder.add_tube(
            [(dx * reach, 4.05, dz * reach),
             (dx * reach * 1.03, 4.05 - length * 0.5, dz * reach * 1.03),
             (dx * reach * 1.06, 4.05 - length, dz * reach * 1.06)],
            [0.028, 0.020, 0.010],
            [bark, light_bark, light_bark],
            segments=5, sway=[0.55, 0.45, 0.35],
        )

    canopy_bottom = (0.045, 0.23, 0.075, 1.0)
    canopy_top = (0.19, 0.44, 0.14, 1.0)
    canopy = [
        ((0.0, 4.25, 0.0), (2.00, 0.82, 2.00), 0.85),
        ((1.70, 3.95, 0.40), (1.36, 0.68, 1.36), 0.80),
        ((-1.70, 3.90, -0.30), (1.40, 0.70, 1.40), 0.80),
        ((0.20, 4.00, -1.70), (1.40, 0.66, 1.40), 0.82),
        ((-0.20, 4.05, 1.65), (1.40, 0.68, 1.40), 0.82),
        ((0.0, 4.86, 0.0), (1.32, 0.58, 1.32), 0.94),
        ((1.05, 4.45, -1.05), (0.96, 0.46, 0.96), 0.90),
        ((-1.05, 4.42, 1.05), (0.96, 0.46, 0.96), 0.90),
    ]
    for center, radii, sway in canopy:
        builder.add_ellipsoid(
            center, radii, canopy_bottom, color_top=canopy_top,
            stacks=7, slices=10, sway=sway, noise=0.10,
            color_variation=0.12,
        )
    return builder


def _build_palm():
    builder = MeshBuilder()
    ring_dark = (0.30, 0.23, 0.15, 1.0)
    ring_light = (0.44, 0.34, 0.22, 1.0)
    crown_green = (0.13, 0.38, 0.11, 1.0)
    crown_tip = (0.27, 0.57, 0.16, 1.0)

    segments = 12
    points, radii, colors, sway = [], [], [], []
    for i in range(segments):
        t = i / (segments - 1)
        points.append((0.62 * t * t, 4.7 * t, 0.30 * math.sin(t * 2.2) * t))
        radii.append(0.24 - 0.11 * t)
        colors.append(ring_light if i % 2 == 0 else ring_dark)
        sway.append(0.34 * t * t)
    builder.add_tube(points, radii, colors, segments=9, sway=sway, uv_repeat=2.0)
    top_x, top_y, top_z = points[-1]

    # Crown of long fronds: six reach up, six arch outward and hang.
    for k in range(12):
        angle = 2.0 * math.pi * k / 12.0 + 0.18
        dx, dz = math.cos(angle), math.sin(angle)
        upper = (k % 2 == 0)
        reach = 1.35 if upper else 1.85
        height = 0.62 if upper else -0.34
        base = (top_x + dx * 0.09, top_y + 0.06, top_z + dz * 0.09)
        builder.add_blade(
            base, height=height, width=0.58 if upper else 0.66,
            bend=(dx * reach, 0.0, dz * reach),
            color_base=crown_green, color_tip=crown_tip,
            segments=6, sway_base=0.45, sway_tip=1.0,
        )
        # A second, narrower blade makes the frond read as a folded leaf.
        side_angle = angle + 0.5
        builder.add_blade(
            base, height=height * 0.86, width=0.30,
            bend=(dx * reach * 0.92, 0.0, dz * reach * 0.92),
            color_base=crown_green, color_tip=crown_tip,
            side=(math.cos(side_angle), 0.0, math.sin(side_angle)),
            segments=5, sway_base=0.45, sway_tip=1.0,
        )

    # Coconuts clustered beneath the crown.
    coconut_color = (0.30, 0.21, 0.11, 1.0)
    for k in range(3):
        angle = 2.0 * math.pi * k / 3.0
        builder.add_ellipsoid(
            (top_x + math.cos(angle) * 0.22, top_y - 0.16,
             top_z + math.sin(angle) * 0.22),
            (0.17, 0.20, 0.17), coconut_color,
            stacks=5, slices=7, sway=0.30, noise=0.04,
        )
    return builder


_BUILDERS = {
    "kapok": _build_kapok,
    "banyan": _build_banyan,
    "palm": _build_palm,
}


class TreeGeometry:
    """Singleton registry holding the three uploaded tree meshes."""

    _instance = None
    _models = {}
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
        if TreeGeometry._models:
            return
        for style in TREE_MODEL_NAMES:
            builder = _BUILDERS[style]()
            vao, count = builder.upload()
            info = dict(TREE_MODEL_INFO[style])
            info.update(vao=vao, vertex_count=count)
            TreeGeometry._models[style] = info
        # Backwards-compatible aliases for the old single-tree API.
        kapok = TreeGeometry._models["kapok"]
        TreeGeometry._trunk_vao = kapok["vao"]
        TreeGeometry._trunk_vertex_count = kapok["vertex_count"]
        TreeGeometry._foliage_vao = kapok["vao"]
        TreeGeometry._foliage_vertex_count = kapok["vertex_count"]

    @classmethod
    def get_model(cls, style="kapok"):
        cls.get_instance()
        if style not in cls._models:
            style = TREE_MODEL_NAMES[0]
        return cls._models[style]

    @classmethod
    def get_trunk_vao(cls):
        return cls.get_model("kapok")["vao"]

    @classmethod
    def get_trunk_vertex_count(cls):
        return cls.get_model("kapok")["vertex_count"]

    @classmethod
    def get_foliage_vao(cls):
        return cls.get_model("kapok")["vao"]

    @classmethod
    def get_foliage_vertex_count(cls):
        return cls.get_model("kapok")["vertex_count"]

    @classmethod
    def get_trunk_texture(cls):
        return None

    @classmethod
    def get_foliage_texture(cls):
        return None


class Tree:
    """A single jungle tree instance."""

    def __init__(self, base_x, base_z, trunk_height=1.5, foliage_radius=0.6,
                 rotation_y=None, style=None, scale=1.0):
        self.base_x = base_x
        self.base_z = base_z
        self.trunk_height = trunk_height
        self.rotation_y = rotation_y if rotation_y is not None else random.uniform(0, 360)
        self.style = style if style in TREE_MODEL_NAMES else TREE_MODEL_NAMES[0]
        self.scale = float(scale)
        self.geometry = TreeGeometry.get_instance()
        self.model_info = self.geometry.get_model(self.style)
        self.vao = self.model_info["vao"]
        self.vertex_count = self.model_info["vertex_count"]
        # Keep the chunk clearing heuristic meaningful for the larger models.
        self.foliage_radius = max(
            float(foliage_radius),
            float(self.model_info["footprint"]) * self.scale,
        )
        self.base_y = get_height(base_x, base_z)
        self.visible = self.base_y >= 0.1
        self.model = build_transform_matrix(
            base_x, self.base_y, base_z, self.rotation_y, self.scale)

    def _apply_globals(self, shader, view, projection, light_dir,
                       light_intensity, time, camera_pos):
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_vec3("uLightDir", light_dir)
        shader.set_float("uLightIntensity", light_intensity)
        shader.set_float("uTime", time)
        shader.set_float("uWindStrength", 1.0)
        if camera_pos is None:
            camera_pos = (0.0, 0.0, 0.0)
        shader.set_vec3("uCameraPos", camera_pos)
        shader.set_vec3("uFogColor", (0.1, 0.2, 0.3))
        shader.set_float("uFogStart", 1e9)
        shader.set_float("uFogEnd", 2e9)

    def draw(self, shader, view, projection, light_dir, light_intensity,
             time=0.0, camera_pos=None):
        if not self.visible:
            return
        self._apply_globals(shader, view, projection, light_dir,
                            light_intensity, time, camera_pos)
        self.draw_bound(shader)

    def draw_bound(self, shader):
        """Draw using uniforms that the manager already bound."""
        if not self.visible:
            return
        shader.set_mat4("uModel", self.model)
        glBindVertexArray(self.vao)
        glDrawElements(GL_TRIANGLES, self.vertex_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


class KapokTree(Tree):
    def __init__(self, base_x, base_z, **kwargs):
        kwargs.setdefault("style", "kapok")
        super().__init__(base_x, base_z, **kwargs)


class BanyanTree(Tree):
    def __init__(self, base_x, base_z, **kwargs):
        kwargs.setdefault("style", "banyan")
        super().__init__(base_x, base_z, **kwargs)


class PalmTree(Tree):
    def __init__(self, base_x, base_z, **kwargs):
        kwargs.setdefault("style", "palm")
        super().__init__(base_x, base_z, **kwargs)


class TreeManager:
    def __init__(self, chunk_manager, chunk_size=16, spacing=1.0,
                 fog_color=(0.1, 0.2, 0.3), fog_start=1e9, fog_end=2e9):
        self.chunk_manager = chunk_manager
        self.shaders = {
            style: Shader(*TREE_SHADER_SOURCES[style])
            for style in TREE_MODEL_NAMES
        }
        # Kept for callers that only draw one species.
        self.shader = self.shaders[TREE_MODEL_NAMES[0]]
        self.trees = {}
        self.loaded_chunks = set()
        self.time = 0.0
        self.fog_color = numpy.array(fog_color, dtype=numpy.float32)
        self.fog_start = float(fog_start)
        self.fog_end = float(fog_end)
        # Optional: skip trees whose spot is already covered by a saved wall.
        self.wall_manager = None
        # Extra managers (houses, rivers, the waterfall area...) can veto spots.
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

    # Backwards-compatible name used by older code / tests.
    def _overlaps_any_wall(self, x, z, margin):
        wall_manager = getattr(self, 'wall_manager', None)
        if wall_manager is None:
            return False
        for wall in getattr(wall_manager, 'walls', ()):
            if wall.overlaps_footprint(x, z, margin=margin):
                return True
        return False

    def update(self, dt=0.0):
        self.time = getattr(self, 'time', 0.0) + max(0.0, float(dt or 0.0))
        current_chunks = set(self.chunk_manager.chunks.keys())
        # Remove items for unloaded chunks.
        for chunk_key in list(self.loaded_chunks):
            if chunk_key not in current_chunks:
                self.trees.pop(chunk_key, None)
                self.loaded_chunks.discard(chunk_key)
        # Add items for newly loaded chunks.
        for chunk_key in current_chunks:
            if chunk_key not in self.loaded_chunks:
                chunk = self.chunk_manager.chunks[chunk_key]
                trees_list = []
                kept_data = []
                removed = False
                for index, tree_data in enumerate(chunk.trees):
                    style = tree_data.get('style')
                    if style not in TREE_MODEL_NAMES:
                        style = _rand_style(
                            (chunk_key[0] * 73856093) ^
                            (chunk_key[1] * 19349663) ^ (index * 83492791))
                    model_info = TREE_MODEL_INFO[style]
                    scale = float(tree_data.get('scale', 1.0))
                    margin = max(0.45, float(model_info['footprint']) * scale)
                    if self._blocked(tree_data['x'], tree_data['z'], margin):
                        removed = True
                        continue
                    tree = Tree(
                        tree_data['x'],
                        tree_data['z'],
                        trunk_height=tree_data.get('trunk_height', 1.5),
                        foliage_radius=tree_data.get('foliage_radius', 0.6),
                        rotation_y=tree_data.get('rotation_y'),
                        style=style,
                        scale=scale,
                    )
                    trees_list.append(tree)
                    kept_data.append(tree_data)
                if removed:
                    chunk.trees = kept_data
                    self._persist_chunk(chunk_key, chunk)
                self.trees[chunk_key] = trees_list
                self.loaded_chunks.add(chunk_key)

    def _bind_shader(self, shader, view, projection, light_dir,
                     light_intensity, camera_pos):
        shader.use()
        shader.set_mat4("uView", view)
        shader.set_mat4("uProjection", projection)
        shader.set_vec3("uLightDir", light_dir)
        shader.set_float("uLightIntensity", light_intensity)
        shader.set_float("uTime", getattr(self, 'time', 0.0))
        shader.set_float("uWindStrength", 1.0)
        if camera_pos is None:
            camera_pos = (0.0, 0.0, 0.0)
        shader.set_vec3("uCameraPos", camera_pos)
        shader.set_vec3("uFogColor", getattr(self, 'fog_color', (0.1, 0.2, 0.3)))
        shader.set_float("uFogStart", getattr(self, 'fog_start', 1e9))
        shader.set_float("uFogEnd", getattr(self, 'fog_end', 2e9))

    def draw(self, view, projection, light_dir, light_intensity, camera_pos=None):
        by_style = {style: [] for style in TREE_MODEL_NAMES}
        for trees_list in self.trees.values():
            for tree in trees_list:
                by_style.setdefault(tree.style, []).append(tree)
        for style, trees in by_style.items():
            if not trees:
                continue
            shader = self.shaders.get(style) or self.shader
            self._bind_shader(shader, view, projection, light_dir,
                              light_intensity, camera_pos)
            for tree in trees:
                tree.draw_bound(shader)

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
        """Remove trees whose trunk/foliage touches the wall footprint."""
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
