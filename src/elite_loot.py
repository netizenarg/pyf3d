"""Rare loot dropped by elite mobs.

Elite mobs (level 30+) always leave one rare item behind.  The first one the
player can use is the **building weapon**, which also teaches the building
skill once the hero is level 30.  The other possible drops are a power weapon,
a large health box and a mana box.
"""

import logging
import math
import random

import numpy
from OpenGL.GL import *

from building import BUILDING_UNLOCK_LEVEL, WallAmmo
from health import Health, HealthModel
from loot import Loot
from media.sounds import WallShot, WallSpawn
from shaders.elite_shdr import (
    POWER_AMMO_FRAGMENT_SHADER_SRC,
    POWER_AMMO_VERTEX_SHADER_SRC,
)
from shaders.health_shdr import HEALTH_FRAGMENT_SHADER_SRC, HEALTH_VERTEX_SHADER_SRC
from shaders.shader import Shader
from shaders.weapon_shdr import WEAPON_FRAGMENT_SHADER_SRC, WEAPON_VERTEX_SHADER_SRC
from weapon import Ammo, Weapon


# ---------------------------------------------------------------------------
# Shared loot-weapon plumbing
# ---------------------------------------------------------------------------
class LootWeapon(Weapon, Loot):
    """A weapon that can also lie on the ground and be picked up as loot."""

    loot_kind = 'weapon'

    def __init__(self, player=None, position=(0.0, 0.0, 0.0), damage=25,
                 ammo_speed=30.0, ammo_range=50.0, cooldown=0.3):
        Weapon.__init__(self, player, damage, ammo_speed, ammo_range, cooldown)
        Loot.__init__(self, position)
        self.support_only = False

    def on_pickup(self, player):
        return player.pickup_weapon(self)

    def _init_opengl(self):
        if self._opengl_initialized:
            return
        self._init_model()
        self.texture = self._create_stripe_texture()
        self.weapon_shader = Shader(WEAPON_VERTEX_SHADER_SRC, WEAPON_FRAGMENT_SHADER_SRC)
        self._opengl_initialized = True

    @staticmethod
    def _translation(offset):
        mat = numpy.eye(4, dtype=numpy.float32)
        mat[0, 3] = offset[0]
        mat[1, 3] = offset[1]
        mat[2, 3] = offset[2]
        return mat

    @staticmethod
    def _scale_uniform(size):
        mat = numpy.eye(4, dtype=numpy.float32)
        mat[0, 0] = mat[1, 1] = mat[2, 2] = size
        return mat

    def draw(self, view, proj, model_matrix=None, offset=None):
        """Draw as first-person weapon (with parent) or as a loot pickup."""
        self._init_opengl()
        if model_matrix is not None and offset is not None:
            model = model_matrix @ self._translation(offset) @ self._scale_uniform(self.size)
        else:
            model = self.get_model_matrix() @ self._scale_uniform(self.size)

        self.weapon_shader.use()
        self.weapon_shader.set_mat4("uModel", model)
        self.weapon_shader.set_mat4("uView", view)
        self.weapon_shader.set_mat4("uProjection", proj)
        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glUniform1i(glGetUniformLocation(self.weapon_shader.program, "uTexture"), 0)
        glBindVertexArray(self.model_vao)
        glDrawElements(GL_TRIANGLES, self.model_index_count, GL_UNSIGNED_INT, None)
        glBindVertexArray(0)


# ---------------------------------------------------------------------------
# Power weapon
# ---------------------------------------------------------------------------
class PowerAmmo(Ammo):
    """Fast violet energy orb."""

    def __init__(self, position, direction, speed=42.0, distance=72.0, damage=55,
                 radius=0.28):
        shader = Shader(POWER_AMMO_VERTEX_SHADER_SRC, POWER_AMMO_FRAGMENT_SHADER_SRC)
        super().__init__(position, direction, speed, distance, damage, radius,
                         empty_sounds=True, shader=shader)
        self.size = 0.36


class PowerWeapon(LootWeapon):
    """Elite energy rifle: faster and harder hitting than the bazooka."""

    def __init__(self, player=None, position=(0.0, 0.0, 0.0), level=BUILDING_UNLOCK_LEVEL):
        level = max(1, int(level))
        damage = 55.0 + max(0, level - BUILDING_UNLOCK_LEVEL) * 4.0
        super().__init__(player, position, damage=damage, ammo_speed=42.0,
                         ammo_range=72.0, cooldown=0.22)
        self.rank = 3
        self.name = 'power'
        self.level = level
        self.offset = numpy.array([0.55, 1.45, 0.30])
        self.size = 0.34

    def _create_stripe_texture(self):
        size = 64
        stripe_height = 8
        data = numpy.zeros((size, size, 3), dtype=numpy.uint8)
        for y in range(size):
            if (y // stripe_height) % 2 == 1:
                color = [70, 30, 120]
            else:
                color = [170, 90, 240]
            data[y, :] = color
        # Cyan indicator band in the middle.
        data[26:38, :] = [60, 230, 255]
        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB,
                     GL_UNSIGNED_BYTE, data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glBindTexture(GL_TEXTURE_2D, 0)
        return tex_id

    def to_dict(self):
        data = super().to_dict()
        data.update({
            'name': 'power',
            'level': int(self.level),
            'ammo_speed': self.ammo_speed,
            'ammo_range': self.ammo_range,
        })
        return data

    @classmethod
    def from_dict(cls, data):
        obj = cls(
            player=data.get('player'),
            position=(0.0, 0.0, 0.0),
            level=data.get('level', BUILDING_UNLOCK_LEVEL),
        )
        obj.damage = data.get('damage', obj.damage)
        obj.ammo_speed = data.get('ammo_speed', obj.ammo_speed)
        obj.ammo_range = data.get('ammo_range', obj.ammo_range)
        obj.cooldown = data.get('cooldown', obj.cooldown)
        obj.rank = data.get('rank', 3)
        obj.offset = numpy.array(data.get('offset', [0.55, 1.45, 0.30]))
        obj.size = data.get('size', 0.34)
        obj.stop_lifetime()
        return obj

    def shoot(self, position, direction, current_time):
        if current_time - self.last_shot_time < self.cooldown:
            return None
        self.last_shot_time = current_time
        return PowerAmmo(position, direction, speed=self.ammo_speed,
                         distance=self.ammo_range, damage=self.damage)


# ---------------------------------------------------------------------------
# Rare building weapon
# ---------------------------------------------------------------------------
class BuildingWeapon(LootWeapon):
    """Wall builder: fires a brick seed that grows into a thick wall."""

    def __init__(self, player=None, position=(0.0, 0.0, 0.0),
                 level=BUILDING_UNLOCK_LEVEL, source_width=2.6,
                 source_thickness=2.0, source_height=3.4):
        super().__init__(player, position, damage=0, ammo_speed=24.0,
                         ammo_range=64.0, cooldown=1.1)
        self.rank = 4
        self.name = 'builder'
        self.level = max(1, int(level))
        # Dimensions of the elite mob that dropped this weapon.
        self.source_width = float(source_width)
        self.source_thickness = float(source_thickness)
        self.source_height = float(source_height)
        self.offset = numpy.array([0.34, 1.10, 0.34])
        self.size = 0.46
        self.support_only = True
        self.requires_building_skill = True
        self.sound_shot = WallShot()
        self.sound_wall = WallSpawn()

    # ------------------------------------------------------------------ look
    def _create_stripe_texture(self):
        """Blueprint-like cyan and gold brick texture for the tool."""
        size = 64
        data = numpy.zeros((size, size, 3), dtype=numpy.uint8)
        data[:, :] = [18, 36, 54]
        brick_w = 16
        brick_h = 12
        for row in range(size // brick_h + 1):
            y0 = row * brick_h
            offset = (brick_w // 2) if row % 2 else 0
            for col in range(-1, size // brick_w + 1):
                x0 = col * brick_w + offset
                x1 = min(size, x0 + brick_w - 2)
                ys = max(0, y0)
                ye = min(size, y0 + brick_h - 2)
                if x1 > x0 and ye > ys:
                    data[ys:ye, max(0, x0):x1] = [45, 190, 225]
        data[0:2, :] = [255, 210, 90]
        data[-2:, :] = [255, 210, 90]
        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB,
                     GL_UNSIGNED_BYTE, data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glBindTexture(GL_TEXTURE_2D, 0)
        return tex_id

    # ------------------------------------------------------------------ actions
    def on_pickup(self, player):
        added = player.pickup_weapon(self)
        if added:
            player.refresh_building_skill()
            if getattr(player, 'building_skill', False):
                # pickup_weapon already picks the weakest hand; this is a
                # no-op when the tool was just equipped and handles a tool
                # that was carried while the hero was still too low level.
                try:
                    player.equip_construction_tool()
                except Exception as err:  # pragma: no cover - defensive
                    logging.debug("Could not equip building weapon: %s", err)
        return added

    def shoot(self, position, direction, current_time):
        if self.player is not None and not getattr(self.player, 'building_skill', False):
            return None
        if current_time - self.last_shot_time < self.cooldown:
            return None
        self.last_shot_time = current_time
        play_sounds = False
        if self.player is not None:
            play_sounds = bool(self.player.config.get("play_sounds", False))
        if play_sounds:
            self.sound_shot.play()
        return WallAmmo(
            position, direction, speed=self.ammo_speed, distance=self.ammo_range,
            level=self.level, source_width=self.source_width,
            source_thickness=self.source_thickness,
            source_height=self.source_height,
            spawn_sound=self.sound_wall if play_sounds else None,
        )

    # ------------------------------------------------------------------ saving
    def to_dict(self):
        data = super().to_dict()
        data.update({
            'name': 'builder',
            'level': int(self.level),
            'ammo_speed': self.ammo_speed,
            'ammo_range': self.ammo_range,
            'source_width': self.source_width,
            'source_thickness': self.source_thickness,
            'source_height': self.source_height,
        })
        return data

    @classmethod
    def from_dict(cls, data):
        obj = cls(
            player=data.get('player'),
            position=(0.0, 0.0, 0.0),
            level=data.get('level', BUILDING_UNLOCK_LEVEL),
            source_width=data.get('source_width', 2.6),
            source_thickness=data.get('source_thickness', 2.0),
            source_height=data.get('source_height', 3.4),
        )
        obj.damage = data.get('damage', 0)
        obj.ammo_speed = data.get('ammo_speed', obj.ammo_speed)
        obj.ammo_range = data.get('ammo_range', obj.ammo_range)
        obj.cooldown = data.get('cooldown', obj.cooldown)
        obj.rank = data.get('rank', 4)
        obj.offset = numpy.array(data.get('offset', [0.34, 1.10, 0.34]))
        obj.size = data.get('size', 0.46)
        obj.stop_lifetime()
        return obj


# ---------------------------------------------------------------------------
# Elite health and mana boxes
# ---------------------------------------------------------------------------
class EliteHealthModel(HealthModel):
    def _create_cross_texture(self):
        size = 64
        data = numpy.zeros((size, size, 3), dtype=numpy.uint8)
        data[:, :] = [255, 255, 255]
        orange = [255, 120, 30]
        cross_size = int(size * 0.78)
        start = (size - cross_size) // 2
        end = start + cross_size
        bar_width = 13
        bar_start = start + (cross_size - bar_width) // 2
        bar_end = bar_start + bar_width
        data[bar_start:bar_end, start:end] = orange
        data[start:end, bar_start:bar_end] = orange
        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB,
                     GL_UNSIGNED_BYTE, data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glBindTexture(GL_TEXTURE_2D, 0)
        return tex_id


class EliteHealth(Health, Loot):
    """Large orange health box dropped by elite mobs."""

    def __init__(self, position, chunk_cx=0, chunk_cz=0, restore_value=60):
        Health.__init__(self, position, chunk_cx, chunk_cz)
        Loot.__init__(self, position)
        self.size = 1.45
        self.restore_value = int(restore_value)
        self.loot_kind = 'health'
        self.model = EliteHealthModel(
            Shader(HEALTH_VERTEX_SHADER_SRC, HEALTH_FRAGMENT_SHADER_SRC))

    def update(self, dt, elapsed_time=None):
        Loot.update(self, dt)
        self.rotation_angle += 90.0 * dt
        if self.rotation_angle > 360.0:
            self.rotation_angle -= 360.0
        self.bob_offset = math.sin(self.rotation_angle * 2.0) * 0.15

    def on_pickup(self, player):
        if player.life >= player.life_max:
            return False
        player.life = min(player.life_max, player.life + self.restore_value)
        return True

    def draw(self, view, proj):
        if self.collected:
            return
        light_dir = numpy.array([1.0, -1.0, 0.0], dtype=float)
        light_dir /= numpy.linalg.norm(light_dir)
        self.model.draw(self, view, proj, light_dir, 1.0)


class ManaBoxModel(HealthModel):
    def _create_cross_texture(self):
        size = 64
        data = numpy.zeros((size, size, 3), dtype=numpy.uint8)
        data[:, :] = [255, 255, 255]
        blue = [35, 120, 255]
        cross_size = int(size * 0.78)
        start = (size - cross_size) // 2
        end = start + cross_size
        bar_width = 13
        bar_start = start + (cross_size - bar_width) // 2
        bar_end = bar_start + bar_width
        data[bar_start:bar_end, start:end] = blue
        data[start:end, bar_start:bar_end] = blue
        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, size, size, 0, GL_RGB,
                     GL_UNSIGNED_BYTE, data)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glBindTexture(GL_TEXTURE_2D, 0)
        return tex_id


class ManaBox(Health, Loot):
    """Blue mana box dropped by elite mobs."""

    # Only health boxes leave a beauty item behind when they expire.
    beauty_remains = False

    def __init__(self, position, chunk_cx=0, chunk_cz=0, restore_mana=70):
        Health.__init__(self, position, chunk_cx, chunk_cz)
        Loot.__init__(self, position)
        self.size = 1.25
        self.restore_value = 0       # Not a health pickup for the AI.
        self.restore_mana = int(restore_mana)
        self.loot_kind = 'mana'
        self.model = ManaBoxModel(
            Shader(HEALTH_VERTEX_SHADER_SRC, HEALTH_FRAGMENT_SHADER_SRC))

    def update(self, dt, elapsed_time=None):
        Loot.update(self, dt)
        self.rotation_angle += 90.0 * dt
        if self.rotation_angle > 360.0:
            self.rotation_angle -= 360.0
        self.bob_offset = math.sin(self.rotation_angle * 2.0) * 0.15

    def on_pickup(self, player):
        if player.mana >= player.mana_max:
            return False
        player.mana = min(player.mana_max, player.mana + self.restore_mana)
        return True

    def draw(self, view, proj):
        if self.collected:
            return
        light_dir = numpy.array([1.0, -1.0, 0.0], dtype=float)
        light_dir /= numpy.linalg.norm(light_dir)
        self.model.draw(self, view, proj, light_dir, 1.0)


# ---------------------------------------------------------------------------
# Drop selection
# ---------------------------------------------------------------------------
def _has_weapon(player, name):
    bag = getattr(player, 'bag', None)
    weapons = getattr(bag, 'weapons', {}) if bag is not None else {}
    return name in weapons


def select_elite_loot_kind(player_level, has_building_weapon, has_power_weapon,
                           unlock_level=BUILDING_UNLOCK_LEVEL, rng=None):
    """Choose what an elite drops.

    The building weapon is guaranteed for the first eligible elite kill after
    level 30; afterwards the elite rolls between the power weapon, a health
    box and a mana box.  Duplicate power weapons are skipped.
    """
    rng = rng or random
    if player_level >= int(unlock_level) and not has_building_weapon:
        return 'builder'
    options = []
    if not has_power_weapon:
        options.append('power')
    options.extend(('health', 'mana'))
    return rng.choice(options)


def choose_elite_loot(position, player, mob_level, source_width,
                      source_thickness, source_height):
    """Create the actual loot object for a dead elite mob."""
    level = max(BUILDING_UNLOCK_LEVEL, int(mob_level))
    player_level = int(getattr(player, 'level', 0)) if player is not None else 0
    kind = select_elite_loot_kind(
        player_level,
        _has_weapon(player, 'builder'),
        _has_weapon(player, 'power'),
    )
    if kind == 'builder':
        return BuildingWeapon(
            position=position, level=level,
            source_width=source_width,
            source_thickness=source_thickness,
            source_height=source_height,
        )
    if kind == 'power':
        return PowerWeapon(position=position, level=level)
    if kind == 'mana':
        return ManaBox(position, restore_mana=70 + max(0, level - 30) * 3)
    return EliteHealth(position, restore_value=60 + max(0, level - 30) * 2)
