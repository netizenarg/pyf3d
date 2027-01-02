import json
import logging

import numpy

from serializer import Serializer
from camera import get_height
from building import BUILDING_UNLOCK_LEVEL, building_skill_available
from elite_loot import BuildingWeapon, PowerWeapon
from weapon import BaseWeapon, Weapon
from bazuka import Bazuka
from media.sounds import BuildingUnlock, LevelUp
from player_mutation import (
    MUTATION_START_LEVEL,
    base_genome,
    class_description_key,
    class_label,
    ensure_genome,
    is_supported_genome,
    mutate_genome,
    normalize_class_definition,
    resolve_class_definition,
)


class Bag:
    def __init__(self, player=None, capacity_weapons=10):
        self.player = player
        self.capacity_weapons = capacity_weapons
        self.portal_keys = {}
        self.default_weapon = BaseWeapon(self.player)
        self.weapons = {self.default_weapon.name: self.default_weapon}

    def to_dict(self):
        weapons_list = []
        for weapon in self.weapons.values():
            weapons_list.append(weapon.to_dict())
        return {
            'player_id': self.player.plid,
            'player_name': self.player.name,
            'portal_keys': self.portal_keys,
            'weapons': weapons_list,
        }

    @classmethod
    def from_dict(cls, data):
        logging.debug(f'{cls}.from_dict {data}')
        player = data.get('player', None)
        bag = cls(player)
        bag.portal_keys = data.get('portal_keys', {})
        weapons_list = data.get('weapons', [])
        bag.weapons = {}
        for wdata in weapons_list:
            wdata['player'] = player
            name = wdata.get('name')
            if name == 'rifle':
                bag.weapons[name] = BaseWeapon.from_dict(wdata)
            elif name == 'gun':
                bag.weapons[name] = Weapon.from_dict(wdata)
            elif name == 'bazuka':
                bag.weapons[name] = Bazuka.from_dict(wdata)
            elif name == 'power':
                bag.weapons[name] = PowerWeapon.from_dict(wdata)
            elif name == 'builder':
                bag.weapons[name] = BuildingWeapon.from_dict(wdata)
        for weapon in bag.weapons.values():
            weapon.player = player
        return bag

    def add_weapon(self, weapon):
        if len(self.weapons) == self.capacity_weapons:
            return False, f'Full bag weapons capacity = {self.capacity_weapons}'
        if weapon.name in self.weapons:
            return False, f'Weapon {weapon.name} already in bag'
        weapon.player = self.player
        self.weapons[weapon.name] = weapon
        return True, f'Weapon {weapon.name} success append to bag'

    def get_weapon_by_rank(self, rank):
        for weapon in self.weapons.values():
            if weapon.rank == rank:
                return weapon
        return None


class Player:
    def __init__(self, config, model=None, player_id=-1, name='local-player', height=0.5, position=(0.0, 0.0, 0.0),
                 portal_position=(0.0, 0.0, 0.0), yaw=0.0, speed=0.0,
                 vertical_velocity=0.0, grounded=True,
                 jump_force=8.0, gravity=20.0,
                 life=100, life_max=100, mana=100, mana_max=100, chat_box=None):
        self.config = config
        self.model = model
        self.serializer = Serializer(self.config.get("db_path", "data.db"))
        self.bag = Bag(self)
        self.plid = player_id
        self.name = name
        self.height = height
        self.position = position
        self.portal_position = portal_position
        self.yaw = yaw
        self.speed = speed
        self.vertical_velocity = vertical_velocity
        self.grounded = grounded
        self.jump_force = jump_force # upward velocity applied on jump
        self.gravity = gravity # downward acceleration (units/sec²)
        self.level = 0
        try:
            mutation_level = int(config.get("hero_mutation_from_level", MUTATION_START_LEVEL))
        except (TypeError, ValueError):
            mutation_level = MUTATION_START_LEVEL
        self.hero_mutation_from_level = max(MUTATION_START_LEVEL, mutation_level)
        try:
            self.hero_class_switch_chance = float(config.get("hero_class_switch_chance", 0.35))
        except (TypeError, ValueError):
            self.hero_class_switch_chance = 0.35
        self.hero_class_switch_chance = max(0.0, min(1.0, self.hero_class_switch_chance))
        # player_genome_description may be a canonical class or a free-form
        # class description.
        description = config.get("player_genome_description", "")
        self.player_genome_description = str(description).strip() if description else ""
        self._player_genome_description_cache = None
        self._player_genome_lock_definition = None
        self.hero_genome = None
        try:
            self.building_unlock_level = max(
                1, int(config.get("building_unlock_level", BUILDING_UNLOCK_LEVEL)))
        except (TypeError, ValueError):
            self.building_unlock_level = BUILDING_UNLOCK_LEVEL
        self.building_skill = False
        self.wall_manager = None
        self.life = life
        self.life_max = life_max
        self.mana = mana
        self.mana_max = mana_max
        self.weapon_left = self.bag.default_weapon.name
        self.weapon_right = self.bag.default_weapon.name
        self.ammo_left = 0        # ammo for left hand weapon
        self.ammo_right = -1      # -1 = infinite
        self.killed_mobs = 0
        self.familiar_name = ""
        self.movement = {'w': False, 'a': False, 's': False, 'd': False}
        self.pitch = 0.0          # vertical look angle, radians (camera/AI shared)
        self.ai_move = None       # world-space (x, z) analog move vector, |v| <= 1
        self.ai_goal = None       # world-space (x, z) destination for house navigation
        self.load()
        self.change_rotation_handler = None
        self.sound_level_up = LevelUp()
        self.sound_building_unlock = BuildingUnlock()
        self.chat_box = chat_box
        # The skill is derived from the hero level and the rare building
        # weapon in the bag, so it survives restarts without a new DB column.
        self.refresh_building_skill(notify=False)

    @property
    def lweapon(self):
        return self.bag.weapons.get(self.weapon_left, self.bag.default_weapon)

    @property
    def rweapon(self):
        return self.bag.weapons.get(self.weapon_right, self.bag.default_weapon)

    def get_id(self) -> int:
        return self.plid

    def set_id(self, value: int = -1):
        self.plid = value

    def save(self):
        data = {
            'pos_x': self.position[0],
            'pos_y': self.position[1],
            'pos_z': self.position[2],
            'portal_x': self.portal_position[0],
            'portal_y': self.portal_position[1],
            'portal_z': self.portal_position[2],
            'height': self.height,
            'speed': self.speed,
            'level': self.level,
            'life': self.life,
            'mana': self.mana,
            'weapon_left': self.weapon_left,
            'weapon_right': self.weapon_right,
            'ammo_left': self.ammo_left,
            'ammo_right': self.ammo_right,
            'killed_mobs': self.killed_mobs,
            'familiar_name': self.familiar_name,
            'bag': json.dumps(self.bag.to_dict()),
            'hero_level': int(self.hero_genome.get('level', 1)) if self.hero_genome else 1,
            'hero_seed': self.hero_genome.get('seed') if self.hero_genome else None,
            'hero_name': self.hero_genome.get('style', '') if self.hero_genome else '',
            'hero_player_name': self.name if self.hero_genome else None,
            'hero_genome': json.dumps(self.hero_genome, sort_keys=True) if self.hero_genome else None,
        }
        self.serializer.save_player(data)

    def load(self):
        data = self.serializer.load_player()
        if data:
            self.position = (data.get('pos_x',0.0), data.get('pos_y',0.0), data.get('pos_z',0.0))
            self.speed = data.get('speed', 10.0)
            self.level = data.get('level', 0)
            self.life = data.get('life', 100)
            self.mana = data.get('mana', 100)
            self.weapon_left = data.get('weapon_left') or self.bag.default_weapon.name
            self.weapon_right = data.get('weapon_right') or self.bag.default_weapon.name
            self.ammo_left = data.get('ammo_left', 0)
            self.ammo_right = data.get('ammo_right', -1)
            self.killed_mobs = data.get('killed_mobs', 0)
            self.familiar_name = data.get('familiar_name', '')
            self.portal_position = (data.get('portal_x',0.0), data.get('portal_y',0.0), data.get('portal_z',0.0))
            self.height = data.get('height', 1.5)
            bag_json = data.get('bag', '{}')
            bag_data = json.loads(bag_json)
            bag_data['player'] = self
            self.bag = Bag.from_dict(bag_data)

            hero_json = data.get('hero_genome')
            hero_owner = data.get('hero_player_name')
            # The mirrored genome belongs to the last local user; ignore it if
            # the configured login name changed so every user starts fresh.
            if hero_json and (not hero_owner or hero_owner == self.name):
                try:
                    stored = json.loads(hero_json)
                except (TypeError, ValueError) as err:
                    logging.error(f"Failed to load hero model: {err}")
                    stored = None
                # Older decorative genomes are discarded and rebuilt with the
                # anatomy-driven format.
                if is_supported_genome(stored):
                    self.hero_genome = ensure_genome(stored, self.name)
                else:
                    self.hero_genome = None
        self.grounded = True
        self.vertical_velocity = 0.0

    # ------------------------------------------------------------------
    # Procedural hero mutation
    # ------------------------------------------------------------------
    @property
    def hero_style(self):
        """Name of the current procedurally generated hero style."""
        if self.hero_genome:
            return self.hero_genome.get('style', 'Base')
        return 'Base'

    @property
    def hero_class(self):
        if self.hero_genome:
            return self.hero_genome.get('class_label') or class_label(self.hero_genome)
        return 'Humanoid'

    def _apply_hero_genome(self):
        if self.model is not None and hasattr(self.model, 'set_genome') and self.hero_genome:
            self.model.set_genome(self.hero_genome)

    def _resolve_hero_class_lock(self):
        """Resolve the ``player_genome_description`` parameter to a definition.

        Built-in names map to their built-in definition. Descriptions are
        parsed into a deterministic custom definition, which is registered in
        the local ``hero_classes`` table so the same description resolves to
        the same class later.
        """
        name = (self.player_genome_description or "").strip()
        if not name:
            self._player_genome_description_cache = None
            self._player_genome_lock_definition = None
            return None
        if (name == self._player_genome_description_cache
                and self._player_genome_lock_definition is not None):
            return self._player_genome_lock_definition

        description_key = class_description_key(name)
        definition = resolve_class_definition(name)
        if not definition.get("builtin", False):
            stored = self.serializer.load_hero_class_by_description(description_key)
            if stored and isinstance(stored.get("definition"), dict):
                definition = normalize_class_definition(
                    stored["definition"], fallback_anatomy=definition.get("anatomy", "humanoid")
                )
            else:
                self.serializer.save_hero_class(definition, description_key=description_key)
        self._player_genome_description_cache = name
        self._player_genome_lock_definition = definition
        return definition

    def set_player_genome_description(self, value):
        """Set/clear the class lock at runtime and re-class the current hero."""
        self.player_genome_description = str(value).strip() if value else ""
        self._player_genome_description_cache = None
        self._player_genome_lock_definition = None
        if self.level < self.hero_mutation_from_level:
            return self.hero_genome
        lock = self._resolve_hero_class_lock()
        if self.hero_genome and lock and self.hero_genome.get("class_key") != lock.get("key"):
            self.hero_genome = mutate_genome(
                self.hero_genome, self.name, self.level, player_id=self.plid,
                forced_class_definition=lock, class_switch_chance=0.0,
            )
            self.serializer.save_hero_model(self.name, self.level, self.hero_genome,
                                            player_id=self.plid)
            self._apply_hero_genome()
        return self.hero_genome

    def sync_hero_model(self):
        """Restore (or reconstruct) the hero style matching the current level.

        Called after the model is attached to the player.  Saved levels are
        loaded from SQLite; if the player levelled up while the database was
        unavailable, every missing level is re-generated and persisted so the
        evolution history stays complete.
        """
        threshold = self.hero_mutation_from_level
        if self.level < threshold:
            self.hero_genome = base_genome(self.name, self.level)
            self._apply_hero_genome()
            return self.hero_genome

        lock = self._resolve_hero_class_lock()
        switch_chance = 0.0 if lock else self.hero_class_switch_chance

        def apply_lock(genome):
            if lock and genome.get("class_key") != lock.get("key"):
                genome = mutate_genome(
                    genome, self.name, self.level, player_id=self.plid,
                    forced_class_definition=lock, class_switch_chance=switch_chance,
                )
                self.serializer.save_hero_model(self.name, self.level, genome,
                                                player_id=self.plid)
            return genome

        exact = self.serializer.load_hero_model(self.name, self.level)
        if exact and is_supported_genome(exact.get('genome')):
            self.hero_genome = ensure_genome(exact['genome'], self.name, self.level)
            self.hero_genome = apply_lock(self.hero_genome)
            self._apply_hero_genome()
            return self.hero_genome

        # The player row also mirrors the latest genome; use it if the
        # dedicated history row is missing and repair the history table.
        if (self.hero_genome and is_supported_genome(self.hero_genome)
                and int(self.hero_genome.get('level', 0)) == self.level):
            self.hero_genome = ensure_genome(self.hero_genome, self.name, self.level)
            self.hero_genome = apply_lock(self.hero_genome)
            self.serializer.save_hero_model(self.name, self.level, self.hero_genome,
                                            player_id=self.plid)
            self._apply_hero_genome()
            return self.hero_genome

        latest = self.serializer.load_latest_hero_model(self.name, self.level)
        if (latest and int(latest['level']) >= threshold
                and is_supported_genome(latest.get('genome'))):
            genome = ensure_genome(latest['genome'], self.name, latest['level'])
            start_level = int(latest['level']) + 1
        else:
            genome = None
            start_level = threshold

        created = False
        for level in range(start_level, self.level + 1):
            genome = mutate_genome(genome, self.name, level, player_id=self.plid,
                                   class_switch_chance=switch_chance,
                                   forced_class_definition=lock)
            self.serializer.save_hero_model(self.name, level, genome, player_id=self.plid)
            created = True
        if genome is None:  # defensive fallback; threshold should prevent this
            genome = mutate_genome(None, self.name, self.level, player_id=self.plid,
                                   class_switch_chance=switch_chance,
                                   forced_class_definition=lock)
            self.serializer.save_hero_model(self.name, self.level, genome, player_id=self.plid)
            created = True

        self.hero_genome = genome
        if created:
            logging.info(f"Hero model synced to level {self.level}: {self.hero_style}")
        self._apply_hero_genome()
        return self.hero_genome

    def evolve_hero(self):
        """Create, persist and display a new unique model for the new level."""
        if self.level < self.hero_mutation_from_level:
            return None
        lock = self._resolve_hero_class_lock()
        genome = mutate_genome(self.hero_genome, self.name, self.level, player_id=self.plid,
                               class_switch_chance=0.0 if lock else self.hero_class_switch_chance,
                               forced_class_definition=lock)
        self.hero_genome = genome
        self.serializer.save_hero_model(self.name, self.level, genome, player_id=self.plid)
        self._apply_hero_genome()
        logging.info(f"Hero mutated at level {self.level}: {self.hero_style} ({self.hero_class})")
        return genome

    # ------------------------------------------------------------------
    # Building skill
    # ------------------------------------------------------------------
    def get_building_weapon(self):
        """Return the rare building weapon carried in the bag (or ``None``)."""
        for weapon in self.bag.weapons.values():
            if getattr(weapon, 'name', '') == 'builder':
                return weapon
        return None

    @property
    def building_level(self):
        weapon = self.get_building_weapon()
        return int(getattr(weapon, 'level', 0)) if weapon is not None else 0

    def refresh_building_skill(self, notify=True):
        """Unlock the building skill at the configured hero level.

        The skill is granted when the hero has reached the unlock level *and*
        owns the unique rare building weapon dropped by an elite mob.
        """
        if self.building_skill:
            return True
        weapon = self.get_building_weapon()
        if not building_skill_available(self.level, weapon is not None,
                                        self.building_unlock_level):
            return False
        self.building_skill = True
        logging.info(
            "Building skill unlocked at level %s (weapon level %s)",
            self.level, getattr(weapon, 'level', '?'),
        )
        if notify:
            if self.config.get("play_sounds", False):
                self.sound_building_unlock.play()
            if self.chat_box is not None:
                self.chat_box.add_message(
                    "SYSTEM",
                    f"Building skill unlocked! Wall builder level {self.building_level}. Press B.",
                )
        return True

    def equip_building_weapon(self):
        """Put the rare building weapon in a hand, unlocking the skill first."""
        return self.equip_construction_tool()

    def equip_construction_tool(self):
        """Equip the builder, replacing the weakest combat hand.

        The construction tool is a utility, not a combat upgrade, so it must
        not displace the strongest firearm.  Equal/identical hands default to
        the right hand.
        """
        if not self.refresh_building_skill():
            return False
        weapon = self.get_building_weapon()
        if weapon is None:
            return False
        if self.weapon_left == weapon.name or self.weapon_right == weapon.name:
            return True
        hand = self._weakest_combat_hand()
        self.set_weapon(weapon, hand)
        return True

    @staticmethod
    def _combat_weapon_power(weapon):
        """Comparable strength tuple used when choosing what to replace.

        Rank is the main progression indicator; damage-per-second and range
        break ties between weapons of the same rank.
        """
        if weapon is None:
            return (-1.0, -1.0, -1.0)
        try:
            rank = float(getattr(weapon, 'rank', 0.0))
        except (TypeError, ValueError):
            rank = 0.0
        try:
            damage = float(getattr(weapon, 'damage', 0.0))
        except (TypeError, ValueError):
            damage = 0.0
        try:
            cooldown = max(1e-3, float(getattr(weapon, 'cooldown', 0.1)))
        except (TypeError, ValueError):
            cooldown = 0.1
        try:
            ammo_range = float(getattr(weapon, 'ammo_range', 50.0))
        except (TypeError, ValueError):
            ammo_range = 50.0
        return (rank, damage / cooldown, ammo_range)

    def _weakest_combat_hand(self):
        left = self.lweapon
        right = self.rweapon
        if left is right or getattr(left, 'name', None) == getattr(right, 'name', None):
            return 'right'
        left_power = self._combat_weapon_power(left)
        right_power = self._combat_weapon_power(right)
        if left_power < right_power:
            return 'left'
        if right_power < left_power:
            return 'right'
        return 'right'

    def set_weapon(self, weapon, hand='right'):
        weapon.player = self
        if self.model is not None:
            self.model.change_model_weapon(weapon, hand)
        if hand == 'right':
            self.weapon_right = weapon.name
        else:
            self.weapon_left = weapon.name

    def pickup_weapon(self, weapon):
        result, msg = self.bag.add_weapon(weapon)
        if not result:
            #logging.debug(msg)
            return False
        weapon.player = self
        self.refresh_building_skill()
        if getattr(weapon, 'name', '') == 'builder':
            # A construction tool is a utility: replace the weakest hand
            # instead of the strongest combat weapon.  It stays in the bag
            # until the building skill is unlocked.
            if self.building_skill:
                self.equip_construction_tool()
            return True
        if self.lweapon.rank < weapon.rank:
            self.set_weapon(weapon, 'left')
        elif self.rweapon.rank < weapon.rank:
            self.set_weapon(weapon, 'right')
        return True

    def shoot(self, hand='right', position=0, direction=0, current_time=0):
        weapon = None
        if hand == 'right':
            weapon = self.bag.weapons.get(self.weapon_right, self.bag.default_weapon)
        else:
            weapon = self.bag.weapons.get(self.weapon_left, self.bag.default_weapon)
        if weapon is None:
            return None
        if getattr(weapon, 'requires_building_skill', False) and not self.building_skill:
            return None
        #logging.debug(f'Weapon {hand} {weapon}')
        ammo = weapon.shoot(position, direction, current_time)
        if ammo:
            if hand == 'right' and self.ammo_right > 0:
                self.ammo_right -= 1
            elif hand == 'left' and self.ammo_left > 0:
                self.ammo_left -= 1
        return ammo

    def update_portal_position(self, pos):
        self.portal_position = pos
        self.save()

    def take_damage(self, amount):
        self.life = max(0, self.life - amount)
        if self.life <= 0:
            # Optionally respawn or handle death
            pass

    def add_kill(self):
        self.killed_mobs += 1
        if self.killed_mobs % 10 == 0:
            if self.config.get("play_sounds", False):
                self.sound_level_up.play()
            self.level += 1
            self.serializer.update('player', ('level', 'killed_mobs'), (self.level, self.killed_mobs))
            if self.level >= self.hero_mutation_from_level:
                self.evolve_hero()
            # The building skill becomes available at level 30 *if* the rare
            # building weapon from an elite mob is already in the bag.
            self.refresh_building_skill()
            if (not self.building_skill and self.get_building_weapon() is None
                    and self.level >= self.building_unlock_level):
                # Make sure the required rare drop can actually be found even
                # if every nearby chunk predates the elite spawn milestone.
                mob_manager = getattr(self, 'mob_manager', None)
                if mob_manager is not None and hasattr(mob_manager, 'spawn_elite_near_player'):
                    mob_manager.spawn_elite_near_player()
                    if self.chat_box is not None:
                        self.chat_box.add_message(
                            "SYSTEM",
                            "An elite mob has appeared nearby. Kill it for the rare building drop.",
                        )
            if self.level > 1 and callable(self.change_rotation_handler):# start from this level camera.rotate_only_horizontal = False
                self.change_rotation_handler(False)

    def set_mob_manager(self, mob_manager):
        self.mob_manager = mob_manager

    def set_model(self, model):
        self.model = model
        if model is not None:
            self.sync_hero_model()

    def draw(self, view, proj, light_dir, light_intensity):
        self.model.draw((self.position[0], self.position[1] - self.height, self.position[2]), self.yaw, view, proj, light_dir, light_intensity)

    def jump(self):
        if self.grounded:
            self.vertical_velocity = self.jump_force
            self.grounded = False

    def update_physics(self, dt, terrain_func=get_height):
        self.vertical_velocity -= self.gravity * dt
        new_y = self.position[1] + self.vertical_velocity * dt
        ground_y = terrain_func(self.position[0], self.position[2])
        # Built walls are solid: their top is a walkable platform.  Only tops
        # at or below the pre-step feet are considered, otherwise a wall next
        # to the player would yank them up through its side.
        wall_manager = getattr(self, 'wall_manager', None)
        if wall_manager is not None:
            support = getattr(wall_manager, 'support_height_at', None)
            if callable(support):
                feet_before = self.position[1] - self.height
                top = support(self.position[0], self.position[2], feet_before)
                if top is not None and top > ground_y:
                    ground_y = top
        if new_y <= ground_y + self.height:
            new_y = ground_y + self.height
            self.vertical_velocity = 0.0
            self.grounded = True
        else:
            self.grounded = False
        pos_list = list(self.position)
        pos_list[1] = new_y
        self.position = tuple(pos_list)

    def set_chat_box(self, value):
        self.chat_box = value
