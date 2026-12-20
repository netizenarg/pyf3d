import numpy
from OpenGL.GL import *


class Loot:
    """Base class for pickups lying on the ground.

    Every mob drop starts with a countdown (``lifetime``, 180 seconds by
    default).  While the item is still lying in the world the countdown is
    decremented; the last seconds are shown as a damaged/shaking state.  When
    it reaches ``0`` the item expires.  A successful pickup stops the countdown
    and sets it to ``-1`` so the item can never expire while it is owned by the
    player.
    """

    DEFAULT_LIFETIME = 180.0
    #: Seconds remaining when the item starts visibly shaking ("damaged").
    DAMAGE_WARNING_TIME = 15.0
    #: Special lifetime value meaning "timer stopped by pickup".
    STOPPED_LIFETIME = -1.0

    def __init__(self, position, pickup_timer=0.5, active=True, lifetime=None):
        self.position = numpy.array(position, dtype=float)
        self.pickup_timer = float(pickup_timer)
        self.active = bool(active)
        self.pickupable = True
        # ``None`` means "use the default"; a LootManager may override this
        # with the configured world lifetime.
        self.lifetime = (self.DEFAULT_LIFETIME if lifetime is None
                         else float(lifetime))
        self.uses_default_lifetime = lifetime is None
        self.damaged = False
        self.damage_phase = 0.0
        self.shake_offset = numpy.zeros(3, dtype=float)

    def set_lifetime(self, seconds):
        """Set a new expiry countdown (negative values stop the timer)."""
        self.lifetime = float(seconds)
        self.uses_default_lifetime = False
        self.damaged = False
        self.damage_phase = 0.0
        self.shake_offset.fill(0.0)

    def stop_lifetime(self):
        """Stop the countdown and mark the item as picked up (timer = -1)."""
        self.set_lifetime(self.STOPPED_LIFETIME)

    def is_expired(self):
        return self.lifetime == 0.0

    def _update_damage_state(self, dt):
        if 0.0 < self.lifetime <= self.DAMAGE_WARNING_TIME:
            self.damaged = True
            self.damage_phase += dt
            # Shake more strongly the closer the item is to expiring.
            progress = 1.0 - self.lifetime / self.DAMAGE_WARNING_TIME
            amplitude = 0.012 + 0.04 * progress
            self.shake_offset[0] = numpy.sin(self.damage_phase * 31.0) * amplitude
            self.shake_offset[1] = 0.0
            self.shake_offset[2] = numpy.cos(self.damage_phase * 37.0) * amplitude
        else:
            self.damaged = False
            self.shake_offset.fill(0.0)

    def update(self, dt):
        if self.pickup_timer > 0:
            self.pickup_timer -= dt
        if self.lifetime > 0:
            self.lifetime -= dt
            if self.lifetime <= 0:
                self.lifetime = 0.0
        self._update_damage_state(dt)

    def on_pickup(self, player):
        raise NotImplementedError

    def on_expire(self):
        """Hook for items that leave something behind when they expire.

        By default an expired drop simply disappears.  Health boxes override
        this to turn into a decorative beauty item.
        """
        if (getattr(self, 'beauty_remains', False)
                or getattr(self, 'loot_kind', '') == 'health'):
            # Imported lazily so the core loot base has no dependency on the
            # decorative models (and so the two modules do not import each
            # other at load time).
            from beauty import spawn_random_beauty
            return spawn_random_beauty(self.position)
        return None

    def draw(self, view, proj):
        raise NotImplementedError

    def get_model_matrix(self):
        mat = numpy.eye(4, dtype=numpy.float32)
        offset = getattr(self, 'shake_offset', None)
        if offset is None:
            offset = (0.0, 0.0, 0.0)
        mat[0, 3] = self.position[0] + offset[0]
        mat[1, 3] = self.position[1] + offset[1]
        mat[2, 3] = self.position[2] + offset[2]
        return mat


class LootManager:
    _instance = None

    def __init__(self, lifetime=None):
        self.loot_items = []
        if lifetime is None:
            lifetime = Loot.DEFAULT_LIFETIME
        try:
            self.lifetime = max(0.0, float(lifetime))
        except (TypeError, ValueError):
            self.lifetime = Loot.DEFAULT_LIFETIME

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def add_loot(self, loot):
        if getattr(loot, 'uses_default_lifetime', False):
            loot.set_lifetime(self.lifetime)
        self.loot_items.append(loot)

    def remove_loot(self, loot):
        try:
            self.loot_items.remove(loot)
        except ValueError:
            pass

    def remove_in_area(self, wall):
        """Remove every dropped item/decoration overlapping the wall footprint."""
        if wall is None:
            return 0
        removed = 0
        for loot in list(self.loot_items):
            position = getattr(loot, 'position', None)
            if position is None:
                continue
            margin = max(0.25, float(getattr(loot, 'size', 0.6)) * 0.5)
            if wall.overlaps_footprint(position[0], position[2], margin=margin):
                self.remove_loot(loot)
                removed += 1
        return removed

    def update(self, player, dt):
        for loot in self.loot_items[:]:
            loot.update(dt)

            if loot.is_expired():
                # Remove the drop, and let it leave a replacement behind if
                # its type asks for one (health boxes become beauty items).
                replacement = None
                on_expire = getattr(loot, 'on_expire', None)
                if callable(on_expire):
                    replacement = on_expire()
                self.remove_loot(loot)
                if replacement is not None:
                    self.add_loot(replacement)
                continue

            if not getattr(loot, 'pickupable', True):
                continue
            if loot.pickup_timer > 0:
                continue
            # Only horizontal distance matters (ignore y)
            dx = loot.position[0] - player.position[0]
            dz = loot.position[2] - player.position[2]
            if dx*dx + dz*dz < 1.0:   # 1.0 unit horizontal radius
                if loot.on_pickup(player):
                    # The item is now owned by the player: stop its countdown
                    # and reset the timer to -1 so it can never expire.
                    if hasattr(loot, 'stop_lifetime'):
                        loot.stop_lifetime()
                    self.remove_loot(loot)

    def draw(self, view, proj):
        for loot in self.loot_items:
            loot.draw(view, proj)
