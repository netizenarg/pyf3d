import glfw
import logging
import math
import numpy
import random

_chunk_manager_ref = None

def set_chunk_manager_ref(chunk_manager):
    global _chunk_manager_ref
    _chunk_manager_ref = chunk_manager

def project_point(world_pos, view, proj, width, height):
    p = proj @ view @ numpy.append(world_pos, 1.0)
    if p[3] == 0:
        return -1, -1
    p /= p[3]
    x = (p[0] * 0.5 + 0.5) * width
    y = (1.0 - (p[1] * 0.5 + 0.5)) * height
    return int(x), int(y)

def get_height(x, z, is_network=False):
    if is_network and _chunk_manager_ref is not None:
        if _chunk_manager_ref.network_client.chunk_size is not None:
            phys_size = (_chunk_manager_ref.network_client.chunk_size - 1) * _chunk_manager_ref.network_client.chunk_spacing
        else:
            phys_size = (_chunk_manager_ref.chunk_size - 1) * _chunk_manager_ref.spacing
        cx = int(math.floor(x / phys_size))
        cz = int(math.floor(z / phys_size))
        key = (cx, cz)
        if key in _chunk_manager_ref.chunks:
            return _chunk_manager_ref.chunks[key].get_height_at(x, z)
    return (math.sin(x * 0.1) * math.cos(z * 0.1) +
            0.3 * math.sin(x * 0.3 + 1.2) +
            0.3 * math.cos(z * 0.3 + 2.4) +
            0.2 * math.sin((x * 0.6 + z * 0.4) * 0.8)) * 2.0 + 0.5

def _hash_coord(x: int, z: int, seed: int) -> float:
    h = (x * 374761393 + z * 668265263 + seed) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    h = (h * 0x85ebca6b) & 0xFFFFFFFF
    h = (h ^ (h >> 13)) & 0xFFFFFFFF
    h = (h * 0xc2b2ae35) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFFFFFF
    return (h & 0x7FFFFFFF) / 0x7FFFFFFF

def _smoothstep(t: float) -> float:
    return t * t * t * (t * (t * 6 - 15) + 10)

def get_height_seed(x: float, z: float, seed: int = 0) -> float:
    """Terrain height function. Uses 4 octaves of value noise."""
    def noise(ix: int, iz: int) -> float:
        return _hash_coord(ix, iz, seed)
    def interp(xx: float, zz: float) -> float:
        x0 = math.floor(xx)
        z0 = math.floor(zz)
        fx = xx - x0
        fz = zz - z0
        ux = _smoothstep(fx)
        uz = _smoothstep(fz)
        v00 = noise(x0, z0)
        v10 = noise(x0 + 1, z0)
        v01 = noise(x0, z0 + 1)
        v11 = noise(x0 + 1, z0 + 1)
        return (v00 * (1 - ux) + v10 * ux) * (1 - uz) + (v01 * (1 - ux) + v11 * ux) * uz
    h = 0.0
    freq = 0.02
    amp = 1.0
    for _ in range(4):
        h += interp(x * freq, z * freq) * amp
        freq *= 2
        amp *= 0.5
    return h * 12.0 - 2.0


class Camera:
    def __init__(self, player=None, yaw=0, mouse_sensitivity=1.0, movement_speed=10.0, mode=0,
                 house_manager=None, wall_manager=None):
        self.ai_active = False
        self.mode = mode  # 0 = first‑person, 1 = third‑person
        self.player = player
        self.position = numpy.array([self.player.position[0], self.player.position[1], self.player.position[2]])
        self.yaw = yaw
        self.pitch = 0.0
        self.distance = 9.0 # Third‑person distance from player
        self.height_offset = 5.0 # Vertical offset above the orbit point
        self.rotate_only_horizontal = True if self.player.level < 2 else False
        if self.mode == 1:
            self.pitch = 20.0
            self.rotate_only_horizontal = False
        self.front = numpy.array([0.0, 0.0, -1.0])
        self.up = numpy.array([0.0, 1.0, 0.0])
        self.right = numpy.array([1.0, 0.0, 0.0])
        self.mouse_sensitivity = mouse_sensitivity
        self.movement_speed = movement_speed
        self.house_manager = house_manager
        self.wall_manager = wall_manager
        if self.player is not None:
            # Lets systems that teleport the player (e.g. wall ejection) keep
            # the first-person camera in sync.
            self.player.camera = self
        self.update_vectors()
        self.adjust_height()

    def is_blocked(self, point):
        """Whether a point collides with a house or a built wall."""
        if self.house_manager is not None:
            body_height = float(getattr(self.player, 'height', 1.5))
            try:
                if self.house_manager.collides_with_point(
                        point, player_height=body_height):
                    return True
            except TypeError:
                # Older / stub house managers only accept the point.
                if self.house_manager.collides_with_point(point):
                    return True
        if self.wall_manager is not None:
            height = float(getattr(self.player, 'height', 1.5))
            if hasattr(self.wall_manager, 'collides_with_body'):
                if self.wall_manager.collides_with_body(
                        point[0], point[2], point[1] - height, height, 0.5):
                    return True
            elif self.wall_manager.collides_with_point(point):
                return True
        return False

    def change_rotation_horizontal(self, value):
        self.rotate_only_horizontal = value

    def update_vectors(self):
        front = numpy.array([
            math.cos(math.radians(self.yaw)) * math.cos(math.radians(self.pitch)),
            math.sin(math.radians(self.pitch)),
            math.sin(math.radians(self.yaw)) * math.cos(math.radians(self.pitch))
        ])
        self.front = front / numpy.linalg.norm(front)
        world_up = numpy.array([0.0, 1.0, 0.0])
        self.right = numpy.cross(self.front, world_up)
        if numpy.linalg.norm(self.right) < 0.001:
            self.right = numpy.array([1.0, 0.0, 0.0])
        else:
            self.right /= numpy.linalg.norm(self.right)
        self.up = numpy.cross(self.right, self.front)
        self.up /= numpy.linalg.norm(self.up)

    def set_mode(self, value=0):
        self.mode = value
        if self.mode == 1:
            self.rotate_only_horizontal = False
        else:
            self.rotate_only_horizontal = True if self.player.level < 2 else False
            self.pitch = 0.0
            self.up = numpy.array([0.0, 1.0, 0.0])
        self.update_vectors()

    def adjust_height(self):
        ground_y = get_height(self.position[0], self.position[2])
        if self.mode == 1:
            self.position[1] = ground_y + self.player.height + self.distance + self.height_offset
        else:
            self.position[1] = ground_y + self.player.height

    def process_mouse(self, dx, dy):
        self.yaw += dx * self.mouse_sensitivity
        if not self.rotate_only_horizontal:
            self.pitch += dy * self.mouse_sensitivity
            if self.mode == 1:
                if self.pitch > 80.0:
                    self.pitch = 80.0
                if self.pitch < 10.0:
                    self.pitch = 10.0
            else:
                if self.pitch > 89.0:
                    self.pitch = 89.0
                if self.pitch < -89.0:
                    self.pitch = -89.0
        if self.rotate_only_horizontal:
            self.pitch = 0.0
        self.update_vectors()

    def process_keyboard(self, keys, dt, forward=None, speed_multiplier=1.0):
        speed = self.movement_speed * dt * speed_multiplier

        # The auto-play agent drives movement with a world-space analog vector,
        # which yields smooth orbiting/kiting instead of binary key stepping.
        ai_move = getattr(self.player, 'ai_move', None) if self.ai_active else None
        if ai_move is not None:
            move = numpy.array([ai_move[0], 0.0, ai_move[1]], dtype=float)
            length = numpy.linalg.norm(move)
            if length > 1.0:
                move /= length
        elif self.mode == 1:  # Third person: move the player relative to camera
            base_forward = forward if forward is not None else numpy.array([0.0, 0.0, -1.0])
            cam_right = numpy.cross(base_forward, numpy.array([0.0, 1.0, 0.0]))
            cam_right_len = numpy.linalg.norm(cam_right)
            if cam_right_len > 0.0:
                cam_right /= cam_right_len
            move_dir_forward = base_forward
            move_dir_right = cam_right
            if self.ai_active:  # legacy fallback: use the player's own axes
                player_forward = numpy.array([math.sin(self.player.yaw), 0.0, math.cos(self.player.yaw)])
                player_right = numpy.array([player_forward[2], 0.0, -player_forward[0]])
                move_dir_forward = player_forward
                move_dir_right = player_right
            move = numpy.array([0.0, 0.0, 0.0])
            if self.player.movement.get('w', False):
                move += move_dir_forward
            if self.player.movement.get('s', False):
                move -= move_dir_forward
            if self.player.movement.get('a', False):
                move -= move_dir_right
            if self.player.movement.get('d', False):
                move += move_dir_right
            if keys.get(glfw.KEY_W, False):
                move += base_forward
            if keys.get(glfw.KEY_S, False):
                move -= base_forward
            if keys.get(glfw.KEY_A, False):
                move -= cam_right
            if keys.get(glfw.KEY_D, False):
                move += cam_right
            if numpy.linalg.norm(move) > 0.0:
                move = move / numpy.linalg.norm(move)
        else:  # First person: move the camera, the player follows
            move = numpy.array([0.0, 0.0, 0.0])
            if self.player.movement.get('w', False) or keys.get(glfw.KEY_W, False):
                move += self.front
            if self.player.movement.get('s', False) or keys.get(glfw.KEY_S, False):
                move -= self.front
            if self.player.movement.get('a', False) or keys.get(glfw.KEY_A, False):
                move -= self.right
            if self.player.movement.get('d', False) or keys.get(glfw.KEY_D, False):
                move += self.right

        origin = self.position if self.mode == 0 else self.player.position
        new_pos = numpy.array(origin) + move * speed
        new_pos[1] = origin[1]  # keep Y: physics updates it afterwards

        # Swept wall collision: subdivides the motion and slides along the
        # wall, so a laggy frame can never tunnel the player through a slab.
        # The full body (feet to head) is used, not just the eye point, so a
        # jumping player cannot enter a wall until their feet clear its top.
        if self.wall_manager is not None:
            body_resolver = getattr(self.wall_manager, 'resolve_body_movement', None)
            if callable(body_resolver):
                new_pos = body_resolver(origin, new_pos, 0.5,
                                        float(getattr(self.player, 'height', 1.5)))
            elif hasattr(self.wall_manager, 'resolve_movement'):
                new_pos = self.wall_manager.resolve_movement(origin, new_pos, 0.5)

        # Swept, sliding collision around the round huts.  The walls are a
        # hollow ring with a doorway gap, so the player can walk in and out
        # only through the front door.  Auto-play also gets a small tangent
        # assist that steers a blocked straight-line move toward that door.
        if self.house_manager is not None:
            house_resolver = getattr(
                self.house_manager, 'resolve_body_movement', None)
            if callable(house_resolver):
                player_height = float(getattr(self.player, 'height', 1.5))
                ai_goal = (getattr(self.player, 'ai_goal', None)
                           if self.ai_active else None)
                try:
                    new_pos = house_resolver(
                        origin, new_pos, 0.5, player_height,
                        door_assist=bool(self.ai_active), goal=ai_goal)
                except TypeError:
                    new_pos = house_resolver(
                        origin, new_pos, 0.5, player_height,
                        door_assist=bool(self.ai_active))

        # Collision resolution with houses and built walls (horizontal sliding only)
        if self.is_blocked(new_pos):
            resolved = False
            test_pos = numpy.array(origin)
            test_pos[0] = new_pos[0]
            if not self.is_blocked(test_pos):
                new_pos = test_pos
                resolved = True
            else:
                test_pos = numpy.array(origin)
                test_pos[2] = new_pos[2]
                if not self.is_blocked(test_pos):
                    new_pos = test_pos
                    resolved = True
            if not resolved:
                new_pos = numpy.array(origin)

        if self.mode == 0:
            self.position = new_pos
            self.player.position = (new_pos[0], new_pos[1], new_pos[2])
        else:
            self.player.position = tuple(new_pos)

    def refocus_third_person(self):
        """Recompute the third-person view after external input (auto-play).

        The agent turns the player inside its own update, after ``update()``
        already produced a view matrix.  Calling this keeps the camera glued
        behind the player on the same frame instead of lagging one frame.
        """
        if self.mode != 1:
            return None
        self.yaw = math.degrees(self.player.yaw)
        forward = numpy.array([math.sin(self.player.yaw), 0.0, math.cos(self.player.yaw)])
        cam_pos = numpy.array(self.player.position) - forward * self.distance
        cam_pos[1] += self.height_offset
        ground_y = get_height(cam_pos[0], cam_pos[2])
        if cam_pos[1] < ground_y + 0.5:
            cam_pos[1] = ground_y + 0.5
        self.position = cam_pos
        return self.look_at(cam_pos, numpy.array(self.player.position),
                            numpy.array([0.0, 1.0, 0.0]))

    def get_view_matrix(self):
        f = self.front
        u = self.up
        s = self.right
        pos = self.position
        view = numpy.eye(4)
        view[0, 0] = s[0]
        view[0, 1] = s[1]
        view[0, 2] = s[2]
        view[1, 0] = u[0]
        view[1, 1] = u[1]
        view[1, 2] = u[2]
        view[2, 0] = -f[0]
        view[2, 1] = -f[1]
        view[2, 2] = -f[2]
        view[0, 3] = -numpy.dot(s, pos)
        view[1, 3] = -numpy.dot(u, pos)
        view[2, 3] = numpy.dot(f, pos)
        return view

    def look_at(self, eye, target, up):
        f = target - eye
        f = f / numpy.linalg.norm(f)
        s = numpy.cross(f, up)
        s = s / numpy.linalg.norm(s)
        u = numpy.cross(s, f)
        view = numpy.eye(4)
        view[0,0] = s[0]; view[0,1] = s[1]; view[0,2] = s[2]; view[0,3] = -numpy.dot(s, eye)
        view[1,0] = u[0]; view[1,1] = u[1]; view[1,2] = u[2]; view[1,3] = -numpy.dot(u, eye)
        view[2,0] = -f[0]; view[2,1] = -f[1]; view[2,2] = -f[2]; view[2,3] = numpy.dot(f, eye)
        view[3,3] = 1.0
        return view

    def get_target_position(self, x=None, z=None):
        if x is None:
            x = random.uniform(self.position[0] - 50, self.position[0] + 50)
        if z is None:
            z = random.uniform(self.position[2] - 50, self.position[2] + 50)
        y = get_height(x, z)
        return numpy.array([x, y, z])

    def update(self, keys, dt, speed_multiplier=1.0, ai_active=False):
        if self.ai_active != ai_active:
            self.ai_active = ai_active
        view, forward = None, None
        if self.mode == 1:
            if self.ai_active:
                self.yaw = math.degrees(self.player.yaw)
                self.pitch = 20.0
                self.update_vectors()
            yaw_rad = math.radians(self.yaw)
            pitch_rad = math.radians(self.pitch)
            cam_dir = numpy.array([
                math.cos(yaw_rad) * math.cos(pitch_rad),
                math.sin(pitch_rad),
                math.sin(yaw_rad) * math.cos(pitch_rad)
            ])
            cam_pos = 0
            if self.ai_active:
                forward_vec = numpy.array([math.sin(self.player.yaw), 0.0, math.cos(self.player.yaw)])
                cam_pos = numpy.array(self.player.position) - forward_vec * self.distance
            else:
                cam_pos = numpy.array(self.player.position) + cam_dir * self.distance
            cam_pos[1] += self.height_offset
            # Clamp to ground
            ground_y = get_height(cam_pos[0], cam_pos[2])
            if cam_pos[1] < ground_y + 0.5:
                cam_pos[1] = ground_y + 0.5
            self.position = cam_pos
            view = self.look_at(cam_pos, numpy.array(self.player.position), numpy.array([0, 1, 0]))
            # Horizontal direction for movement
            cam_dir_horiz = numpy.array([cam_dir[0], 0.0, cam_dir[2]])
            if numpy.linalg.norm(cam_dir_horiz) > 0:
                cam_dir_horiz /= numpy.linalg.norm(cam_dir_horiz)
            forward = -cam_dir_horiz
            self.process_keyboard(keys, dt, forward, speed_multiplier)
            self.player.update_physics(dt, get_height)
        else: # First‑person: camera moves itself, player follows
            self.process_keyboard(keys, dt, speed_multiplier=speed_multiplier)
            self.player.update_physics(dt, get_height)
            ground_y = get_height(self.position[0], self.position[2])
            self.position[1] = self.player.position[1]
            view = self.get_view_matrix()
        return view, forward
