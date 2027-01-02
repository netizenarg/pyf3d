#!/usr/bin/env python3

TARGET_COUNT = 10
NEAR = 0.1
FAR = 1000.0

class Screen:
    width = 1280
    height = 720
    @property
    def aspect(self):
        return self.width / self.height
screen = Screen()

from logger import logging, setup_logging

import ctypes
import math
import os
import random
import sys
import time

import numpy
import glfw
from OpenGL.GL import *

from shaders.shader import Shader
from shaders.terrain_shdr import VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC, CROSSHAIR_VERT_SRC, CROSSHAIR_FRAG_SRC

from bbox import BoundingBox
from camera import get_height, project_point
from capture import VideoRecorder, capture_screenshot, read_framebuffer, mux_audio
from config import Config

from media.audio import Audio
from media.audio_capture import AudioRecorder
from media.rock import Rock
from media.rocknroll import RockAndRoll
from media.jazz import Jazz
from media.classic import Classic
from media.nocturne import Nocturne
from media.track01 import Track01
from media.track02 import Track02
from media.track03 import Track03
from media.track04 import Track04
from media.track05 import Track05
from media.track06 import Track06
from media.track07 import Track07
from media.album import Album
from media.sounds import Sound

from network.client import NetworkClient

from gui.login import show_login_dialog
from gui.msgbox import MessageBox
from gui.settings import DialogSettings
from gui.portals import DialogPortals
from gui.stats import StatsPanel
from gui.fps import FPSOverlay
from gui.compass import Compass
from gui.chat_box import ChatBox
from gui.recording_indicator import RecordingIndicator

from camera import Camera
from chunks import ChunkManager
from stones import StoneManager
from trees import TreeManager
from portal import PortalManager
from house import HouseManager, HOUSE_ROOF_HEIGHT
from building import WallManager
from shrubs import ShrubManager
from grass import GrassManager
from water import WaterManager
from springs import SpringManager
from waterfall import WaterfallManager
from target import Target
from sky import Sky
from health import HealthManager
from mobs import get_aimed_mob, MobManager
from weapon import BaseAmmo, Ammo, Weapon
from loot import LootManager

from player import Player
from player_model import PlayerModel
from player_ai import PlayerAI
from remote_player import RemotePlayer
from health_bar import HealthBar
from text_renderer import TextRenderer


def compute_projection(width, height):
    proj = numpy.zeros((4, 4), dtype=numpy.float32)
    aspect = width / height
    fov_rad = math.radians(75.0)
    proj[0, 0] = 1.0 / (math.tan(fov_rad / 2.0) * aspect)
    proj[1, 1] = 1.0 / math.tan(fov_rad / 2.0)
    proj[2, 2] = -(FAR + NEAR) / (FAR - NEAR)
    proj[2, 3] = -(2.0 * FAR * NEAR) / (FAR - NEAR)
    proj[3, 2] = -1.0
    return proj


def generate_window_icon():
    icon_size = 16
    pixels = [[[0, 0, 0, 0] for _ in range(icon_size)] for _ in range(icon_size)]
    for y in range(icon_size):
        for x in range(icon_size):
            pixels[y][x] = [30, 30, 80, 255]
    for y in range(4, 13):
        for x in range(4, 13):
            if y == 4 or x == 4 or (y == 8 and x <= 10):
                pixels[y][x] = [255, 255, 255, 255]
    return (icon_size, icon_size, pixels)


def run_game():

    return_command = 'quit'

    if not glfw.init():
        sys.exit("Failed to initialize GLFW")

    config = Config.load()

    setup_logging(config.get('log_config', {}))
    logging.debug(f"===START APPLICATION===")

    #db_path = config.get("db_path", "data.db")
    network_mode = config.get("network_mode", False)
    server_host = config.get("server_host", "localhost")
    server_port = config.get("server_port", 9999)
    login = config.get("login", "player1")
    password = config.get("password", "")
    mouse_sensitivity = config.get("mouse_sensitivity", 1.0)
    movement_speed = config.get("movement_speed", 10.0)
    jump_force = config.get("jump_force", 8.0)
    gravity = config.get("gravity", 20.0)
    player_height = config.get("player_height", 1.5)
    auto_play = config.get("auto_play", False)
    terrain_spacing = config.get("terrain_spacing", 1.0)
    chunk_size = config.get("chunk_size", 16.0)
    load_radius = config.get("load_radius", 1)
    cloud_count_per_chunk = config.get("cloud_count_per_chunk", 2)
    day_duration = config.get("day_duration", 60.0)
    star_count = config.get("star_count", 500)
    snow_count = config.get("snow_count", 500)
    snow_draw = config.get("snow_draw", False)
    draw_stats = config.get("draw_stats", True)
    draw_compass = config.get("draw_compass", False)
    compass_scale = config.get("compass_scale", 1.0)
    spawn_mode = config.get("spawn_mode", "saved")
    random_range = config.get("random_spawn_range", 500)
    camera_mode = config.get("camera_mode", 0)
    draw_fog = config.get("draw_fog", False)
    screenshot_dir = config.get("screenshots_dir") or "../../screenshots"
    streamings_dir = config.get("streamings_dir") or "/home/fir/Videos"
    ffmpeg_path = config.get("ffmpeg_path") or "ffmpeg"
    ffmpeg_params = config.get("ffmpeg_params", [])
    fog_color = numpy.array(config.get("fog_color", [0.1, 0.2, 0.3]))
    house_probability = config.get("house_probability", 0.5)   # approximate number of houses to spawn
    water_probability = config.get("water_probability", 0.48)
    spring_probability = config.get("spring_probability", 0.38)
    waterfall_area_probability = config.get("waterfall_area_probability", 0.035)
    # Compute physical distance to furthest loaded chunk corner
    max_visible_dist = (chunk_size - 1) * (load_radius + 0.5)
    fog_start = max_visible_dist * 0.6   # 13.5
    fog_end = max_visible_dist * 0.9     # 20.25

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)

    window = glfw.create_window(screen.width, screen.height, "3D Shooter - Infinite Terrain", None, None)
    if not window:
        glfw.terminate()
        sys.exit("Failed to create window")
    if glfw.get_platform() != glfw.PLATFORM_WAYLAND:
        glfw.set_window_icon(window, 1, [generate_window_icon()])

    glfw.make_context_current(window)
    glViewport(0, 0, screen.width, screen.height)
    glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED)
    glEnable(GL_DEPTH_TEST)

    player = Player(config, name=login, height=player_height, speed=movement_speed, jump_force=jump_force, gravity=gravity)

    remote_players = {}  # player_id -> RemotePlayer
    health_bar = HealthBar()
    text_renderer = TextRenderer(screen.width, screen.height)
    network_client = None
    server_url = "localhost:9999"
    login_cancelled = False

    if network_mode:
        if config.get("auto_network_connection", False) and login:
            logging.info("Auto network connection enabled; skipping login dialog")
            result = (login, password)
        else:
            result = show_login_dialog(window, screen.width, screen.height, login, password)
        if result is None:
            login_cancelled = True
            network_mode = False
            logging.info("Login cancelled, switching to local mode")
        else:
            player.name, password = result
            config["login"] = player.name
            config["password"] = password
            Config.save(config)
            protocol = config.get("protocol", "binary")
            match protocol:
                case 'binary':
                    server_url = f'{server_host}:{server_port}'
                case 'websocket':
                    server_url = f'ws://{server_host}:{server_port}/game'
            logging.info(f'Connect will to: {server_url}')
            logging.info(f'Protocol type: {protocol}')
            logging.info(f'Player login: {player.name}')
            #logging.debug(f'Player password: {password}')
            try:
                network_client = NetworkClient(server_url, protocol, player, password)
            except Exception as err:
                logging.error(f"Failed to create network client: {err}")
                network_mode = False
                network_client = None
            else:
                logging.info(f"NetworkClient running...")
                network_client.set_chat_callback(lambda sender, msg, ts: chat_box.add_message(sender, msg, ts))
        if not login_cancelled:
            glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED)

    if spawn_mode == "random":
        rand_x = random.uniform(-random_range, random_range)
        rand_z = random.uniform(-random_range, random_range)
        rand_y = get_height(rand_x, rand_z) + player.height
        player.position = (rand_x, rand_y, rand_z)
    elif spawn_mode == "portal":
        if player.portal_position != (0.0, 0.0, 0.0):
            player.position = player.portal_position
        else:
            if player.position == (0.0, 0.0, 0.0):
                rand_x = random.uniform(-random_range, random_range)
                rand_z = random.uniform(-random_range, random_range)
                rand_y = get_height(rand_x, rand_z) + player.height
                player.position = (rand_x, rand_y, rand_z)

    music_album = Album()
    music_album.add(Rock())
    music_album.add(RockAndRoll())
    music_album.add(Jazz())
    music_album.add(Classic())
    music_album.add(Nocturne())
    music_album.add(Track01())
    music_album.add(Track02())
    music_album.add(Track03())
    music_album.add(Track04())
    music_album.add(Track05())
    music_album.add(Track06())
    music_album.add(Track07())
    music_album.set_volume(config.get("music_volume", 1.0))
    Sound.master_volume = max(0.0, min(1.0, config.get("sounds_volume", 1.0)))
    logging.debug(f'Album is done {glfw.get_time()}')

    bounding_box = BoundingBox()

    if network_mode and network_client:
        # In network mode the server owns the world parameters. The
        # chunk_params message is sent right after authentication; if the
        # local ChunkManager does not exist yet it would otherwise be
        # ignored and the client would use its local config grid (e.g. 16)
        # while the server answers on its own grid (32), leaving terrain
        # missing or offset. Wait briefly and adopt the server values.
        wait_deadline = time.time() + 3.0
        while (time.time() < wait_deadline
               and network_client.is_connected()
               and not network_client.pending_chunk_size):
            time.sleep(0.02)
        if network_client.pending_chunk_size:
            chunk_size = network_client.pending_chunk_size
            if network_client.pending_chunk_spacing:
                terrain_spacing = network_client.pending_chunk_spacing
            max_visible_dist = (chunk_size - 1) * (load_radius + 0.5)
            fog_start = max_visible_dist * 0.6
            fog_end = max_visible_dist * 0.9
            logging.info(
                "Using server chunk params: size=%s spacing=%s",
                chunk_size, terrain_spacing,
            )

    chunk_manager = ChunkManager(
        chunk_size=chunk_size,
        load_radius=load_radius,
        spacing=terrain_spacing,
        player=player,
        network_mode=network_mode,
        network_client=network_client
    )

    sky = Sky(chunk_manager,
              cloud_count_per_chunk=cloud_count_per_chunk,
              star_count=star_count,
              snow_count=snow_count,
              snow_draw=snow_draw,
              day_duration=day_duration,
              draw_fog=draw_fog,
              fog_color=fog_color,
              fog_start=fog_start,
              fog_end=fog_end)

    feature_fog_start = fog_start if draw_fog else 1e9
    feature_fog_end = fog_end if draw_fog else 2e9

    stone_manager = StoneManager(
        chunk_manager,
        chunk_size=chunk_size,
        spacing=terrain_spacing,
        fog_color=fog_color,
        fog_start=feature_fog_start,
        fog_end=feature_fog_end,
    )

    tree_manager = TreeManager(
        chunk_manager,
        chunk_size=chunk_size,
        spacing=terrain_spacing,
        fog_color=fog_color,
        fog_start=feature_fog_start,
        fog_end=feature_fog_end,
    )

    portal_manager = PortalManager(chunk_manager)

    house_manager = HouseManager(
        chunk_manager,
        chunk_size=chunk_size,
        spacing=terrain_spacing,
        house_probability=house_probability
    )

    water_manager = WaterManager(
        chunk_manager,
        probability=water_probability,
        fog_color=fog_color,
        fog_start=feature_fog_start,
        fog_end=feature_fog_end,
    )
    spring_manager = SpringManager(
        chunk_manager,
        probability=spring_probability,
        fog_color=fog_color,
        fog_start=feature_fog_start,
        fog_end=feature_fog_end,
    )
    waterfall_manager = WaterfallManager(
        chunk_manager,
        origin=(player.position[0], player.position[2]),
        extra_probability=waterfall_area_probability,
        fog_color=fog_color,
        fog_start=feature_fog_start,
        fog_end=feature_fog_end,
    )
    shrub_manager = ShrubManager(
        chunk_manager,
        fog_color=fog_color,
        fog_start=feature_fog_start,
        fog_end=feature_fog_end,
    )
    grass_manager = GrassManager(
        chunk_manager,
        fog_color=fog_color,
        fog_start=feature_fog_start,
        fog_end=feature_fog_end,
    )

    building_manager = WallManager(player, house_manager=house_manager, config=config)
    player.wall_manager = building_manager
    # Let decorative managers skip objects that already sit inside a saved wall.
    tree_manager.wall_manager = building_manager
    stone_manager.wall_manager = building_manager
    shrub_manager.wall_manager = building_manager
    grass_manager.wall_manager = building_manager
    water_manager.wall_manager = building_manager
    spring_manager.wall_manager = building_manager

    # Feature managers avoid each other.  WaterfallManager owns the home
    # chunk around the spawn point, so the smaller water features and huts
    # leave that chunk to the rocky waterfall landmark.
    reserved = set(waterfall_manager.exclude_chunks)
    water_manager.exclude_chunks = set(reserved)
    spring_manager.exclude_chunks = set(reserved)
    house_manager.exclude_chunks = set(reserved)
    water_manager.avoid_managers = (spring_manager, waterfall_manager)
    spring_manager.avoid_managers = (water_manager, waterfall_manager)
    waterfall_manager.avoid_managers = (water_manager, spring_manager)
    house_manager.avoid_managers = (water_manager, spring_manager, waterfall_manager)
    shrub_manager.avoid_managers = (
        water_manager, spring_manager, waterfall_manager, house_manager)
    grass_manager.avoid_managers = (
        water_manager, spring_manager, waterfall_manager, house_manager)
    tree_manager.avoid_managers = (
        water_manager, spring_manager, waterfall_manager, house_manager)
    stone_manager.avoid_managers = (
        water_manager, spring_manager, waterfall_manager, house_manager)
    tree_manager.waterfall_manager = waterfall_manager
    stone_manager.waterfall_manager = waterfall_manager

    health_manager = HealthManager(player, chunk_manager,
                                chunk_size=chunk_size, spacing=terrain_spacing)
    health_manager.wall_manager = building_manager

    loot_manager = LootManager(lifetime=config.get("loot_lifetime", 180.0))

    mob_manager = MobManager(player, chunk_manager,
                             chunk_size=chunk_size,
                             spacing=terrain_spacing,
                             loot_manager=loot_manager,
                             house_manager=house_manager,
                             building_manager=building_manager)
    player.set_mob_manager(mob_manager)

    # A newly built wall clears its footprint: trees, rocks, pickups and
    # decorations are removed, and any player/mob inside is pushed out.
    building_manager.set_world_managers(
        tree_manager=tree_manager,
        stone_manager=stone_manager,
        shrub_manager=shrub_manager,
        grass_manager=grass_manager,
        health_manager=health_manager,
        loot_manager=loot_manager,
        mob_manager=mob_manager,
        remote_players_getter=lambda: remote_players,
    )
    # Restored walls can eject the player from a stale spawn slab; remove any
    # remaining parasitic cluster and use the final position as the spawn
    # point that clears nearby mobs.
    building_manager.clear_spawn_walls()
    mob_manager.spawn_position = numpy.array(player.position, dtype=float)

    shader_3d = Shader(VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC)
    shader_crosshair = Shader(CROSSHAIR_VERT_SRC, CROSSHAIR_FRAG_SRC)

    player_model = PlayerModel()
    player.set_model(player_model)

    camera = Camera(player=player, mode=camera_mode,
                    mouse_sensitivity=mouse_sensitivity,
                    movement_speed=movement_speed,
                    house_manager=house_manager,
                    wall_manager=building_manager)

    def change_rotation_handler(value):
        camera.rotate_only_horizontal = value

    player.change_rotation_handler = change_rotation_handler

    targets = []
    for _ in range(TARGET_COUNT):
        x = random.uniform(-50, 50)
        z = random.uniform(-50, 50)
        targets.append(Target(camera.get_target_position(x, z)))

    proj = compute_projection(screen.width, screen.height)

    crosshair_verts = numpy.array([-10.0, 0.0, 10.0, 0.0, 0.0, -10.0, 0.0, 10.0], dtype=numpy.float32)
    crosshair_vao = glGenVertexArrays(1)
    crosshair_vbo = glGenBuffers(1)
    glBindVertexArray(crosshair_vao)
    glBindBuffer(GL_ARRAY_BUFFER, crosshair_vbo)
    glBufferData(GL_ARRAY_BUFFER, crosshair_verts.nbytes, crosshair_verts, GL_STATIC_DRAW)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, ctypes.c_void_p(0))
    glEnableVertexAttribArray(0)
    glBindVertexArray(0)

    BaseAmmo.init_geometry()
    Ammo.init_geometry()
    weapon = Weapon(damage=25, ammo_speed=35.0, ammo_range=60.0, cooldown=0.3)
    player.bag.add_weapon(weapon)   # register the gun so Player.shoot() can find it
    player.set_weapon(weapon)
    ammo_list = [] # Create a list for active ammo

    player_ai = PlayerAI(player, camera, mob_manager, health_manager, loot_manager, weapon,
                         auto_play, house_manager=house_manager, config=config,
                         terrain_func=get_height, wall_manager=building_manager)
    player_ai.set_ammo_list(ammo_list)

    chat_box = ChatBox(screen.width, screen.height, network_client, config.get("show_chat", True))
    player.set_chat_box(chat_box)

    compass = Compass(screen.width, screen.height, camera, draw_compass, compass_scale)
    stats_panel = StatsPanel(screen.width, screen.height, player, draw_stats)
    fps_overlay = FPSOverlay(screen.width, screen.height, config.get("show_fps", False))
    recording_indicator = RecordingIndicator(screen.width, screen.height)
    dialog_settings = DialogSettings(window, screen.width, screen.height, config, camera,
                                     player, stats_panel, fps_overlay, compass, player_ai, music_album)
    dialog_portals = DialogPortals(window, screen.width, screen.height, player, camera)

    def resize_callback(window, width, height):
        nonlocal proj
        screen.width = width
        screen.height = height
        glViewport(0, 0, width, height)
        stats_panel.resize(width, height)
        compass.resize(width, height)
        recording_indicator.resize(width, height)
        dialog_settings.resize(width, height)
        proj = compute_projection(width, height)
        text_renderer.resize(width, height)
        chat_box.resize(width, height)

    glfw.set_window_size_callback(window, resize_callback)

    keys = {}
    screenshot_requested = False
    video_toggle_requested = False
    video_recorder = VideoRecorder(ffmpeg=ffmpeg_path, extra_params=ffmpeg_params)
    audio_recorder = AudioRecorder()

    def start_video_recording():
        audio_path = audio_recorder.start()
        try:
            video_path = video_recorder.start(streamings_dir, screen.width, screen.height)
        except Exception:
            audio_recorder.stop()
            try:
                os.unlink(audio_path)
            except OSError:
                pass
            raise
        Audio.set_capture_sink(audio_recorder)
        return video_path

    def stop_video_recording():
        Audio.set_capture_sink(None)
        audio_path = audio_recorder.stop() if audio_recorder.is_recording else None
        video_path = video_recorder.stop()
        if video_path and audio_path:
            mux_audio(video_path, audio_path, ffmpeg=ffmpeg_path)
        elif audio_path:
            try:
                os.unlink(audio_path)
            except OSError:
                pass
        return video_path

    def char_callback(window, codepoint):
        char = chr(codepoint)
        if dialog_settings.active:
            if dialog_settings.handle_key(0, char):
                return
        if chat_box.focus_captured:
            chat_box.handle_key(0, char)

    glfw.set_char_callback(window, char_callback)

    def scroll_callback(window, xoffset, yoffset):
        dialog_portals.handle_scroll(xoffset, yoffset)
    glfw.set_scroll_callback(window, scroll_callback)

    def key_callback(window, key, scancode, action, mods):
        nonlocal screenshot_requested, video_toggle_requested
        if dialog_settings.active:
            if dialog_settings.handle_key(key, ''):
                return
        if chat_box.focus_captured:
            if action == glfw.PRESS:
                chat_box.handle_key(key, '')
            return
        if action == glfw.RELEASE:
            keys[key] = False
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(window, True)
        elif action == glfw.PRESS:
            keys[key] = True
            if key == glfw.KEY_F2: # chat
                chat_box.active = not chat_box.active
                config["show_chat"] = chat_box.active
                Config.save(config)
            elif key == glfw.KEY_F3: # bounding box
                bounding_box.enabled = not bounding_box.enabled
            elif key == glfw.KEY_F4: # AIM
                enabled = player_ai.toggle()
                logging.info(f"Auto-play mode {'enabled' if enabled else 'disabled'}")
                config["auto_play"] = enabled
                Config.save(config)
            elif key == glfw.KEY_F5: # dialog portals
                if dialog_portals.active:
                    dialog_portals.close()
                else:
                    dialog_portals.open()
            elif key == glfw.KEY_F6: # screenshot
                screenshot_requested = True
            elif key == glfw.KEY_F7: # start/stop gameplay video recording
                video_toggle_requested = True
            elif key == glfw.KEY_B: # equip the rare building weapon
                if player.equip_building_weapon():
                    logging.info("Building weapon equipped")
                else:
                    unlock_level = getattr(player, 'building_unlock_level', 30)
                    if player.get_building_weapon() is None:
                        message = f"Building skill: level {unlock_level} + rare elite drop required"
                    else:
                        message = f"Building skill unlocks at level {unlock_level}"
                    logging.info(message)
                    if player.chat_box is not None:
                        player.chat_box.add_message("SYSTEM", message)
            elif key == glfw.KEY_F9: # dialog settings
                dialog_settings.active = not dialog_settings.active
                if dialog_settings.active:
                    glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_NORMAL)
                else:
                    glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED)
            elif key == glfw.KEY_F10: # compass
                compass.enabled = not compass.enabled
            elif key == glfw.KEY_F11: # stats
                stats_panel.enabled = not stats_panel.enabled
            elif key == glfw.KEY_F12: # FPS
                fps_overlay.enabled = not fps_overlay.enabled
                config["show_fps"] = fps_overlay.enabled
                Config.save(config)
            elif key in (glfw.KEY_0, glfw.KEY_1, glfw.KEY_2, glfw.KEY_3, glfw.KEY_4,
                         glfw.KEY_5, glfw.KEY_6, glfw.KEY_7, glfw.KEY_8, glfw.KEY_9):
                digit = key - glfw.KEY_0
                rank = digit
                left_ctrl = glfw.get_key(window, glfw.KEY_LEFT_CONTROL) == glfw.PRESS
                right_ctrl = glfw.get_key(window, glfw.KEY_RIGHT_CONTROL) == glfw.PRESS
                if left_ctrl:
                    weapon = player.bag.get_weapon_by_rank(rank)
                    if weapon:
                        player.set_weapon(weapon, 'left')
                        logging.debug(f"Left weapon set to {weapon.name}")
                elif right_ctrl:
                    weapon = player.bag.get_weapon_by_rank(rank)
                    if weapon:
                        player.set_weapon(weapon, 'right')
                        logging.debug(f"Right weapon set to {weapon.name}")
            elif key == glfw.KEY_SPACE:
                player.jump()
            elif key == glfw.KEY_V:
                if camera.mode == 1:
                    ground_y = get_height(player.position[0], player.position[2])
                    eye_y = ground_y + player.height
                    camera.position = numpy.array([player.position[0], eye_y, player.position[2]])
                    camera.update_vectors()
                camera.set_mode(1 - camera.mode)
            elif key == glfw.KEY_ENTER:
                if chat_box.active:
                    chat_box.handle_key(key, '')
            elif key == glfw.KEY_ESCAPE:
                #if network_client: network_client.close()
                logging.debug("Exiting from application...")

    def mouse_button_callback(window, button, action, mods):
        if action == glfw.PRESS:
            if dialog_settings.active:
                xpos, ypos = glfw.get_cursor_pos(window)
                dialog_settings.handle_mouse(xpos, ypos, button)
                return
            if dialog_portals.active:
                xpos, ypos = glfw.get_cursor_pos(window)
                dialog_portals.handle_mouse(xpos, ypos, button)
                return
            weapon_pos = player.position
            if camera.mode == 1:
                ray_dir = -camera.front
                if button == glfw.MOUSE_BUTTON_RIGHT:
                    offset = player.rweapon.offset
                else:
                    offset = player.lweapon.offset
                    offset = numpy.array([-offset[0], offset[1], offset[2]])
                c, s = math.cos(player.yaw), math.sin(player.yaw)
                world_offset = numpy.array([
                    offset[0] * c - offset[2] * s,
                    offset[1],
                    offset[0] * s + offset[2] * c
                ])
                weapon_pos += world_offset
            else:
                ray_dir = camera.front
            for target in targets:
                if target.active and target.hit(camera.position, ray_dir):
                    target.active = False
                    target.position = camera.get_target_position()
                    target.active = True
                    break
            if button == glfw.MOUSE_BUTTON_LEFT:
                ammo = player.shoot('left', weapon_pos, ray_dir, glfw.get_time())
                if ammo:
                    ammo_list.append(ammo)
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                ammo = player.shoot('right', weapon_pos, ray_dir, glfw.get_time())
                if ammo:
                    ammo_list.append(ammo)

    glfw.set_key_callback(window, key_callback)
    glfw.set_mouse_button_callback(window, mouse_button_callback)

    last_x = screen.width // 2
    last_y = screen.height // 2
    first_mouse = True

    def mouse_callback(window, xpos, ypos):
        if chat_box.focus_captured:
            return
        nonlocal last_x, last_y
        if player_ai.enabled or dialog_settings.active or dialog_portals.active:
            last_x, last_y = xpos, ypos
            return
        if last_x is None:
            last_x, last_y = xpos, ypos
            return
        dx = xpos - last_x
        dy = last_y - ypos
        last_x, last_y = xpos, ypos
        camera.process_mouse(dx, dy)

    glfw.set_cursor_pos_callback(window, mouse_callback)

    glfw.set_input_mode(window, glfw.CURSOR, glfw.CURSOR_DISABLED)
    is_raw_mouse_motion = glfw.raw_mouse_motion_supported()
    if is_raw_mouse_motion:
        glfw.set_input_mode(window, glfw.RAW_MOUSE_MOTION, glfw.TRUE)
    logging.debug(f'Raw mouse motion enabled={is_raw_mouse_motion}')

    if config.get("play_music", False):
        music_album.play()

    last_time = glfw.get_time()
    last_move_dir = numpy.array([0.0, 0.0, 0.0])
    last_pos_send = 0.0

    #logging.debug(f'Start main game loop {last_time}')
    while not glfw.window_should_close(window):
        prev_player_pos = numpy.array(player.position)
        current_time = glfw.get_time()
        dt = current_time - last_time
        last_time = current_time

        # The agent scales its own analog movement vector, so no speed penalty
        # is applied here anymore.
        view, forward = camera.update(keys, dt, 1.0, player_ai.enabled)

        if network_client:
            remote_players = network_client.get_remote_players_snapshot()
            if time.time() - last_pos_send > 0.5:
                network_client.send_player_position(*player.position)
                last_pos_send = time.time()

        chunk_manager.update(camera.position)

        water_manager.update(dt)
        spring_manager.update(dt)
        waterfall_manager.update(dt)
        house_manager.update()
        shrub_manager.update(dt)
        grass_manager.update(dt)
        stone_manager.update(dt)
        tree_manager.update(dt)
        portal_manager.update(dt)
        building_manager.update(dt)
        health_manager.update(dt)
        mob_manager.update(dt)
        loot_manager.update(player, dt)
        building_manager.clear_restored_areas()
        sky.update(dt)
        light_dir, light_intensity = sky.get_combined_light()

        # Update ammo
        for ammo in ammo_list[:]:
            ammo.update(dt, world=building_manager)
            if not ammo.active:
                ammo_list.remove(ammo)
                continue
            # The building projectile only interacts with the world.
            if getattr(ammo, 'skips_mob_collision', False):
                continue
            # Use spatial grid for collision
            nearby_mobs = mob_manager.get_nearby_mobs(ammo.position, ammo.distance + 0.5)
            for mob in nearby_mobs:
                if not mob.is_alive():
                    continue
                dist = numpy.linalg.norm(mob.position - ammo.position)
                if dist < ammo.radius + mob.collision_radius:
                    if mob.take_damage(ammo.damage): # check mob is died
                        if config.get("play_sounds", False):
                            mob.sound_die.play()
                        player.add_kill()
                        mob_manager.dismantle_mob(mob, ammo.position, 1.0)
                    else:
                        if config.get("play_sounds", False):
                            #ammo.sound_hit.play()
                            ammo.sound_damage.play()
                    mob_manager.add_particles(
                        ammo.position, count=12,
                        color=getattr(mob, 'hit_particle_color', (1.0, 0.6, 0.2)))
                    ammo.active = False
                    break

        player.speed = numpy.linalg.norm(numpy.array(player.position) - prev_player_pos) / dt if dt > 0 else 0.0

        if player_ai.enabled:
            player_ai.update(dt, current_time)
            # The aim controller can move the first-person camera inside the
            # AI update, so refresh the view matrix for rendering this frame.
            if camera.mode == 0:
                view = camera.get_view_matrix()
            else:
                tp_view = camera.refocus_third_person()
                if tp_view is not None:
                    view = tp_view

        if stats_panel.enabled:
            stats_panel.update(auto_play=player_ai.enabled,
                               ai_status=player_ai.status_line())

        # ----- Rendering -----
        glClearColor(0.1, 0.2, 0.3, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        shader_3d.use()
        shader_3d.set_mat4("uView", view)
        shader_3d.set_mat4("uProjection", proj)
        shader_3d.set_vec3("uLightDir", light_dir)
        shader_3d.set_float("uLightIntensity", light_intensity)
        # Fog settings
        shader_3d.set_vec3("uCameraPos", camera.position)
        if draw_fog:
            shader_3d.set_vec3("uFogColor", fog_color)
            shader_3d.set_float("uFogStart", fog_start)
            shader_3d.set_float("uFogEnd", fog_end)
        else:
            shader_3d.set_vec3("uFogColor", fog_color)
            shader_3d.set_float("uFogStart", 1e9)
            shader_3d.set_float("uFogEnd", 2e9)

        sky.draw_background(view, proj, camera.position, glfw.get_time(), screen.width, screen.height)

        shader_3d.use()
        chunk_manager.draw(shader_3d)
        stone_manager.draw(view, proj, light_dir, light_intensity,
                           camera.position)
        tree_manager.draw(view, proj, light_dir, light_intensity,
                          camera.position)
        shrub_manager.draw(view, proj, light_dir, light_intensity,
                           camera.position)
        grass_manager.draw(view, proj, light_dir, light_intensity,
                           camera.position)
        portal_manager.draw(view, proj, light_dir, light_intensity)
        house_manager.draw(view, proj, light_dir, light_intensity)
        health_manager.draw(view, proj, light_dir, light_intensity)
        mob_manager.draw(view, proj, light_dir, light_intensity, screen.width, screen.height)
        loot_manager.draw(view, proj)

        if remote_players:
            #phys_size = (chunk_manager.chunk_size - 1) * chunk_manager.spacing
            for rp in remote_players.values():
                rp.draw(view, proj, light_dir, light_intensity)
                #cx = int(rp.position[0] // phys_size)
                #cz = int(rp.position[2] // phys_size)
                #if (cx, cz) in chunk_manager.chunks:
                    #rp.draw(view, proj, light_dir, light_intensity)

        for target in targets:
            target.draw(shader_3d, view, proj, light_dir)

        if camera.mode == 1: # Draw player model in third‑person
            if not player_ai.enabled:
                # Manual control: face movement direction
                if numpy.linalg.norm(last_move_dir) > 0.1:
                    facing = last_move_dir
                else:
                    facing = numpy.array([forward[0], 0.0, forward[2]])
                    if numpy.linalg.norm(facing) < 0.1:
                        facing = numpy.array([0.0, 0.0, 1.0])
                    facing = facing / numpy.linalg.norm(facing)
                player.yaw = math.atan2(facing[0], facing[2])
            # When AI is enabled, player.yaw is already set by the AI (pointing at target)
            player.draw(view, proj, light_dir, light_intensity)

        if not dialog_portals.active:
            portal = portal_manager.get_portal_at(player.position, radius=0.8)
            if portal:
                player.serializer.save_portal(portal.name, portal.base_x, portal.center_y, portal.base_z)

                all_portals = player.serializer.load_all_portals()
                other_portals = [p for p in all_portals if p['name'] != portal.name]

                if other_portals:
                    target_dict = random.choice(other_portals)
                    target_x = target_dict['x'] + 3.0
                    target_y = target_dict['y'] + player.height
                    target_z = target_dict['z'] + 3.0

                    player.position = (target_x, target_y, target_z)
                    camera.position = numpy.array([target_x, target_y, target_z])
                    camera.adjust_height()

                    player.serializer.save_portal(target_dict['name'], target_dict['x'], target_dict['y'], target_dict['z'])

        for ammo in ammo_list:
            ammo.draw(view, proj)

        # Semi-transparent brick walls are drawn after the opaque scene so
        # their blending works against terrain, houses, mobs and the hero.
        building_manager.draw(view, proj, light_dir, light_intensity, camera.position)

        # Opaque spring models, then the transparent water features and the
        # animated waterfall sheets.  Keeping them after all opaque geometry
        # makes blending order-independent of the surrounding scene.
        spring_manager.draw(view, proj, light_dir, light_intensity,
                            camera.position)
        water_manager.draw(view, proj, light_dir, light_intensity,
                           camera.position)
        waterfall_manager.draw(view, proj, light_dir, light_intensity,
                               camera.position)

        glDepthMask(GL_FALSE)
        for rp in remote_players.values():
            health_percent = rp.health / rp.max_health
            if health_percent > 0:
                health_bar.draw(rp.position, health_percent, view, proj, camera.position)
            head_pos = rp.position + numpy.array([0.0, 1.5, 0.0])
            screen_x, screen_y = project_point(head_pos, view, proj, screen.width, screen.height)
            if 0 <= screen_x <= screen.width and 0 <= screen_y <= screen.height:
                text_renderer.draw_text_2d(rp.name, screen_x - 30, screen_y - 20, 12, color=(1,1,0,1))
        glDepthMask(GL_TRUE)

        sky.draw_foreground(view, proj, camera.position, glfw.get_time())

        if bounding_box.enabled:
            if camera.mode == 1:
                player_center = (player.position[0], player.position[1] + 0.6, player.position[2])
                bounding_box.draw(player_center, (1.2, 1.2, 1.2), view, proj, (0,1,0))
            for mobs in mob_manager.active_mobs.values():
                for mob in mobs:
                    mob_center = (mob.position[0], mob.position[1] + 0.6, mob.position[2])
                    bounding_box.draw(mob_center, (1.2, 1.2, 1.2), view, proj, (1,0,0))
            for item in health_manager.active_items.values():
                if not item.collected:
                    center = item.get_world_position()
                    size = item.size
                    bounding_box.draw(center, (size, size, size), view, proj, (1, 1, 0))
            for item in loot_manager.loot_items:
                if hasattr(item, 'collected') and item.collected:
                    continue
                if hasattr(item, 'active') and not item.active:
                    continue
                if hasattr(item, 'get_world_position'):
                    center = item.get_world_position()
                else:
                    center = item.position
                size = getattr(item, 'size', 0.8)
                bounding_box.draw(center, (size, size, size), view, proj, (1, 1, 0))
            for ammo in ammo_list:
                if not ammo.active:
                    continue
                center = ammo.position
                size = getattr(ammo, 'size', 0.2)
                bounding_box.draw(center, (size, size, size), view, proj, (0, 1, 1))
            for houses_list in house_manager.houses.values():
                for house in houses_list:
                    wall_h = getattr(house, 'wall_height', 1.8 * house.scale)
                    roof_h = HOUSE_ROOF_HEIGHT * house.scale
                    center = (house.base_x,
                              get_height(house.base_x, house.base_z)
                              + (wall_h + roof_h) * 0.5,
                              house.base_z)
                    size = getattr(house, 'base_width', 1.5 * house.scale)
                    bounding_box.draw(center, (size, wall_h + roof_h, size),
                                      view, proj, (0.5, 0.2, 0.8))
            for wall in building_manager.walls:
                bounding_box.draw(wall.center, (wall.width, wall.height, wall.thickness),
                                  view, proj, (0.2, 0.9, 1.0))

        # Crosshair
        glDisable(GL_DEPTH_TEST)
        shader_crosshair.use()
        shader_crosshair.set_vec2("uScreenSize", numpy.array([screen.width, screen.height]))
        glBindVertexArray(crosshair_vao)
        glDrawArrays(GL_LINES, 0, 4)
        glBindVertexArray(0)
        glEnable(GL_DEPTH_TEST)

        compass.draw()
        stats_panel.draw()
        fps_overlay.draw(dt)
        dialog_settings.draw()
        dialog_portals.draw()
        chat_box.draw()

        if video_toggle_requested:
            video_toggle_requested = False
            if video_recorder.is_recording:
                video_path = stop_video_recording()
                logging.info(f"Video saved: {video_path}")
            else:
                try:
                    video_path = start_video_recording()
                    logging.info(f"Video recording started: {video_path}")
                except Exception as err:
                    logging.error(f"Failed to start video recording: {err}")

        recording_indicator.draw(video_recorder.is_recording)

        # Capture after the whole frame (scene + UI) is rendered but before
        # swapping buffers, so the back buffer still holds the current frame.
        if screenshot_requested:
            screenshot_requested = False
            try:
                shot_path = capture_screenshot(screenshot_dir, screen.width, screen.height)
                logging.info(f"Screenshot saved: {shot_path}")
            except Exception as err:
                logging.error(f"Failed to save screenshot: {err}", exc_info=True)

        if video_recorder.is_recording:
            if (screen.width, screen.height) != (video_recorder.width, video_recorder.height):
                video_path = stop_video_recording()
                logging.warning(f"Video recording stopped after window resize: {video_path}")
            else:
                try:
                    video_recorder.capture(read_framebuffer(screen.width, screen.height))
                except Exception as err:
                    logging.error(f"Failed to record video frame: {err}", exc_info=True)
                    stop_video_recording()

        if audio_recorder.is_recording and not video_recorder.is_recording:
            logging.error("Video recording stopped unexpectedly; finalizing audio")
            stop_video_recording()

        glfw.swap_buffers(window)
        glfw.poll_events()

        if network_client and not network_client.is_connected():
            logging.warning("Connection lost. Returning to login.")
            return_command = 'reconnect'
            glfw.set_window_should_close(window, True)
            break

    if video_recorder.is_recording or audio_recorder.is_recording:
        stop_video_recording()

    if network_client:
        network_client.close()
        time.sleep(1.0)  # Give the async thread time to send close frame

    chunk_manager.save_all_chunks()
    stone_manager.shutdown()
    tree_manager.shutdown()
    shrub_manager.shutdown()
    grass_manager.shutdown()
    water_manager.shutdown()
    spring_manager.shutdown()
    waterfall_manager.shutdown()
    house_manager.shutdown()
    building_manager.shutdown()
    mob_manager.shutdown()
    health_manager.shutdown()
    chunk_manager.shutdown()
    player.save()

    music_album.stop(True)
    glfw.terminate()
    return return_command


def main():
    while True:
        result = run_game()
        if result == 'quit':
            break


if __name__ == "__main__":
    main()
