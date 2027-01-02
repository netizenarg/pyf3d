import logging
import json
import os


DEFAULT_LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        },
        "simple": {
            "format": "%(asctime)s - %(levelname)s: %(message)s"
        }
    },
    "handlers": {
        "console_stdout": {
            "class": "logging.StreamHandler",
            "level": "DEBUG",
            "formatter": "simple",
            "stream": "ext://sys.stdout",
            "filters": ["level_filter_stdout"]
        },
        "console_stderr": {
            "class": "logging.StreamHandler",
            "level": "WARNING",
            "formatter": "default",
            "stream": "ext://sys.stderr"
        },
        "file": {
            "class": "logging.handlers.TimedRotatingFileHandler",
            "level": "DEBUG",
            "formatter": "default",
            "filename": "logs/pyf3d.log",
            "when": "D",
            "interval": 1,
            "backupCount": 31,
            "encoding": "utf8"
        }
    },
    "filters": {
        "level_filter_stdout": {
            "()": "logger.LevelFilter",
            "max_level": "WARNING"
        }
    },
    "root": {
        "level": "DEBUG",
        "handlers": ["console_stdout", "console_stderr", "file"]
    }
}


class Config:
    CONFIG_FILE = "config.json"

    # Default values
    defaults = {
        "db_path": "data.db",
        "network_mode": False,
        "server_host": "localhost",
        "server_port": 8080,
        "protocol": "websocket",
        "login": "player1",
        "password": "",
        "mouse_sensitivity": 1.0,
        "movement_speed": 10.0,
        "jump_force": 8.0,
        "gravity": 20.0,
        "player_height": 1.5,
        "hero_mutation_from_level": 2,   # base hero below this level, mutated 3D model from here
        "hero_class_switch_chance": 0.35,  # probability of changing anatomy class on level-up
        "player_genome_description": "",  # lock a class: built-in name or custom description
        "auto_play": False,
        "ai_profile": "professional",   # casual | assisted | professional | inhuman
        "ai_scan_range": 60.0,
        "ai_engage_range": 45.0,
        "ai_health_range": 40.0,
        "ai_loot_range": 18.0,
        "ai_heal_threshold": 0.70,
        "ai_critical_threshold": 0.35,
        "terrain_spacing": 1.0,
        "chunk_size": 16,
        "load_radius": 1,
        "cloud_count_per_chunk": 2,
        "day_duration": 60.0,
        "star_count": 500,
        "snow_count": 500,
        "snow_draw": False,
        "draw_compass": True,
        "compass_scale": 1.0,
        "draw_stats": True,
        "spawn_mode": "saved",   # "saved", "random", "portal"
        "random_spawn_range": 500,
        "camera_mode": 0,
        "show_fps": False,
        "draw_fog": False,
        "fog_color": [0.1, 0.2, 0.3],
        "house_probability": 0.5,
        "water_probability": 0.48,       # chance a chunk contains a pond/lagoon/pool
        "spring_probability": 0.38,      # chance a chunk contains a spring/geyser
        "waterfall_area_probability": 0.035,  # extra rocky waterfall areas per chunk
        "wraith_spawn_chance": 0.35,   # only after level 2 (20 kills) is reached
        "elite_spawn_chance": 0.30,    # elite mobs start spawning at level 30
        "elite_spawn_min_player_level": 30,
        "elite_level_min": 30,
        "building_unlock_level": 30,   # hero level required for the building skill
        "max_walls": 32,               # oldest wall is recycled past this limit
        "wall_destroy_damage": 50.0,   # combat damage that destroys a wall in one hit
        "wall_crack_hits": 5,          # weaker hits needed to crack a wall apart
        "loot_lifetime": 180.0,        # seconds a mob drop stays on the ground
        "play_music": True,
        "play_sounds": True,
        "music_volume": 1.0,           # 0.0 to 1.0
        "sounds_volume": 1.0,          # 0.0 to 1.0
        "show_chat": True,
        "screenshots_dir": "screenshots",  # F6 screenshot destination directory
        "streamings_dir": "/home/fir/Videos",    # F7 video recording destination directory
        "ffmpeg_path": "ffmpeg",           # ffmpeg executable for F7 (name or path)
        "ffmpeg_params": [],               # extra ffmpeg args, appended before output path
        "log_config": DEFAULT_LOG_CONFIG
    }

    @classmethod
    def load(cls):
        if os.path.exists(cls.CONFIG_FILE):
            try:
                with open(cls.CONFIG_FILE, 'r') as f:
                    data = json.load(f)
                # merge with defaults (any missing keys get default)
                merged = cls.defaults.copy()
                merged.update(data)
                return merged
            except Exception as e: # fallback: create default file
                logging.error(f"Error loading config: {e}")
                cls.save(cls.defaults)
                return cls.defaults.copy()
        else: # Config file missing – create it with defaults
            cls.save(cls.defaults)
            return cls.defaults.copy()

    @classmethod
    def save(cls, settings):
        try:
            with open(cls.CONFIG_FILE, 'w') as f:
                json.dump(settings, f, indent=4)
        except Exception as e:
            logging.error(f"Error saving config: {e}")
