import datetime
import numpy
import re
import sqlite3
import json
from contextlib import contextmanager
from logger import logging


class Serializer:
    def __init__(self, db_path):
        self.allowed_tables = {'player', 'chunks', 'healthes', 'mobs', 'walls'}
        self.db_path = db_path
        self._init_db()

    @contextmanager
    def _connect(self):
        """Open a connection, commit/rollback on exit and always close it.

        ``with sqlite3.connect(...)`` only manages the transaction, it does not
        close the connection; relying on it leaks one file descriptor per call.
        """
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS player (
                    id INTEGER PRIMARY KEY,
                    pos_x REAL,
                    pos_y REAL,
                    pos_z REAL,
                    portal_x REAL,
                    portal_y REAL,
                    portal_z REAL,
                    height REAL,
                    speed REAL,
                    level INTEGER,
                    life INTEGER,
                    mana INTEGER,
                    weapon_left INTEGER DEFAULT -1,
                    weapon_right INTEGER DEFAULT 0,
                    ammo_left INTEGER DEFAULT 0,
                    ammo_right INTEGER DEFAULT -1,
                    killed_mobs INTEGER,
                    bag TEXT,
                    familiar_name TEXT,
                    hero_level INTEGER DEFAULT 1,
                    hero_seed INTEGER,
                    hero_name TEXT,
                    hero_player_name TEXT,
                    hero_genome TEXT
                )
            ''')
            self._migrate_player_table(cursor)
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS player_heroes (
                    player_name TEXT NOT NULL,
                    player_id INTEGER DEFAULT -1,
                    level INTEGER NOT NULL,
                    seed INTEGER,
                    style_name TEXT,
                    genome TEXT,
                    created_at TEXT,
                    PRIMARY KEY (player_name, level)
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS hero_classes (
                    class_key TEXT PRIMARY KEY,
                    description_key TEXT UNIQUE,
                    label TEXT,
                    description TEXT,
                    anatomy TEXT,
                    definition TEXT,
                    created_at TEXT
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS chunks (
                    portal TEXT, -- foreign key to portals.name (NULL if no portal)
                    cx INTEGER,
                    cz INTEGER,
                    vertices BLOB,
                    indices BLOB,
                    stones BLOB,
                    trees BLOB,
                    PRIMARY KEY (cx, cz)
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS portals (
                    name TEXT PRIMARY KEY,
                    x REAL,
                    y REAL,
                    z REAL,
                    rotation_y REAL DEFAULT 0,
                    scale REAL DEFAULT 1.0,
                    target_name TEXT
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS healthes (
                    cx INTEGER,
                    cz INTEGER,
                    data BLOB,
                    PRIMARY KEY (cx, cz)
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS mobs (
                    cx INTEGER,
                    cz INTEGER,
                    data BLOB,
                    PRIMARY KEY (cx, cz)
                )
            ''')
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS walls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    data TEXT
                )
            ''')
            conn.commit()

    @staticmethod
    def _migrate_player_table(cursor):
        """Add columns introduced after the first save format."""
        cursor.execute("PRAGMA table_info(player)")
        existing = {row[1] for row in cursor.fetchall()}
        for column, declaration in (
            ("hero_level", "INTEGER DEFAULT 1"),
            ("hero_seed", "INTEGER"),
            ("hero_name", "TEXT"),
            ("hero_player_name", "TEXT"),
            ("hero_genome", "TEXT"),
        ):
            if column not in existing:
                cursor.execute(f"ALTER TABLE player ADD COLUMN {column} {declaration}")

    def update(self, table, fields, values, where="id = 1"):
        if table not in self.allowed_tables:
            logging.error(f"Table '{table}' not allowed for update")
            return
        if len(fields) != len(values):
            logging.error("Fields and values length mismatch")
            return
        for col in fields:
            if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', col):
                logging.error(f"Invalid column name: {col}")
                return
        set_clause = ", ".join(f"{col} = ?" for col in fields)
        query = f"UPDATE {table} SET {set_clause} WHERE {where}"
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute(query, values)
            conn.commit()

    def save_player(self, player_data):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO player
                (id, pos_x, pos_y, pos_z, portal_x, portal_y, portal_z,
                 height, speed, level, life, mana,
                 weapon_left, weapon_right, ammo_left, ammo_right,
                 killed_mobs, bag, familiar_name,
                 hero_level, hero_seed, hero_name, hero_player_name, hero_genome)
                VALUES (1, :pos_x, :pos_y, :pos_z,
                        :portal_x, :portal_y, :portal_z,
                        :height, :speed, :level, :life, :mana,
                        :weapon_left, :weapon_right, :ammo_left, :ammo_right,
                        :killed_mobs, :bag, :familiar_name,
                        :hero_level, :hero_seed, :hero_name, :hero_player_name, :hero_genome)
            ''', player_data)

    def load_player(self):
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM player WHERE id = 1')
            row = cursor.fetchone()
            if row:
                return {
                    'pos_x': row['pos_x'],
                    'pos_y': row['pos_y'],
                    'pos_z': row['pos_z'],
                    'portal_x': row['portal_x'],
                    'portal_y': row['portal_y'],
                    'portal_z': row['portal_z'],
                    'height': row['height'],
                    'speed': row['speed'],
                    'level': row['level'],
                    'life': row['life'],
                    'mana': row['mana'],
                    'weapon_left': row['weapon_left'],
                    'weapon_right': row['weapon_right'],
                    'ammo_left': row['ammo_left'],
                    'ammo_right': row['ammo_right'],
                    'killed_mobs': row['killed_mobs'],
                    'bag': row['bag'],
                    'familiar_name': row['familiar_name'],
                    'hero_level': row['hero_level'],
                    'hero_seed': row['hero_seed'],
                    'hero_name': row['hero_name'],
                    'hero_player_name': row['hero_player_name'],
                    'hero_genome': row['hero_genome'],
                }
            return None

    # ------------------------------------------------------------------
    # Mutated hero models
    # ------------------------------------------------------------------
    def save_hero_model(self, player_name, level, genome, player_id=-1, style_name=""):
        """Persist one mutated hero genome for the current local player.

        The full evolution history is kept in ``player_heroes`` so every
        level-up can be restored, while the newest genome is also mirrored in
        the ``player`` row for quick loads.
        """
        payload = json.dumps(genome, sort_keys=True, separators=(',', ':'))
        style = style_name or genome.get('style', '')
        try:
            seed = int(genome.get('seed'))
        except (TypeError, ValueError):
            seed = None
        if seed is not None and not (-2**63 <= seed <= 2**63 - 1):
            seed &= 0x7FFF_FFFF_FFFF_FFFF
        created = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
        try:
            player_id = int(player_id)
        except (TypeError, ValueError):
            player_id = -1
        # Network ids are unsigned 64-bit; SQLite INTEGER is signed 64-bit.
        if not (-2**63 <= player_id <= 2**63 - 1):
            player_id &= 0x7FFF_FFFF_FFFF_FFFF
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO player_heroes
                (player_name, player_id, level, seed, style_name, genome, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (player_name or '', player_id, int(level), seed, style, payload, created))
            cursor.execute('''
                UPDATE player
                SET hero_level = ?, hero_seed = ?, hero_name = ?,
                    hero_player_name = ?, hero_genome = ?
                WHERE id = 1
            ''', (int(level), seed, style, player_name or '', payload))
            conn.commit()

    def load_hero_model(self, player_name, level):
        """Return the exact genome saved for ``level`` (or ``None``)."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('''
                SELECT player_name, player_id, level, seed, style_name, genome, created_at
                FROM player_heroes
                WHERE player_name = ? AND level = ?
            ''', (player_name or '', int(level)))
            row = cursor.fetchone()
            return self._hero_row_to_dict(row)

    def load_latest_hero_model(self, player_name, max_level=None):
        """Return the most recent genome at or below ``max_level``."""
        query = '''
            SELECT player_name, player_id, level, seed, style_name, genome, created_at
            FROM player_heroes
            WHERE player_name = ?
        '''
        params = [player_name or '']
        if max_level is not None:
            query += ' AND level <= ?'
            params.append(int(max_level))
        query += ' ORDER BY level DESC LIMIT 1'
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(query, params)
            row = cursor.fetchone()
            return self._hero_row_to_dict(row)

    def load_hero_history(self, player_name):
        """Full level-by-level mutation history for a player (oldest first)."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('''
                SELECT player_name, player_id, level, seed, style_name, genome, created_at
                FROM player_heroes
                WHERE player_name = ?
                ORDER BY level ASC
            ''', (player_name or '',))
            return [record for record in (self._hero_row_to_dict(row) for row in cursor.fetchall()) if record]

    def clear_hero_models(self, player_name=None):
        with self._connect() as conn:
            cursor = conn.cursor()
            if player_name is None:
                cursor.execute('DELETE FROM player_heroes')
                cursor.execute('''
                    UPDATE player SET hero_level = 1, hero_seed = NULL,
                                      hero_name = NULL, hero_player_name = NULL,
                                      hero_genome = NULL
                    WHERE id = 1
                ''')
            else:
                cursor.execute('DELETE FROM player_heroes WHERE player_name = ?', (player_name,))
            conn.commit()

    @staticmethod
    def _hero_row_to_dict(row):
        if row is None:
            return None
        try:
            genome = json.loads(row['genome']) if row['genome'] else None
        except (TypeError, ValueError) as err:
            logging.error(f"Failed to decode hero genome: {err}")
            return None
        if not isinstance(genome, dict):
            return None
        return {
            'player_name': row['player_name'],
            'player_id': row['player_id'],
            'level': row['level'],
            'seed': row['seed'],
            'style_name': row['style_name'],
            'genome': genome,
            'created_at': row['created_at'],
        }

    # ------------------------------------------------------------------
    # Hero class definitions (including user-described custom classes)
    # ------------------------------------------------------------------
    def save_hero_class(self, definition, description_key=None):
        """Store a custom class definition, keyed by class id and description."""
        if not isinstance(definition, dict):
            return False
        if description_key is None:
            try:
                from player_mutation import normalize_class_description
                description_key = normalize_class_description(definition.get('description', ''))
            except Exception:
                description_key = str(definition.get('description', '')).strip().lower()
        payload = json.dumps(definition, sort_keys=True, separators=(',', ':'))
        created = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO hero_classes
                (class_key, description_key, label, description, anatomy, definition, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                str(definition.get('key', '')),
                description_key,
                str(definition.get('label', '')),
                str(definition.get('description', '')),
                str(definition.get('anatomy', 'humanoid')),
                payload,
                created,
            ))
            conn.commit()
        return True

    def load_hero_class(self, class_key):
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM hero_classes WHERE class_key = ?', (str(class_key),))
            return self._hero_class_row_to_dict(cursor.fetchone())

    def load_hero_class_by_description(self, description_key):
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute(
                'SELECT * FROM hero_classes WHERE description_key = ?',
                (str(description_key),),
            )
            return self._hero_class_row_to_dict(cursor.fetchone())

    def load_hero_classes(self):
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM hero_classes ORDER BY created_at ASC')
            return [record for record in
                    (self._hero_class_row_to_dict(row) for row in cursor.fetchall()) if record]

    def clear_hero_classes(self):
        with self._connect() as conn:
            conn.execute('DELETE FROM hero_classes')
            conn.commit()

    @staticmethod
    def _hero_class_row_to_dict(row):
        if row is None:
            return None
        try:
            definition = json.loads(row['definition']) if row['definition'] else None
        except (TypeError, ValueError) as err:
            logging.error(f"Failed to decode hero class definition: {err}")
            return None
        if not isinstance(definition, dict):
            return None
        return {
            'class_key': row['class_key'],
            'description_key': row['description_key'],
            'label': row['label'],
            'description': row['description'],
            'anatomy': row['anatomy'],
            'definition': definition,
            'created_at': row['created_at'],
        }

    def clear_chunks(self, portal=False):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('''DELETE FROM chunks WHERE portal = ?''', (1 if portal else 0, ))
            conn.commit()

    def save_chunk(self, portal_name, cx, cz, vertices, indices, stones, trees):
        vertices_bytes = vertices.tobytes()
        indices_bytes = indices.tobytes()
        rounded_stones = []
        for s in stones:
            rounded_stones.append({
                'x': round(s['x'], 1),
                'y': round(s['y'], 1),
                'z': round(s['z'], 1),
                'trunk_height': round(s.get('trunk_height', 1.5), 1),
                'foliage_radius': round(s.get('foliage_radius', 0.6), 1),
                'rotation_y': round(s.get('rotation_y', 0), 1)
            })
        rounded_trees = []
        for t in trees:
            rounded_trees.append({
                'x': round(t['x'], 1),
                'y': round(t['y'], 1),
                'z': round(t['z'], 1),
                'trunk_height': round(t.get('trunk_height', 1.5), 1),
                'foliage_radius': round(t.get('foliage_radius', 0.6), 1),
                'rotation_y': round(t.get('rotation_y', 0), 1)
            })
        stones_json = json.dumps(rounded_stones).encode('utf-8')
        trees_json = json.dumps(rounded_trees).encode('utf-8')
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO chunks (portal, cx, cz, vertices, indices, stones, trees)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (portal_name, cx, cz, vertices_bytes, indices_bytes, stones_json, trees_json))
            conn.commit()

    def load_chunk(self, cx, cz):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT portal, vertices, indices, stones, trees FROM chunks WHERE cx = ? AND cz = ?', (cx, cz))
            row = cursor.fetchone()
            if row:
                portal_name, vertices_bytes, indices_bytes, stones_json, trees_json = row
                num_vertices = len(vertices_bytes) // (4 * 6)
                vertices = numpy.frombuffer(vertices_bytes, dtype=numpy.float32).reshape(num_vertices, 6)
                num_indices = len(indices_bytes) // 4
                indices = numpy.frombuffer(indices_bytes, dtype=numpy.uint32).reshape(num_indices)
                stones = json.loads(stones_json.decode('utf-8'))
                trees = json.loads(trees_json.decode('utf-8'))
                return portal_name, vertices, indices, stones, trees
            return None, None, None, None, None

    def save_portal(self, name, x, y, z, rotation_y=0.0, scale=1.0, target_name=None):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO portals (name, x, y, z, rotation_y, scale, target_name)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (name, x, y, z, rotation_y, scale, target_name))
            conn.commit()

    def load_all_portals(self):
        portals = []
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT name, x, y, z, rotation_y, scale, target_name FROM portals')
            rows = cursor.fetchall()
            for row in rows:
                portals.append({
                    'name': row[0],
                    'x': row[1],
                    'y': row[2],
                    'z': row[3],
                    'rotation_y': row[4],
                    'scale': row[5],
                    'target_name': row[6]
                })
        return portals

    def delete_portal(self, name):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM portals WHERE name = ?', (name,))
            conn.commit()

    def load_portal_by_name(self, name):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT x, y, z, rotation_y, scale, target_name FROM portals WHERE name = ?', (name,))
            row = cursor.fetchone()
            if row:
                return {
                    'name': name,
                    'x': row[0],
                    'y': row[1],
                    'z': row[2],
                    'rotation_y': row[3],
                    'scale': row[4],
                    'target_name': row[5]
                }
            return None

    def save_mobs(self, cx, cz, mobs_data):
        json_str = json.dumps(mobs_data)
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT OR REPLACE INTO mobs (cx, cz, data)
                VALUES (?, ?, ?)
            ''', (cx, cz, json_str))
            conn.commit()

    def load_mobs(self, cx, cz):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT data FROM mobs WHERE cx = ? AND cz = ?', (cx, cz))
            row = cursor.fetchone()
            if row:
                return json.loads(row[0])
            return None

    def save_health(self, cx, cz, cube_dict):
        with self._connect() as conn:
            cursor = conn.cursor()
            if cube_dict is None:
                cursor.execute('DELETE FROM healthes WHERE cx = ? AND cz = ?', (cx, cz))
            else:
                json_str = json.dumps(cube_dict)
                cursor.execute('''
                    INSERT OR REPLACE INTO healthes (cx, cz, data)
                    VALUES (?, ?, ?)
                ''', (cx, cz, json_str))
            conn.commit()

    def load_health(self, cx, cz):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT data FROM healthes WHERE cx = ? AND cz = ?', (cx, cz))
            row = cursor.fetchone()
            if row:
                return json.loads(row[0])
            return None

    # ------------------------------------------------------------------
    # Player-built walls (building system)
    # ------------------------------------------------------------------
    def save_walls(self, walls):
        """Replace the saved wall list with ``walls`` (list of dicts)."""
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('DELETE FROM walls')
            for wall in walls or []:
                cursor.execute('INSERT INTO walls (data) VALUES (?)',
                               (json.dumps(wall),))
            conn.commit()

    def load_walls(self):
        with self._connect() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT data FROM walls ORDER BY id ASC')
            walls = []
            for row in cursor.fetchall():
                try:
                    walls.append(json.loads(row[0]))
                except (TypeError, ValueError) as err:
                    logging.error(f"Failed to decode wall record: {err}")
            return walls
