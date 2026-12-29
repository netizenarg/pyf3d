import logging

import numpy

from player_model import PlayerModel


class RemotePlayer:
    def __init__(self, player_id, name, position, yaw, health, max_health):
        self.plid = player_id
        self.name = name
        self.position = numpy.array(position, dtype=float)
        self.yaw = yaw
        self.health = health
        self.max_health = max_health
        # GL resources cannot be created from the network receive thread:
        # there is no current OpenGL context there, so shader compilation
        # fails and the remote player never shows up.  Build the model lazily
        # on the render thread (the first draw call).
        self.model = None

    def get_id(self):
        return self.plid

    def update(self, position, yaw, health, max_health):
        self.position = numpy.array(position, dtype=float)
        self.yaw = yaw
        self.health = health
        self.max_health = max_health

    def draw(self, view, proj, light_dir, light_intensity):
        if self.model is None:
            self.model = PlayerModel()
            logging.info(
                "RemotePlayer model created on render thread for %s (id %s)",
                self.name, self.plid,
            )
        # Networked positions are eye positions (the local player sends its
        # camera/eye height, exactly like Player.draw expects), so place the
        # remote model at feet level instead of floating 1.5 m above ground.
        feet = (self.position[0], self.position[1] - 1.5, self.position[2])
        self.model.draw(feet, self.yaw, view, proj, light_dir, light_intensity)
