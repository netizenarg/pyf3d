import math
import random

from media.sounds import Sound


class WraithMoan(Sound):
    """Slow, wavering ghost moan – played while a wraith is nearby."""

    def __init__(self):
        super().__init__()
        self._volume = 1.0
        self._volume = 1.0

    def set_volume(self, volume):
        """Set the sound volume (0.0 to 1.0)."""
        self._volume = max(0.0, min(1.0, volume))
        gen = self.audio.generator
        duration = 1.8
        num = int(gen.sample_rate * duration)
        samples = []
        for i in range(num):
            t = i / gen.sample_rate
            progress = i / num
            # Glide down and add a slow vibrato so the voice sounds unstable.
            freq = 190.0 - 60.0 * progress + 8.0 * math.sin(2 * math.pi * 5.0 * t)
            env = min(1.0, t / 0.25) * (1.0 - progress) ** 1.4
            value = (
                math.sin(2 * math.pi * freq * t)
                + 0.35 * math.sin(2 * math.pi * freq * 1.5 * t + 0.7)
                + 0.15 * math.sin(2 * math.pi * freq * 2.01 * t + 1.9)
            )
            samples.append(0.35 * env * value)
        self.samples = samples


class WraithStrike(Sound):
    """Rising shriek with a burst of noise – spectral claw attack."""

    def __init__(self):
        super().__init__()
        self._volume = 1.0
        self._volume = 1.0

    def set_volume(self, volume):
        """Set the sound volume (0.0 to 1.0)."""
        self._volume = max(0.0, min(1.0, volume))
        gen = self.audio.generator
        duration = 0.4
        num = int(gen.sample_rate * duration)
        samples = []
        for i in range(num):
            t = i / gen.sample_rate
            progress = i / num
            freq = 520.0 + 900.0 * progress
            env = min(1.0, t / 0.02) * (1.0 - progress) ** 1.8
            tone = math.sin(2 * math.pi * freq * t)
            noise = (random.random() * 2.0 - 1.0) * 0.25
            samples.append(env * (0.5 * tone + noise))
        self.samples = samples


class WraithDeath(Sound):
    """Long descending wail mixed with noise – wraith dissolving."""

    def __init__(self):
        super().__init__()
        self._volume = 1.0
        self._volume = 1.0

    def set_volume(self, volume):
        """Set the sound volume (0.0 to 1.0)."""
        self._volume = max(0.0, min(1.0, volume))
        gen = self.audio.generator
        duration = 1.5
        num = int(gen.sample_rate * duration)
        samples = []
        for i in range(num):
            t = i / gen.sample_rate
            progress = i / num
            freq = 720.0 - 630.0 * progress + 14.0 * math.sin(2 * math.pi * 7.0 * t)
            env = min(1.0, t / 0.03) * (1.0 - progress) ** 1.2
            tone = (
                math.sin(2 * math.pi * freq * t)
                + 0.3 * math.sin(2 * math.pi * freq * 0.5 * t + 1.1)
            )
            noise = (random.random() * 2.0 - 1.0) * 0.15 * (1.0 - progress)
            samples.append(env * (0.45 * tone + noise))
        self.samples = samples
