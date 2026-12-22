import logging
import math
import random

from media.audio import Audio


class Sound:
    """Base class for all sound effects. Stores pre‑generated samples."""
    master_volume = 1.0

    def __init__(self):
        self.audio = Audio()
        self.samples = []   # list of float samples
        self._volume = 1.0

    def play(self, sample_rate=44100):
        """Play the stored sound effect in a background thread."""
        if self.samples:
            self.audio.play_thread(self.samples, sample_rate=sample_rate,
                                   volume=self._volume * type(self).master_volume)

    def set_volume(self, volume):
        """Set the sound volume (0.0 to 1.0)."""
        self._volume = max(0.0, min(1.0, volume))


class Shot(Sound):
    """Short high‑frequency sweep – gunshot feel."""
    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 0.08
        vol = 0.2
        self.samples = gen.generate_random_sine_sweep(duration, volume=vol, min_freq=800, max_freq=600)

        
class LowShot(Sound):
    """Deep, low‑frequency shot – heavy weapon feel."""
    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 0.15
        vol = 0.8
        # low frequency sweep from 80 Hz down to 40 Hz, mixed with a bit of rumble
        sweep = gen.generate_random_sine_sweep(duration, volume=vol, min_freq=300, max_freq=500)
        noise = gen.generate_white_noise(duration, volume=vol * 0.3)
        # combine and clip
        self.samples = [
            max(-1.0, min(1.0, s + n))
            for s, n in zip(sweep, noise)
        ]


class Explosion(Sound):
    """Rumble with white noise – explosion."""
    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 0.5
        vol = 0.7
        sweep = gen.generate_random_sine_sweep(duration, volume=vol, min_freq=40, max_freq=200)
        noise = gen.generate_white_noise(duration, volume=vol * 0.5)
        self.samples = [s + n for s, n in zip(sweep, noise)]


class Hit(Sound):
    """Short impulse – impact hit."""
    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 0.5
        vol = 0.5
        self.samples = gen.generate_white_noise(duration, volume=vol)


class Groan(Sound):
    """Low frequency, slowly decaying tone – zombie groan."""
    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 1.0
        freq = 90
        vol = 0.6
        num = int(gen.sample_rate * duration)
        samples = []
        for i in range(num):
            t = i / gen.sample_rate
            env = 1.0 - (i / num)
            samples.append(vol * env * (math.sin(2 * math.pi * freq * t) 
                                        + 0.2 * math.sin(2 * math.pi * freq * 1.5 * t)))
        self.samples = samples


class Damage(Sound):
    """Noise burst – receiving damage."""
    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 0.5
        vol = 0.3
        samples = gen.generate_white_noise(duration, volume=vol)
        # add a sharp click at start
        click_len = int(0.02 * gen.sample_rate)
        for i in range(min(click_len, len(samples))):
            samples[i] += 0.8
        self.samples = samples


class LevelUp(Sound):
    """Ascending three‑note sequence – level up fanfare."""
    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        note_dur = 0.15
        gap = 0.05
        freqs = [523.25, 659.25, 783.99]  # C5, E5, G5
        total_dur = 3 * (note_dur + gap)
        num = int(gen.sample_rate * total_dur)
        samples = [0.0] * num
        for idx, freq in enumerate(freqs):
            start_i = int(gen.sample_rate * (idx * (note_dur + gap)))
            end_i = start_i + int(gen.sample_rate * note_dur)
            for i in range(start_i, min(end_i, num)):
                t = (i - start_i) / gen.sample_rate
                samples[i] += 0.4 * math.sin(2 * math.pi * freq * t)
        self.samples = samples


class BuildingUnlock(Sound):
    """Warm ascending chord – the building skill has been learned."""

    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        note_dur = 0.22
        gap = 0.04
        freqs = [392.00, 523.25, 659.25, 783.99]  # G4, C5, E5, G5
        total_dur = len(freqs) * (note_dur + gap)
        num = int(gen.sample_rate * total_dur)
        samples = [0.0] * num
        for idx, freq in enumerate(freqs):
            start_i = int(gen.sample_rate * (idx * (note_dur + gap)))
            end_i = start_i + int(gen.sample_rate * note_dur)
            for i in range(start_i, min(end_i, num)):
                t = (i - start_i) / gen.sample_rate
                env = min(1.0, t / 0.02) * (1.0 - (i - start_i) / max(1, end_i - start_i))
                samples[i] += 0.34 * env * (
                    math.sin(2 * math.pi * freq * t)
                    + 0.25 * math.sin(2 * math.pi * freq * 2.0 * t)
                )
        self.samples = samples


class WallShot(Sound):
    """Heavy compressed thump with a short rising charge."""

    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 0.26
        num = int(gen.sample_rate * duration)
        samples = []
        for i in range(num):
            t = i / gen.sample_rate
            progress = i / num
            env = min(1.0, t / 0.015) * (1.0 - progress) ** 1.6
            thump = math.sin(2 * math.pi * (95.0 - 45.0 * progress) * t)
            charge = math.sin(2 * math.pi * (220.0 + 900.0 * progress) * t)
            noise = (random.random() * 2.0 - 1.0) * 0.18
            samples.append(env * (0.55 * thump + 0.24 * charge + noise))
        self.samples = samples


class WallSpawn(Sound):
    """Granular swell – a brick wall materialises out of thin air."""

    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 0.45
        num = int(gen.sample_rate * duration)
        samples = []
        for i in range(num):
            t = i / gen.sample_rate
            progress = i / num
            env = min(1.0, t / 0.05) * (1.0 - progress) ** 1.1
            stone = math.sin(2 * math.pi * (120.0 + 70.0 * progress) * t)
            noise = (random.random() * 2.0 - 1.0) * (0.22 + 0.18 * progress)
            samples.append(env * (0.35 * stone + noise))
        self.samples = samples


class EliteRoar(Sound):
    """Low, distorted growl used by elite mobs when they strike."""

    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 0.7
        num = int(gen.sample_rate * duration)
        samples = []
        for i in range(num):
            t = i / gen.sample_rate
            progress = i / num
            freq = 74.0 - 24.0 * progress + 5.0 * math.sin(2 * math.pi * 7.0 * t)
            env = min(1.0, t / 0.04) * (1.0 - progress) ** 1.2
            value = (
                math.sin(2 * math.pi * freq * t)
                + 0.45 * math.sin(2 * math.pi * freq * 1.5 * t + 0.8)
                + 0.2 * math.sin(2 * math.pi * freq * 2.02 * t + 2.1)
            )
            noise = (random.random() * 2.0 - 1.0) * 0.15
            samples.append(env * (0.5 * value + noise))
        self.samples = samples


class EliteDeath(Sound):
    """Long falling rumble mixed with crumbling stone."""

    def __init__(self):
        super().__init__()
        gen = self.audio.generator
        duration = 1.4
        num = int(gen.sample_rate * duration)
        samples = []
        for i in range(num):
            t = i / gen.sample_rate
            progress = i / num
            freq = 96.0 - 70.0 * progress
            env = min(1.0, t / 0.03) * (1.0 - progress) ** 1.3
            rumble = math.sin(2 * math.pi * freq * t)
            crack = math.sin(2 * math.pi * (420.0 - 300.0 * progress) * t)
            noise = (random.random() * 2.0 - 1.0) * 0.22
            samples.append(env * (0.5 * rumble + 0.18 * crack + noise))
        self.samples = samples
