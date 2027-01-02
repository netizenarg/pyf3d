from media.track_sequences import TRACK07
from media.music import Music

TICKS_PER_BEAT = 16


def _notes(rows):
    return [
        (note, start / TICKS_PER_BEAT, duration / TICKS_PER_BEAT)
        for note, start, duration in rows
    ]


def _drums(rows):
    return [
        (drum_type, tick / TICKS_PER_BEAT)
        for drum_type, tick in rows
    ]


class Track07(Music):
    """Slow electronic ballad with a warm lead and soft pads."""

    def __init__(self, sample_rate=44100):
        self._tempo = TRACK07["tempo"]
        self._loop_factor = 1.0
        self.drums_enabled = True
        self.solo_enabled = True
        self.accompaniment_enabled = True
        self._bass_wave = "sawtooth"
        self._rhythm_wave = "sawtooth"
        self._lead_wave = "sine"
        self._pad_wave = "triangle"
        self._rhythm_add_fifth = False
        super().__init__(sample_rate)

    def generate_notes(self):
        self.bass_line = _notes(TRACK07["bass_line"])
        self.rhythm_guitar = _notes(TRACK07["rhythm_guitar"])
        self.solo_part = _notes(TRACK07["solo_part"])
        self.accompaniment_part = _notes(TRACK07["accompaniment_part"])
        self.drum_pattern = _drums(TRACK07["drum_pattern"])


ISeeFire = Track07
