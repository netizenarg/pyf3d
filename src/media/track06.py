from media.track_sequences import TRACK06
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


class Track06(Music):
    """Celtic folk tune with a gently sustained minor-mode melody."""

    def __init__(self, sample_rate=44100):
        self._tempo = TRACK06["tempo"]
        self._loop_factor = 1.0
        self.drums_enabled = True
        self.solo_enabled = True
        self.accompaniment_enabled = True
        self._bass_wave = "sawtooth"
        self._rhythm_wave = "triangle"
        self._lead_wave = "triangle"
        self._pad_wave = "organ"
        self._rhythm_add_fifth = False
        super().__init__(sample_rate)

    def generate_notes(self):
        self.bass_line = _notes(TRACK06["bass_line"])
        self.rhythm_guitar = _notes(TRACK06["rhythm_guitar"])
        self.solo_part = _notes(TRACK06["solo_part"])
        self.accompaniment_part = _notes(TRACK06["accompaniment_part"])
        self.drum_pattern = _drums(TRACK06["drum_pattern"])


FlookPod = Track06
