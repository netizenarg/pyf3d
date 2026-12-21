"""A dark, bass-heavy procedural nocturne."""

from media.music import Music


# Bass notes are split into a sub layer and a moving upper layer.  The pad and
# arpeggio voicings sit in the mid-range.
CHORDS = {
    "cm": {
        "sub": 24,                   # C1
        "root": 36,                  # C2
        "arp": 48,                   # C3
        "pad": (48, 51, 55, 60),     # C3, Eb3, G3, C4
    },
    "ab": {
        "sub": 32,                   # Ab1
        "root": 44,                  # Ab2
        "arp": 56,                   # Ab3
        "pad": (44, 51, 56, 60),     # Ab2, Eb3, Ab3, C4
    },
    "bb": {
        "sub": 34,                   # Bb1
        "root": 46,                  # Bb2
        "arp": 58,                   # Bb3
        "pad": (46, 53, 58, 62),     # Bb2, F3, Bb3, D4
    },
    "fm": {
        "sub": 29,                   # F1
        "root": 41,                  # F2
        "arp": 53,                   # F3
        "pad": (41, 48, 53, 56),     # F2, C3, F3, Ab3
    },
    "eb": {
        "sub": 27,                   # Eb1
        "root": 39,                  # Eb2
        "arp": 51,                   # Eb3
        "pad": (39, 46, 51, 55),     # Eb2, Bb2, Eb3, G3
    },
}

A_PROGRESSION = ("cm", "ab", "bb", "fm", "cm", "ab", "bb", "cm")
B_PROGRESSION = ("cm", "eb", "ab", "fm", "cm", "ab", "bb", "cm")
C_PROGRESSION = ("ab", "eb", "bb", "fm", "ab", "eb", "bb", "cm")
OUTRO_PROGRESSION = ("cm", "cm", "ab", "bb", "cm", "fm", "cm", "cm")

# Each phrase is (note number, beat offset, duration in beats) over eight bars.
LEAD_PHRASES = {
    "a": (
        (72, 0.0, 1.0), (75, 1.0, 0.5), (79, 1.5, 1.0), (77, 2.5, 0.5),
        (75, 3.0, 1.0), (74, 4.0, 0.5), (72, 4.5, 1.5), (67, 6.0, 0.5),
        (70, 6.5, 1.5), (72, 8.0, 0.5), (75, 8.5, 0.5), (80, 9.0, 1.0),
        (79, 10.0, 0.5), (77, 10.5, 0.5), (75, 11.0, 1.0), (72, 12.0, 1.0),
        (70, 13.0, 0.5), (68, 13.5, 0.5), (67, 14.0, 1.0), (65, 16.0, 0.5),
        (68, 16.5, 0.5), (72, 17.0, 1.0), (75, 18.0, 0.5), (74, 18.5, 0.5),
        (72, 19.0, 1.0), (68, 20.0, 1.0), (67, 21.0, 0.5), (65, 21.5, 1.0),
        (72, 22.5, 0.5), (75, 23.0, 1.0), (74, 24.0, 0.5), (77, 24.5, 0.5),
        (79, 25.0, 1.0), (77, 26.0, 0.5), (74, 26.5, 0.5), (70, 27.0, 1.0),
        (72, 28.0, 1.0), (67, 29.0, 0.5), (75, 29.5, 0.5), (74, 30.0, 1.0),
        (72, 31.0, 1.0),
    ),
    "b": (
        (72, 0.0, 0.75), (75, 0.75, 0.25), (79, 1.0, 1.0), (77, 2.0, 0.5),
        (75, 2.5, 0.5), (74, 3.0, 1.0), (70, 4.0, 0.5), (75, 4.5, 0.5),
        (79, 5.0, 1.0), (77, 6.0, 0.5), (75, 6.5, 0.5), (74, 7.0, 0.5),
        (72, 8.0, 0.5), (75, 8.5, 0.5), (80, 9.0, 1.0), (79, 10.0, 0.5),
        (77, 10.5, 0.5), (75, 11.0, 1.0), (72, 12.0, 1.0), (68, 13.0, 0.5),
        (72, 13.5, 0.5), (75, 14.0, 1.0), (74, 15.0, 0.5), (72, 15.5, 0.5),
        (67, 16.0, 0.5), (72, 16.5, 0.5), (75, 17.0, 1.0), (79, 18.0, 0.5),
        (77, 18.5, 0.5), (75, 19.0, 1.0), (68, 20.0, 0.5), (72, 20.5, 0.5),
        (75, 21.0, 1.0), (72, 22.0, 0.5), (70, 22.5, 0.5), (68, 23.0, 1.0),
        (70, 24.0, 0.5), (74, 24.5, 0.5), (77, 25.0, 1.0), (74, 26.0, 0.5),
        (72, 26.5, 0.5), (70, 27.0, 1.0), (72, 28.0, 0.75), (75, 28.75, 0.25),
        (74, 29.0, 0.5), (72, 29.5, 1.5), (67, 31.0, 1.0),
    ),
    "c": (
        (72, 0.0, 2.0), (75, 2.0, 2.0), (70, 4.0, 2.0), (67, 6.0, 2.0),
        (74, 8.0, 2.0), (77, 10.0, 2.0), (72, 12.0, 2.0), (68, 14.0, 2.0),
        (75, 16.0, 2.0), (72, 18.0, 2.0), (70, 20.0, 2.0), (67, 22.0, 2.0),
        (77, 24.0, 2.0), (74, 26.0, 2.0), (72, 28.0, 2.0), (67, 30.0, 2.0),
    ),
    "outro": (
        (72, 0.0, 2.0), (67, 2.0, 2.0), (75, 4.0, 2.0), (74, 6.0, 2.0),
        (72, 8.0, 2.0), (68, 10.0, 2.0), (74, 12.0, 2.0), (77, 14.0, 2.0),
        (72, 16.0, 2.0), (67, 18.0, 2.0), (68, 20.0, 2.0), (72, 22.0, 2.0),
        (75, 24.0, 2.0), (74, 26.0, 2.0), (72, 28.0, 3.5),
    ),
}

# Eight sections of eight bars each: 64 bars / 256 beats, about 2:14 at 115 BPM.
SECTIONS = (
    {"progression": A_PROGRESSION, "lead": "a", "rhythm": "sparse",
     "bass": "simple", "drums": "light", "drum_start": 4, "drum_end": 8},
    {"progression": B_PROGRESSION, "lead": "b", "rhythm": "pulse",
     "bass": "drive", "drums": "full", "drum_start": 0, "drum_end": 8},
    {"progression": A_PROGRESSION, "lead": "a", "rhythm": "pulse",
     "bass": "drive", "drums": "full", "drum_start": 0, "drum_end": 8},
    {"progression": C_PROGRESSION, "lead": "c", "rhythm": "sparse",
     "bass": "drive", "drums": "light", "drum_start": 0, "drum_end": 8},
    {"progression": B_PROGRESSION, "lead": "b", "rhythm": "pulse",
     "bass": "drive", "drums": "full", "drum_start": 0, "drum_end": 8},
    {"progression": A_PROGRESSION, "lead": "a", "rhythm": "pulse",
     "bass": "drive", "drums": "full", "drum_start": 0, "drum_end": 8},
    {"progression": B_PROGRESSION, "lead": "b", "rhythm": "pulse",
     "bass": "drive", "drums": "full", "drum_start": 0, "drum_end": 6},
    {"progression": OUTRO_PROGRESSION, "lead": "outro", "rhythm": "none",
     "bass": "simple", "drums": "none", "drum_start": 0, "drum_end": 0},
)

SECTION_BEATS = 8 * 4


class Nocturne(Music):
    """Procedural C-minor nocturne with sub-bass, pad and a triangle lead."""

    def __init__(self, sample_rate=44100):
        self._tempo = 115
        self._loop_factor = 1.0
        self.solo_enabled = True
        self.accompaniment_enabled = True
        self._bass_wave = "sine"
        self._rhythm_wave = "triangle"
        self._lead_wave = "triangle"
        self._pad_wave = "organ"
        super().__init__(sample_rate)

    def _add_bass(self, chord, bar_beat, style):
        self.bass_line.append((chord["sub"], bar_beat, 3.95))
        if style == "simple":
            self.bass_line.append((chord["root"], bar_beat, 3.9))
            return
        for offset, duration in ((0.0, 1.5), (1.5, 0.5), (2.0, 0.95),
                                 (3.0, 0.5)):
            self.bass_line.append((chord["root"], bar_beat + offset, duration))
        self.bass_line.append((chord["root"] + 12, bar_beat + 3.5, 0.35))

    def _add_pad(self, chord, bar_beat):
        for note in chord["pad"]:
            self.accompaniment_part.append((note, bar_beat, 4.0))

    def _add_rhythm(self, chord, bar_beat, style):
        root = chord["arp"]
        if style == "sparse":
            pattern = ((0.0, root), (1.5, root + 7), (2.5, root),
                       (3.25, root + 7))
            for offset, note in pattern:
                self.rhythm_guitar.append((note, bar_beat + offset, 0.4))
            return
        for index in range(8):
            note = root if index % 2 == 0 else root + 7
            self.rhythm_guitar.append((note, bar_beat + index * 0.5, 0.38))

    def _add_drums(self, bar_beat, mode):
        self.drum_pattern.extend([
            ("kick", bar_beat),
            ("kick", bar_beat + 2.5),
            ("snare", bar_beat + 1.0),
            ("snare", bar_beat + 3.0),
        ])
        if mode == "full":
            for offset in (0.5, 1.5, 2.5, 3.5):
                self.drum_pattern.append(("hihat", bar_beat + offset))

    def generate_notes(self):
        self.bass_line.clear()
        self.rhythm_guitar.clear()
        self.solo_part.clear()
        self.accompaniment_part.clear()
        self.drum_pattern.clear()

        for section_index, section in enumerate(SECTIONS):
            section_beat = section_index * SECTION_BEATS
            for bar_index, chord_name in enumerate(section["progression"]):
                bar_beat = section_beat + bar_index * 4
                chord = CHORDS[chord_name]
                self._add_bass(chord, bar_beat, section["bass"])
                self._add_pad(chord, bar_beat)
                if section["rhythm"] != "none":
                    self._add_rhythm(chord, bar_beat, section["rhythm"])
                if (section["drums"] != "none"
                        and section["drum_start"] <= bar_index < section["drum_end"]):
                    self._add_drums(bar_beat, section["drums"])

            for note, offset, duration in LEAD_PHRASES[section["lead"]]:
                self.solo_part.append(
                    (note, section_beat + offset, duration))
