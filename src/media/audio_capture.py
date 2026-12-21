"""In-process audio capture for gameplay video recordings.

All game audio is generated as mono PCM samples and played through
:class:`media.audio.Audio`.  ``AudioRecorder`` acts as a capture sink for
those samples and a background thread mixes them in real time into a
temporary WAV file.  The video recorder later muxes that WAV with the video
stream.
"""

import logging
import os
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy


class AudioRecorder:
    """Mix tapped game audio in a background thread into a WAV file."""

    def __init__(self, sample_rate=44100, chunk_duration=0.05):
        self.sample_rate = int(sample_rate)
        self.chunk_duration = max(0.01, float(chunk_duration))

        self._lock = threading.Lock()
        self._events = []
        self._active = False
        self._stop_event = threading.Event()
        self._thread = None
        self._path = None
        self._start_time = None
        self._produced = 0.0
        self._error = None

    @property
    def is_recording(self):
        return self._active

    @property
    def path(self):
        return self._path

    def start(self, path=None):
        """Start capturing audio and return the temporary WAV path."""
        if self._active:
            raise RuntimeError("Audio recording is already active")

        if path is None:
            fd, path = tempfile.mkstemp(prefix="pyf3d_audio_", suffix=".wav")
            os.close(fd)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            self._events.clear()
        self._path = path
        self._active = True
        self._stop_event = threading.Event()
        self._start_time = time.monotonic()
        self._produced = 0.0
        self._error = None
        self._thread = threading.Thread(
            target=self._run,
            name="audio-recorder",
            daemon=True,
        )
        self._thread.start()
        return path

    def stop(self):
        """Stop the audio thread, finalize the WAV file and return its path."""
        if not self._active and self._thread is None:
            return self._path

        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
            if thread.is_alive():
                logging.error("Audio recorder thread did not stop in time")
        self._active = False
        self._thread = None
        with self._lock:
            self._events.clear()
        return self._path

    # ------------------------------------------------------------------
    # Audio sink interface used by media.audio.Audio
    # ------------------------------------------------------------------
    def add_samples(self, samples, sample_rate):
        """Queue floating-point mono samples for the recording."""
        if not self._active:
            return
        data = numpy.array(samples, dtype=numpy.float32, copy=True).reshape(-1)
        if data.size == 0:
            return
        self._queue_samples(data, sample_rate)

    def add_pcm(self, pcm_bytes, sample_rate):
        """Queue 16-bit little-endian mono PCM bytes for the recording."""
        if not self._active:
            return
        data = numpy.frombuffer(pcm_bytes, dtype="<i2").astype(numpy.float32)
        if data.size == 0:
            return
        data /= 32768.0
        self._queue_samples(data, sample_rate)

    def _queue_samples(self, data, sample_rate):
        now = time.monotonic()
        if int(sample_rate) != self.sample_rate:
            data = self._resample(data, int(sample_rate))
        start = max(0.0, now - self._start_time)
        with self._lock:
            self._events.append((start, data))

    def _resample(self, data, source_rate):
        if source_rate <= 0 or data.size <= 1:
            return data
        if source_rate == self.sample_rate:
            return data
        out_len = max(1, int(round(data.size * self.sample_rate / source_rate)))
        old_x = numpy.arange(data.size, dtype=numpy.float64)
        new_x = numpy.linspace(0.0, data.size - 1, out_len)
        return numpy.interp(new_x, old_x, data).astype(numpy.float32)

    # ------------------------------------------------------------------
    # Background mixing/writing thread
    # ------------------------------------------------------------------
    def _run(self):
        try:
            with wave.open(str(self._path), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(self.sample_rate)
                while True:
                    self._write_ready_chunks(wav, final=False)
                    if self._stop_event.is_set():
                        break
                    elapsed = time.monotonic() - self._start_time
                    next_due = self._produced + self.chunk_duration
                    wait = next_due - elapsed
                    self._stop_event.wait(timeout=max(0.001, min(wait, self.chunk_duration)))
                self._write_ready_chunks(wav, final=True)
        except Exception as err:
            self._error = err
            logging.error("Audio capture failed: %s", err)

    def _write_ready_chunks(self, wav, final):
        elapsed = time.monotonic() - self._start_time
        while True:
            chunk_end = self._produced + self.chunk_duration
            if final:
                if self._produced >= elapsed:
                    break
            elif chunk_end > elapsed:
                break
            wav.writeframes(self._render_chunk(self._produced, self.chunk_duration))
            self._produced += self.chunk_duration

    def _render_chunk(self, chunk_start, duration):
        num_samples = max(1, int(round(duration * self.sample_rate)))
        chunk_end = chunk_start + duration
        mixed = numpy.zeros(num_samples, dtype=numpy.float32)

        with self._lock:
            remaining = []
            for start, samples in self._events:
                length = samples.size / self.sample_rate
                end = start + length
                if end <= chunk_start:
                    continue
                if start < chunk_end:
                    overlap_start = max(start, chunk_start)
                    overlap_end = min(end, chunk_end)
                    out_offset = max(
                        0,
                        int(round((overlap_start - chunk_start) * self.sample_rate)),
                    )
                    src_offset = max(
                        0,
                        int(round((overlap_start - start) * self.sample_rate)),
                    )
                    count = min(
                        int(round((overlap_end - overlap_start) * self.sample_rate)),
                        num_samples - out_offset,
                        samples.size - src_offset,
                    )
                    if count > 0:
                        mixed[out_offset:out_offset + count] += (
                            samples[src_offset:src_offset + count]
                        )
                    if end > chunk_end:
                        remaining.append((start, samples))
                else:
                    remaining.append((start, samples))
            self._events = remaining

        numpy.clip(mixed, -1.0, 1.0, out=mixed)
        return (mixed * 32767.0).astype("<i2").tobytes()
