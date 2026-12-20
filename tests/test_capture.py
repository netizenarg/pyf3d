"""Headless tests for screenshot encoding and video recording helpers."""

import datetime
import shutil
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

import numpy

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capture import (  # noqa: E402
    VideoRecorder,
    capture_screenshot,
    encode_png,
    parse_ffmpeg_params,
    timestamp_name,
)
from config import Config  # noqa: E402


def decode_png(data):
    """Minimal PNG decoder for the filter-0 RGB/RGBA files we produce."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    offset = 8
    chunks = {}
    while offset < len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        payload = data[offset + 8:offset + 8 + length]
        chunks.setdefault(kind, []).append(payload)
        offset += 12 + length
    width, height, depth, color_type, _, _, _ = struct.unpack(
        ">IIBBBBB", chunks[b"IHDR"][0]
    )
    assert depth == 8
    channels = {2: 3, 6: 4}[color_type]
    raw = zlib.decompress(b"".join(chunks[b"IDAT"]))
    stride = width * channels + 1
    rows = []
    for y in range(height):
        row = raw[y * stride:(y + 1) * stride]
        assert row[0] == 0
        rows.append(numpy.frombuffer(row[1:], dtype=numpy.uint8))
    return numpy.stack(rows).reshape(height, width, channels)


class CaptureTests(unittest.TestCase):
    def test_config_has_capture_directories(self):
        self.assertEqual(Config.defaults["screenshots_dir"], "screenshots")
        self.assertEqual(Config.defaults["streamings_dir"], "streamings")

    def test_config_has_ffmpeg_settings(self):
        self.assertEqual(Config.defaults["ffmpeg_path"], "ffmpeg")
        self.assertEqual(Config.defaults["ffmpeg_params"], [])

    def test_parse_ffmpeg_params_accepts_string_or_list(self):
        self.assertEqual(
            parse_ffmpeg_params("-preset fast -crf 20"),
            ["-preset", "fast", "-crf", "20"],
        )
        self.assertEqual(
            parse_ffmpeg_params(["-preset", "fast", "-crf", "20"]),
            ["-preset", "fast", "-crf", "20"],
        )
        self.assertEqual(parse_ffmpeg_params(None), [])
        self.assertEqual(parse_ffmpeg_params(""), [])

    def test_video_recorder_passes_configured_ffmpeg_and_params(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("capture.subprocess.Popen") as popen, \
                    mock.patch("capture.os.path.isfile", return_value=True):
                recorder = VideoRecorder(
                    ffmpeg="/custom/ffmpeg",
                    extra_params=["-preset", "fast"],
                )
                path = recorder.start(
                    tmp, 4, 4, now=0.0,
                    timestamp=datetime.datetime(2026, 1, 2, 3, 4, 5),
                )
                command = popen.call_args.args[0]
                self.assertEqual(command[0], "/custom/ffmpeg")
                self.assertEqual(command[-3:], ["-preset", "fast", str(path)])

    def test_timestamp_uses_requested_format(self):
        moment = datetime.datetime(2026, 12, 20, 18, 48, 37)
        self.assertEqual(timestamp_name(moment), "20261220184837")

    def test_png_round_trip_rgb(self):
        frame = numpy.arange(5 * 7 * 3, dtype=numpy.uint8).reshape(5, 7, 3)
        decoded = decode_png(encode_png(frame))
        numpy.testing.assert_array_equal(decoded, frame)

    def test_png_round_trip_rgba(self):
        frame = numpy.arange(4 * 6 * 4, dtype=numpy.uint8).reshape(4, 6, 4)
        decoded = decode_png(encode_png(frame))
        numpy.testing.assert_array_equal(decoded, frame)

    def test_screenshot_uses_directory_and_timestamp(self):
        frame = numpy.zeros((3, 4, 3), dtype=numpy.uint8)
        moment = datetime.datetime(2026, 1, 2, 3, 4, 5)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("capture.read_framebuffer", return_value=frame):
                path = capture_screenshot(tmp, 4, 3, now=moment)
            self.assertEqual(path, Path(tmp) / "20260102030405.png")
            self.assertTrue(path.is_file())
            numpy.testing.assert_array_equal(decode_png(path.read_bytes()), frame)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg is not installed")
    def test_video_recorder_writes_playable_mp4(self):
        with tempfile.TemporaryDirectory() as tmp:
            recorder = VideoRecorder(fps=30)
            path = recorder.start(tmp, 15, 15, now=0.0)
            for index in range(3):
                frame = numpy.full((15, 15, 3), index * 80, dtype=numpy.uint8)
                recorder.capture(frame, now=index / 30.0)
            saved = recorder.stop()
            self.assertEqual(saved, path)
            self.assertFalse(recorder.is_recording)
            self.assertTrue(path.is_file())
            self.assertGreater(path.stat().st_size, 0)
            self.assertIn(b"ftyp", path.read_bytes()[:32])


if __name__ == "__main__":
    unittest.main()
