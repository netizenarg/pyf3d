"""Screenshot and gameplay video capture helpers.

Screenshots are encoded as PNG without external image libraries.  Video
recording streams raw RGB frames from the framebuffer into ``ffmpeg`` which
encodes an ``.mp4`` file.
"""

import datetime
import logging
import os
import shlex
import shutil
import struct
import subprocess
import time
import zlib
from pathlib import Path

import numpy

DEFAULT_VIDEO_FPS = 30

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def timestamp_name(now=None):
    """Return the local timestamp used for screenshot/video file names."""
    if now is None:
        now = datetime.datetime.now()
    return now.strftime("%Y%m%d%H%M%S")


def parse_ffmpeg_params(params):
    """Normalize configured ffmpeg parameters to a list of arguments.

    ``params`` may be a list of arguments or a shell-like string such as
    ``"-preset fast -crf 20"``.
    """
    if params is None:
        return []
    if isinstance(params, str):
        return shlex.split(params)
    if isinstance(params, (list, tuple)):
        return [str(param) for param in params]
    raise ValueError("ffmpeg_params must be a string or a list of strings")


def _png_chunk(kind, data):
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def encode_png(rgb):
    """Encode an HxWx3 (or HxWx4) uint8 array as a PNG bytestring."""
    frame = numpy.ascontiguousarray(rgb, dtype=numpy.uint8)
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError("PNG frame must be an HxWx3 or HxWx4 uint8 array")
    height, width, channels = frame.shape
    if width <= 0 or height <= 0:
        raise ValueError("PNG frame must have a non-zero size")

    color_type = 2 if channels == 3 else 6
    raw = numpy.empty((height, width * channels + 1), dtype=numpy.uint8)
    raw[:, 0] = 0  # PNG filter type 0 (None) on every scanline
    raw[:, 1:] = frame.reshape(height, width * channels)

    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return b"".join((
        _PNG_SIGNATURE,
        _png_chunk(b"IHDR", header),
        _png_chunk(b"IDAT", zlib.compress(raw.tobytes(), level=6)),
        _png_chunk(b"IEND", b""),
    ))


def write_png(path, rgb):
    """Write an HxWx3 uint8 array to ``path``, creating parent directories."""
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_png(rgb))
    return path


def read_framebuffer(width, height):
    """Read the current OpenGL back buffer as a top-down HxWx3 RGB array."""
    from OpenGL.GL import (
        GL_BACK,
        GL_PACK_ALIGNMENT,
        GL_RGB,
        GL_UNSIGNED_BYTE,
        glPixelStorei,
        glReadBuffer,
        glReadPixels,
    )

    if width <= 0 or height <= 0:
        raise ValueError("Framebuffer size must be positive")

    glReadBuffer(GL_BACK)
    glPixelStorei(GL_PACK_ALIGNMENT, 1)
    try:
        data = glReadPixels(0, 0, width, height, GL_RGB, GL_UNSIGNED_BYTE)
    finally:
        glPixelStorei(GL_PACK_ALIGNMENT, 4)

    frame = numpy.frombuffer(data, dtype=numpy.uint8).reshape(height, width, 3)
    # OpenGL's origin is bottom-left, PNG's is top-left.
    return numpy.ascontiguousarray(frame[::-1])


def capture_screenshot(directory, width, height, now=None):
    """Capture the current framebuffer into ``directory/YYYYMMDDHHMMSS.png``."""
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{timestamp_name(now)}.png"
    write_png(path, read_framebuffer(width, height))
    return path


class VideoRecorder:
    """Record rendered frames to an MP4 file through an ffmpeg subprocess.

    Frames are sampled at a fixed frame rate based on a monotonic clock.  If
    the game renders slower than the target rate, the current frame is
    repeated to preserve real-time playback speed.
    """

    def __init__(self, fps=DEFAULT_VIDEO_FPS, ffmpeg="ffmpeg",
                 extra_params=None, max_catchup_frames=5):
        if fps <= 0:
            raise ValueError("Video frame rate must be positive")
        self.fps = fps
        self.frame_interval = 1.0 / fps
        self.ffmpeg = str(ffmpeg or "ffmpeg")
        self.extra_params = parse_ffmpeg_params(extra_params)
        self.max_catchup_frames = max(1, int(max_catchup_frames))

        self._process = None
        self._path = None
        self._width = 0
        self._height = 0
        self._next_frame_time = None
        self.frames_written = 0

    @property
    def is_recording(self):
        return self._process is not None

    @property
    def width(self):
        return self._width

    @property
    def height(self):
        return self._height

    @property
    def path(self):
        return self._path

    def start(self, directory, width, height, now=None, timestamp=None):
        """Start recording into ``directory/YYYYMMDDHHMMSS.mp4``.

        ``now`` is the initial monotonic clock value used for frame pacing;
        ``timestamp`` optionally overrides the local time used in the file
        name.
        """
        if self.is_recording:
            raise RuntimeError("Video recording is already active")
        if width <= 0 or height <= 0:
            raise ValueError("Video frame size must be positive")

        configured_ffmpeg = os.path.expandvars(os.path.expanduser(self.ffmpeg))
        executable = shutil.which(configured_ffmpeg) or configured_ffmpeg
        if not os.path.isfile(executable):
            raise FileNotFoundError(
                f"ffmpeg executable not found: {configured_ffmpeg!r}. "
                "Install ffmpeg or set ffmpeg_path in config.json."
            )

        directory = Path(directory).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{timestamp_name(timestamp)}.mp4"

        command = [
            executable,
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{width}x{height}",
            "-r", str(self.fps),
            "-i", "-",
            "-an",
            # libx264 with yuv420p needs even dimensions.
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            *self.extra_params,
            str(path),
        ]
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as err:
            raise RuntimeError(f"Failed to start ffmpeg: {err}") from err

        self._process = process
        self._path = path
        self._width = width
        self._height = height
        self._next_frame_time = time.monotonic() if now is None else now
        self.frames_written = 0
        return path

    def capture(self, frame, now=None):
        """Feed ``frame`` to ffmpeg if a new video frame is due.

        Returns the number of frames written (including repeated frames used
        to keep playback in real time when the renderer is running slowly).
        """
        if not self.is_recording:
            return 0

        frame = numpy.ascontiguousarray(frame)
        if frame.dtype != numpy.uint8:
            raise ValueError("Video frame must use uint8 values")
        if frame.shape != (self._height, self._width, 3):
            raise ValueError(
                "Video frame size changed; stop recording before resizing"
            )

        if now is None:
            now = time.monotonic()
        if self._next_frame_time is None:
            self._next_frame_time = now
        if now < self._next_frame_time:
            return 0

        data = frame.tobytes()
        written = 0
        try:
            while (
                now >= self._next_frame_time
                and written < self.max_catchup_frames
            ):
                self._process.stdin.write(data)
                written += 1
                self._next_frame_time += self.frame_interval
            self._process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as err:
            logging.error("Video recording failed while writing frames: %s", err)
            self._close_process()
            return written

        # Skip any backlog beyond the catch-up cap instead of accelerating.
        if now >= self._next_frame_time:
            self._next_frame_time = now + self.frame_interval

        self.frames_written += written
        return written

    def stop(self):
        """Stop recording, finalize the MP4 and return its path."""
        return self._close_process()

    def _close_process(self):
        process = self._process
        path = self._path
        if process is None:
            return path

        self._process = None
        self._path = None
        self._width = 0
        self._height = 0
        self._next_frame_time = None

        try:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
        except (BrokenPipeError, OSError):
            pass

        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            logging.error("ffmpeg did not finish in time; terminating recording")
            process.kill()
            process.wait()

        if process.returncode not in (0, None):
            logging.error(
                "ffmpeg exited with code %s while saving %s",
                process.returncode,
                path,
            )
        return path


def mux_audio(video_path, audio_path, ffmpeg="ffmpeg", remove_audio=True):
    """Mux a recorded WAV audio track into an existing MP4 video.

    The video stream is copied without re-encoding; only the audio track is
    encoded to AAC.  On failure the original video-only file is kept.
    """
    video_path = Path(video_path).expanduser()
    audio_path = Path(audio_path).expanduser() if audio_path else None
    temp_output = video_path.with_name(
        f".{video_path.stem}.mux-{os.getpid()}.mp4"
    )

    try:
        if not video_path.is_file() or audio_path is None or not audio_path.is_file():
            logging.error("Cannot mux audio: missing video or audio file")
            return video_path

        configured_ffmpeg = os.path.expandvars(os.path.expanduser(str(ffmpeg or "ffmpeg")))
        executable = shutil.which(configured_ffmpeg) or configured_ffmpeg
        if not os.path.isfile(executable):
            logging.error("ffmpeg executable not found: %r", configured_ffmpeg)
            return video_path

        command = [
            executable,
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-y",
            "-i", str(video_path),
            "-i", str(audio_path),
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "128k",
            "-shortest",
            "-movflags", "+faststart",
            str(temp_output),
        ]
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
        except OSError as err:
            logging.error("Failed to run ffmpeg for audio muxing: %s", err)
            return video_path

        if (
            result.returncode == 0
            and temp_output.is_file()
            and temp_output.stat().st_size > 0
        ):
            os.replace(temp_output, video_path)
        else:
            logging.error(
                "ffmpeg failed to mux audio into %s (exit code %s)",
                video_path,
                result.returncode,
            )
        return video_path
    finally:
        if temp_output.exists():
            try:
                temp_output.unlink()
            except OSError:
                pass
        if remove_audio and audio_path is not None and audio_path.exists():
            try:
                audio_path.unlink()
            except OSError:
                pass
