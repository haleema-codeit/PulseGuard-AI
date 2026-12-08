"""Project-wide compatibility shims.

OpenCV wheels on some Python/macOS combinations ship without FFmpeg support.
The app and tests need MP4 read/write support, so we install a lightweight
fallback that delegates to the imageio-ffmpeg backend without changing the
rest of the app code.
"""

from __future__ import annotations

import os

import cv2
import numpy as np


def _ffmpeg_binary() -> str | None:
    try:
        import imageio_ffmpeg
        path = imageio_ffmpeg.get_ffmpeg_exe()
        if path and os.path.exists(path):
            return path
    except Exception:
        pass
    return None


def _has_ffmpeg_backend() -> bool:
    try:
        info = cv2.getBuildInformation()
        return "FFMPEG:                      YES" in info or "FFMPEG: YES" in info or "FFMPEG:                  YES" in info
    except Exception:
        return False


if not _has_ffmpeg_backend():
    try:
        import imageio
    except Exception:
        imageio = None

    if imageio is not None and _ffmpeg_binary():
        class _FallbackVideoWriter:
            def __init__(self, filename, fourcc, fps, frameSize):
                self.filename = str(filename)
                self.fps = float(fps) if fps and fps > 0 else 15.0
                self.width = int(frameSize[0])
                self.height = int(frameSize[1])
                self._writer = imageio.get_writer(
                    self.filename,
                    format="FFMPEG",
                    fps=self.fps,
                    codec="libx264",
                    pixelformat="yuv420p",
                )
                self._closed = False

            def isOpened(self):
                return not self._closed

            def write(self, frame):
                if self._closed:
                    raise IOError("VideoWriter is not open")
                arr = np.asarray(frame)
                if arr.ndim == 2:
                    arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                arr = arr.astype(np.uint8, copy=False)
                if arr.shape[:2] != (self.height, self.width):
                    arr = cv2.resize(arr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
                self._writer.append_data(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))

            def release(self):
                if self._closed:
                    return
                try:
                    self._writer.close()
                except Exception:
                    pass
                self._closed = True

        class _FallbackVideoCapture:
            def __init__(self, path):
                self._path = str(path)
                self._reader = None
                self._iterator = None
                self._frame_index = 0
                self._closed = False
                self._meta = {}
                self._open()

            def _open(self):
                if not os.path.exists(self._path):
                    self._reader = None
                    self._iterator = None
                    self._closed = True
                    return False
                try:
                    meta_reader = imageio.get_reader(self._path, format="FFMPEG")
                    try:
                        first = meta_reader.get_data(0)
                        self._meta["shape"] = np.asarray(first).shape
                    except Exception:
                        pass
                    self._meta.setdefault("fps", getattr(meta_reader, "fps", 15.0))
                    self._meta.setdefault("nframes", getattr(meta_reader, "nframes", 0))
                    meta_reader.close()

                    self._reader = imageio.get_reader(self._path, format="FFMPEG")
                    self._iterator = iter(self._reader)
                    self._closed = False
                    return True
                except Exception:
                    self._reader = None
                    self._iterator = None
                    self._closed = True
                    return False

            def isOpened(self):
                return self._reader is not None and not self._closed

            def get(self, prop):
                shape = self._meta.get("shape")
                if prop == cv2.CAP_PROP_FPS:
                    return float(self._meta.get("fps", 15.0))
                if prop == cv2.CAP_PROP_FRAME_WIDTH:
                    return int(shape[1]) if shape and len(shape) >= 3 else 0
                if prop == cv2.CAP_PROP_FRAME_HEIGHT:
                    return int(shape[0]) if shape and len(shape) >= 3 else 0
                if prop == cv2.CAP_PROP_FRAME_COUNT:
                    return int(self._meta.get("nframes", 0))
                return 0.0

            def read(self):
                if not self.isOpened():
                    return False, None
                try:
                    frame = next(self._iterator)
                    self._frame_index += 1
                    return True, cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR)
                except StopIteration:
                    self._closed = True
                    return False, None
                except Exception:
                    self._closed = True
                    return False, None

            def release(self):
                if self._reader is not None:
                    try:
                        self._reader.close()
                    except Exception:
                        pass
                    self._reader = None
                self._iterator = None
                self._closed = True

        cv2.VideoWriter = _FallbackVideoWriter
        cv2.VideoCapture = _FallbackVideoCapture
