"""Stand-in for pyrealsense2: serves the synthetic frames of rig.py."""
from types import SimpleNamespace

import cv2

from rig import RIG

stream = SimpleNamespace(depth="depth", color="color")
format = SimpleNamespace(z16="z16", bgr8="bgr8")


class _Frame:
    def __init__(self, data):
        self._data = data

    def get_data(self):
        return self._data


class _Frames:
    # The authors' camera is mounted upside down and they flip its images.
    def __init__(self, colour, depth):
        self._colour = cv2.flip(colour, -1)
        self._depth = cv2.flip(depth, -1)

    def get_color_frame(self):
        return _Frame(self._colour)

    def get_depth_frame(self):
        return _Frame(self._depth)


class config:
    def enable_stream(self, *args):
        """Nothing to configure."""


class align:
    def __init__(self, _stream):
        """The synthetic depth is already aligned to the colour image."""

    def process(self, frames):
        return frames


class _Profile:
    def get_device(self):
        return self

    def first_depth_sensor(self):
        return self

    def get_depth_scale(self):
        return 0.001


class pipeline:
    def start(self, _config):
        return _Profile()

    def get_active_profile(self):
        return _Profile()

    def wait_for_frames(self):
        colour, depth, _ = RIG.advance()
        return _Frames(colour, depth)

    def stop(self):
        """Nothing to stop."""
