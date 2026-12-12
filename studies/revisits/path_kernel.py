"""Build the optional C++ replay kernel in a temporary directory."""

import ctypes
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


class Kernel:
    def __init__(self):
        with TemporaryDirectory() as directory:
            binary = Path(directory) / "paths.so"
            source = Path(__file__).resolve().with_name("paths.cpp")
            subprocess.run(
                [
                    "g++",
                    "-O3",
                    "-Wall",
                    "-Wextra",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    str(source),
                    "-o",
                    str(binary),
                ],
                check=True,
            )
            self.lib = ctypes.CDLL(str(binary))
        grid = np.ctypeslib.ndpointer(dtype=np.uint8, shape=(4096,), flags="C_CONTIGUOUS")
        self.buf = np.empty(4, np.int32)
        tail = [ctypes.c_int, ctypes.c_int, np.ctypeslib.ndpointer(dtype=np.int32, shape=(4,))]
        self.lib.route_features.argtypes = [grid, *tail]
        self.lib.play.argtypes = [grid, grid, *tail]
        self.lib.route_features.restype = self.lib.play.restype = None

    def features(self, clean, s, g):
        assert 0 <= s < 4096 and 0 <= g < 4096 and s != g and clean[s] and clean[g]
        self.lib.route_features(clean, s, g, self.buf)
        return tuple(map(int, self.buf[:2]))

    def play(self, clean, display, s, g):
        assert 0 <= s < 4096 and 0 <= g < 4096 and s != g and clean[s] and clean[g]
        self.lib.play(clean, display, s, g, self.buf)
        return tuple(map(int, self.buf))
