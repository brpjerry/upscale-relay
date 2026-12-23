"""Recognizing a decoded frame that repeats the one before (decode thread).

Animation often holds a drawing for two or three frames, and the model would
give the same picture for each. In a compressed source the repeats are rarely
identical, so a repeat is a frame this close to the one last given to the
model, in 8-bit levels:

- no 8x8 block of any plane differs by more than ``BLOCK`` on average: a
  mouth or an eye that moves changes its blocks by ten levels and more;
- no single sample differs by more than ``SAMPLE``: a spark of a few pixels
  is too small to move a block's average;
- the whole plane differs by no more than ``PLANE`` on average: a slow fade
  changes every block by less than ``BLOCK``.

Comparing with the frame last given to the model, not with the previous one,
keeps small changes from adding up past these limits. They are limits for the
source's samples: the model may enlarge a difference.
"""

from __future__ import annotations

import re

import av
import numpy as np

BLOCK = 1.0
SAMPLE = 8
PLANE = 0.1
_N = 8  # block edge, in samples of the plane
# Rows compared first: most frames differ from the last one all over.
_PROBE = 16
# Unsigned little-endian samples of up to 16 bits, no two components mixed
# except P010's and NV12's chroma. Other layouts are not compared: every
# frame is new.
_FORMATS = re.compile(r"(yuvj?4[0-4][0-4]p|gbrp|gray|nv12|p0)((9|1\d)le)?")


class HeldFrames:
    def __init__(self, exact: bool):
        """``exact``: only frames identical in every sample are repeats."""
        self._exact = exact
        self.reset()

    def reset(self) -> None:
        self._shape: tuple | None = None
        self._last: list[np.ndarray] = []  # views that keep their frame alive

    def repeats(self, frame: av.VideoFrame) -> bool:
        """Whether ``frame`` repeats the last one this returned False for."""
        if not _FORMATS.fullmatch(frame.format.name) or any(
                plane.line_size < 0 for plane in frame.planes):  # stored bottom up
            self.reset()
            return False
        # Where the chroma samples sit changes the RGB picture made from them.
        shape = (frame.format.name, frame.width, frame.height, frame.chroma_location)
        planes, level = _planes(frame)
        if shape == self._shape and all(
            self._close(now, last, level) for now, last in zip(planes, self._last)
        ):
            return True
        self._shape, self._last = shape, planes
        return False

    def _close(self, now: np.ndarray, last: np.ndarray, level: int) -> bool:
        if self._exact:
            return (np.array_equal(now[::_PROBE], last[::_PROBE])
                    and np.array_equal(now, last))
        limit = SAMPLE * level
        if _difference(now[::_PROBE], last[::_PROBE]).max() > limit:
            return False
        difference = _difference(now, last)
        if difference.max() > limit:
            return False
        if (_blocks(difference).max() > BLOCK * level
                or difference.sum(dtype=np.uint64) > PLANE * level * difference.size):
            return False
        # What whole blocks may leave over: the bottom, the right, their corner.
        return all(
            _blocks(edge).max() <= BLOCK * level
            for edge in (difference[-_N:], difference[:, -_N:], difference[-_N:, -_N:]))


def _difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.maximum(a, b) - np.minimum(a, b)  # unsigned samples: no wrap-around


def _blocks(difference: np.ndarray) -> np.ndarray:
    """The average of each whole block."""
    rows, columns = (min(_N, size) for size in difference.shape)
    height, width = difference.shape[0] // rows, difference.shape[1] // columns
    part = difference[:height * rows, :width * columns]
    sums = part.reshape(height, rows, -1).sum(axis=1, dtype=np.uint32)
    return sums.reshape(height, width, columns).sum(axis=2) / (rows * columns)


def _planes(frame: av.VideoFrame) -> tuple[list[np.ndarray], int]:
    """The frame's samples, without a copy, and how much of them is one 8-bit level."""
    components = frame.format.components
    bits = components[0].bits
    # P010 and its relatives keep their samples in the high bits of 16.
    level = 1 << ((16 if frame.format.name.startswith("p0") else bits) - 8)
    dtype = np.dtype(np.uint8) if bits <= 8 else np.dtype("<u2")
    planes = []
    for index, plane in enumerate(frame.planes):
        samples = plane.width * sum(component.plane == index for component in components)
        planes.append(np.ndarray(
            (plane.height, samples), dtype, buffer=plane,
            strides=(plane.line_size, dtype.itemsize)))
    return planes, level
