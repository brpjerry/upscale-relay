"""Whether a relay stream keeps up with playback. Free of Qt and mpv.

The player cannot see what the server's model or the network can sustain,
only what arrives: how much video per second of playback, and how often the
buffer runs dry. Watching arrival instead of the server's frame rate also
covers a link too slow for the chosen quality; the advice is the same.
"""
from __future__ import annotations

from collections import deque

# Buffers are still filling after an open or a seek; nothing counts yet.
WARM_UP_S = 15.0
# Repeated rebuffering: this many within the window, and not all from one
# interruption, which can empty a barely refilled buffer twice in a row.
REBUFFERS = 3
REBUFFER_WINDOW_S = 90.0
REBUFFER_SPREAD_S = 20.0
# Below the rate that playback needs: every one of these slices in a row. A
# short network pause spoils one slice, or two that it straddles.
SLICE_S = 10.0
SLOW_SLICES = 3
SLOW_RATE = 0.95


class KeepUpMonitor:
    """Fed about twice a second with what the player observes; says when the
    stream has fallen behind for good rather than hit one interruption."""

    def __init__(self) -> None:
        self.restart()

    def restart(self) -> None:
        """A new stream: an open, a seek, a change of settings."""
        self._warm_at: float | None = None
        self._rebuffers: deque[float] = deque()
        self._starved = False
        self.pause()

    def pause(self) -> None:
        """Arrival says nothing for now (the user paused, the stream has
        ended, the connection is being resumed): measure anew after it."""
        self._slice: tuple[float, float] | None = None  # (time, video received up to)
        self._slow_slices = 0
        self._ran_dry = False

    def sample(self, now: float, received_s: float | None, starved: bool,
               speed: float = 1.0) -> bool:
        """``received_s``: the timestamp the received video reaches.
        ``starved``: playback waits for the buffer. ``speed``: of playback.
        True: it is not keeping up."""
        if self._warm_at is None:
            self._warm_at = now + WARM_UP_S
        ran_dry, self._starved = starved and not self._starved, starved
        if now < self._warm_at:
            return False
        if ran_dry:
            self._rebuffers.append(now)
        while self._rebuffers and now - self._rebuffers[0] > REBUFFER_WINDOW_S:
            self._rebuffers.popleft()
        if (len(self._rebuffers) >= REBUFFERS
                and self._rebuffers[-1] - self._rebuffers[0] >= REBUFFER_SPREAD_S):
            return True
        return self._too_slow(now, received_s, starved, SLOW_RATE * speed)

    def _too_slow(self, now: float, received_s: float | None, starved: bool,
                  slow_rate: float) -> bool:
        if received_s is None:
            self.pause()
            return False
        self._ran_dry = self._ran_dry or starved
        if self._slice is None:
            self._slice = (now, received_s)
            return False
        since, received_before = self._slice
        if now - since < SLICE_S:
            return False
        rate = (received_s - received_before) / (now - since)
        self._slice = (now, received_s)
        if not 0 < rate < slow_rate:
            # Keeping up, or nothing at all: an interruption, not a slow server.
            self._slow_slices, self._ran_dry = 0, starved
            return False
        self._slow_slices += 1
        # A full buffer that drains a little in a heavy scene bothers nobody.
        return self._slow_slices >= SLOW_SLICES and self._ran_dry
