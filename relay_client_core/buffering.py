"""Sizing the server's buffer target to a client's cache (docs/PROTOCOL.md §5).

Kept free of Qt and mpv: the desktop player calls it with what mpv holds.
"""

from __future__ import annotations

import math

# A sample shorter than this is trusted only when it covers the whole cache:
# extrapolating from the first fraction of a second (often a keyframe or a
# black opening) misjudges the bitrate by orders of magnitude.
_MIN_SAMPLE_MS = 1000
_FULL_CACHE = 0.9


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def cache_target_ms(cache_bytes: int, cached_ms: int, cached_bytes: object) -> int | None:
    """How long a buffer fills ``cache_bytes`` at the bitrate of what the
    player holds (``cached_bytes`` over ``cached_ms``).

    None while the sample is too short to say: under a second, unless the
    cache is already full, in which case it holds all the video it can and
    the target is what it holds (a stream above ~2 Gbps fills 256 MiB in
    under a second).
    """
    if cached_ms <= 0 or type(cached_bytes) is not int or cached_bytes <= 0:
        return None
    if cached_ms < _MIN_SAMPLE_MS and cached_bytes < _FULL_CACHE * cache_bytes:
        return None
    return round(cache_bytes * cached_ms / cached_bytes)


def cached_forward_seek_possible(
    target_s: float,
    current_s: float | None,
    cache_state: object,
) -> bool:
    """Whether ``target_s`` lies forward of ``current_s`` inside a seekable
    range of mpv's demuxer cache (``demuxer-cache-state``).

    With ``demuxer-max-back-bytes=0``, mpv drops packets behind the reader, so
    ``seekable-ranges`` starts at the next cached keyframe ahead of playback
    and ends at the last seekable timestamp in cache (which can trail
    ``cache-end`` on an incomplete live stream or slightly exceed it when
    audio extends past the last video frame).
    """
    target = _finite_number(target_s)
    current = _finite_number(current_s)
    if target is None or current is None or target <= current:
        return False
    if not isinstance(cache_state, dict):
        return False
    ranges = cache_state.get("seekable-ranges")
    if not isinstance(ranges, list):
        return False
    cache_end = _finite_number(cache_state.get("cache-end"))
    eof = bool(cache_state.get("eof")) or bool(cache_state.get("eof-cached"))
    for entry in ranges:
        if not isinstance(entry, dict):
            continue
        start = _finite_number(entry.get("start"))
        end = _finite_number(entry.get("end"))
        if start is None or end is None or end < start:
            continue
        hi = min(end, cache_end) if cache_end is not None else end
        if target < start:
            continue
        if (target <= hi) if eof else (target < hi):
            return True
    return False
