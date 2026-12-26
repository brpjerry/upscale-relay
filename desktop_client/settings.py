"""Persisted app settings (QSettings-backed)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, QStandardPaths

_ORG = "upscale-relay"
_APP = "desktop-client"

FAST_FORWARD_DEFAULT_S = 85  # 1:25, a typical opening sequence
FAST_FORWARD_MAX_S = 3600

# mpv's cache, in MiB: how much video is held in memory ahead of playback.
# For a relay stream the server keeps it filled (the client sizes the
# server's buffer target to it, docs/PROTOCOL.md §5), so lower-bitrate video
# is buffered further ahead. The default is the size mpv had before it was
# a setting.
CACHE_DEFAULT_MIB = 768
CACHE_CHOICES_MIB = (256, 512, 768, 1024, 1536, 2048, 3072, 4096, 5120)


def format_cache_size(mib: int) -> str:
    """"768 MB", "1.5 GB" (binary units, as mpv counts them)."""
    return f"{mib / 1024:g} GB" if mib >= 1024 else f"{mib} MB"


# The mpv options the settings sheet offers, at mpv's own defaults. The player
# keeps them itself (it does not read mpv.conf) and sets them on mpv at runtime.
MPV_DEFAULTS = {"sid": "auto", "slang": "", "video-sync": "audio",
                "interpolation": "no", "tscale": "oversample"}
# Values each choice may take; a stored value outside them reads as the default.
MPV_CHOICES = {
    "sid": ("auto", "no"),
    "video-sync": ("audio", "display-resample", "display-vdrop"),
    "interpolation": ("no", "yes"),
    "tscale": ("oversample", "linear", "catmull_rom", "mitchell"),
}


def _clamp_fast_forward(value: int) -> int:
    return max(1, min(FAST_FORWARD_MAX_S, int(value)))


def format_skip(seconds: int) -> str:
    """Compact m:ss label for the fast-forward button ("1:25", "0:30")."""
    minutes, secs = divmod(int(seconds), 60)
    return f"{minutes}:{secs:02d}"


class AppSettings:
    def __init__(self, scope: str | None = None):
        # Tests pass an isolated scope so they never touch the user's real
        # settings (a smoke test once left the user on lossless-ffv1).
        app = scope or _APP
        self._qs = QSettings(_ORG, app)

    @property
    def server_host(self) -> str:
        return self._qs.value("server/host", "127.0.0.1")

    @server_host.setter
    def server_host(self, v: str) -> None:
        self._qs.setValue("server/host", v)

    @property
    def server_port(self) -> int:
        return int(self._qs.value("server/port", 8590))

    @server_port.setter
    def server_port(self, v: int) -> None:
        self._qs.setValue("server/port", int(v))

    @property
    def auto_connect(self) -> bool:
        return self._qs.value("server/auto_connect", False, type=bool)

    @auto_connect.setter
    def auto_connect(self, v: bool) -> None:
        self._qs.setValue("server/auto_connect", bool(v))

    @property
    def browser_visible(self) -> bool:
        return self._qs.value("browser/visible", True, type=bool)

    @browser_visible.setter
    def browser_visible(self, v: bool) -> None:
        self._qs.setValue("browser/visible", bool(v))

    @property
    def model(self) -> str:
        # passthrough until a model is chosen: a usable name for any path
        # that runs before the server's model list arrives.
        return self._qs.value("session/model", "") or "passthrough"

    @model.setter
    def model(self, v: str) -> None:
        self._qs.setValue("session/model", v)

    @property
    def model_chosen(self) -> bool:
        """Whether a model was ever saved. Without one (a fresh install) the
        player follows the server's first ``capabilities.models`` entry."""
        return bool(self._qs.value("session/model", ""))

    @property
    def ten_bit_video(self) -> bool:
        """Stream every video at 10 bits through the relay, whatever the
        source's own depth. HDR sources always stream at 10 bits; off, every
        other source arrives as 8-bit."""
        return self._qs.value("session/ten_bit_video", False, type=bool)

    @ten_bit_video.setter
    def ten_bit_video(self, v: bool) -> None:
        self._qs.setValue("session/ten_bit_video", bool(v))

    @property
    def quality_tier(self) -> str:
        value = self._qs.value("session/tier", "lossless-hevc")
        # The former single lossy tier was closest to the new low-bandwidth
        # option. Migrate it without leaving a dead combo-box selection.
        return "hevc-qp18" if value == "visually-lossless" else value

    @quality_tier.setter
    def quality_tier(self, v: str) -> None:
        self._qs.setValue("session/tier", v)

    @property
    def fit_mode(self) -> str:
        return self._qs.value("session/fit_mode", "fit")

    @fit_mode.setter
    def fit_mode(self, v: str) -> None:
        self._qs.setValue("session/fit_mode", v)

    @property
    def resize_algorithm(self) -> str:
        return self._qs.value("session/resize_algorithm", "")

    @resize_algorithm.setter
    def resize_algorithm(self, v: str) -> None:
        self._qs.setValue("session/resize_algorithm", v)

    @property
    def deband_enabled(self) -> bool:
        return self._qs.value("playback/deband", False, type=bool)

    @deband_enabled.setter
    def deband_enabled(self, v: bool) -> None:
        self._qs.setValue("playback/deband", bool(v))

    @property
    def hdr_output(self) -> bool:
        """Play HDR videos on the HDR surface while the display is in HDR mode
        (MpvPlayerView, hdr_view.py); off, mpv tone-maps them to SDR."""
        return self._qs.value("playback/hdr_output", True, type=bool)

    @hdr_output.setter
    def hdr_output(self, v: bool) -> None:
        self._qs.setValue("playback/hdr_output", bool(v))

    @property
    def hdr_auto_refused(self) -> list[str]:
        """The screens (hdr_output.DisplayHdr.source) whose compositor did not
        switch to HDR for a fullscreen HDR video: the player does not ask
        again until the HDR setting is switched."""
        value = self._qs.value("playback/hdr_auto_refused", [])
        if isinstance(value, str):  # QSettings returns one value as a string
            value = [value]
        return [str(item) for item in value or []]

    @hdr_auto_refused.setter
    def hdr_auto_refused(self, sources: list[str]) -> None:
        self._qs.setValue("playback/hdr_auto_refused", list(sources))

    @property
    def display_sync(self) -> bool:
        """Tell mpv the display's refresh rate (so its display-sync modes
        work) while the window is not settled in fullscreen."""
        value = self._qs.value("playback/display_sync", False)
        # Earlier builds stored a mode name here.
        return value in (True, "true", "windowed", "always")

    @display_sync.setter
    def display_sync(self, v: bool) -> None:
        self._qs.setValue("playback/display_sync", bool(v))

    @property
    def mpv_defaults(self) -> dict[str, str]:
        """The mpv options from the settings sheet (see MPV_DEFAULTS)."""
        values = {}
        for name, default in MPV_DEFAULTS.items():
            value = str(self._qs.value(f"mpv/{name}", default))
            values[name] = value if value in MPV_CHOICES.get(name, (value,)) else default
        return values

    def set_mpv_default(self, name: str, value: str) -> None:
        if name not in MPV_DEFAULTS:
            raise KeyError(name)
        value = str(value).strip()
        if value not in MPV_CHOICES.get(name, (value,)):
            raise ValueError(f"{name}={value}")
        self._qs.setValue(f"mpv/{name}", value)

    @property
    def cache_mib(self) -> int:
        value = self._qs.value("playback/cache_mib", CACHE_DEFAULT_MIB, type=int)
        return value if value in CACHE_CHOICES_MIB else CACHE_DEFAULT_MIB

    @cache_mib.setter
    def cache_mib(self, v: int) -> None:
        if int(v) not in CACHE_CHOICES_MIB:
            raise ValueError(f"cache size {v} MiB")
        self._qs.setValue("playback/cache_mib", int(v))

    @property
    def fast_forward_s(self) -> int:
        return _clamp_fast_forward(self._qs.value("playback/fast_forward_s", FAST_FORWARD_DEFAULT_S, type=int))

    @fast_forward_s.setter
    def fast_forward_s(self, v: int) -> None:
        self._qs.setValue("playback/fast_forward_s", _clamp_fast_forward(v))

    @property
    def theme_mode(self) -> str:
        value = self._qs.value("appearance/theme", "auto")
        return value if value in ("auto", "dark", "light") else "auto"

    @theme_mode.setter
    def theme_mode(self, v: str) -> None:
        self._qs.setValue("appearance/theme", v)

    @property
    def accent(self) -> str:
        """"auto" (follow the video) or a "#rrggbb" colour."""
        value = str(self._qs.value("appearance/accent", "auto"))
        return value if value == "auto" or (len(value) == 7 and value.startswith("#")) else "auto"

    @accent.setter
    def accent(self, v: str) -> None:
        self._qs.setValue("appearance/accent", v)

    @property
    def browse_dir(self) -> str:
        return self._qs.value("browser/dir", "")

    @browse_dir.setter
    def browse_dir(self, v: str) -> None:
        self._qs.setValue("browser/dir", v)

    @property
    def downloads_dir(self) -> str:
        """Where upscaled downloads go; Upscale Relay in Videos until chosen."""
        return self._qs.value("downloads/dir", "") or str(
            Path(QStandardPaths.writableLocation(QStandardPaths.MoviesLocation)) / "Upscale Relay")

    @downloads_dir.setter
    def downloads_dir(self, v: str) -> None:
        self._qs.setValue("downloads/dir", v)

    @property
    def autoplay(self) -> bool:
        return self._qs.value("library/autoplay", True, type=bool)

    @autoplay.setter
    def autoplay(self, value: bool):
        self._qs.setValue("library/autoplay", value)

    @property
    def history_limit(self) -> int:
        return max(1, min(1000, self._qs.value("library/history_limit", 50, type=int)))

    @history_limit.setter
    def history_limit(self, value: int):
        self._qs.setValue("library/history_limit", max(1, min(1000, value)))

    @property
    def simplify_names(self) -> bool:
        """Show video file names in their readable form (naming.display_name)."""
        return self._qs.value("library/simplify_names", False, type=bool)

    @simplify_names.setter
    def simplify_names(self, value: bool):
        self._qs.setValue("library/simplify_names", bool(value))

    @property
    def browser_sort(self) -> str:
        value = self._qs.value("browser/sort", "name")
        return value if value in ("name", "mtime") else "name"

    @browser_sort.setter
    def browser_sort(self, value: str):
        self._qs.setValue("browser/sort", value)

    @property
    def diagnostics(self) -> bool:
        return self._qs.value("diagnostics/display", False, type=bool)

    @diagnostics.setter
    def diagnostics(self, value: bool):
        self._qs.setValue("diagnostics/display", value)

    @property
    def file_logging(self) -> bool:
        return self._qs.value("diagnostics/file_logging", False, type=bool)

    @file_logging.setter
    def file_logging(self, value: bool):
        self._qs.setValue("diagnostics/file_logging", value)
