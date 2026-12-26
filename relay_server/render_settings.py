"""What a client asks for when it wants a video upscaled, checked in one place
for the two ways to ask: ``open_session`` (session.py) and ``POST /downloads``
(downloads.py)."""

from __future__ import annotations

import base64
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction

from relay_media import VideoTrack
from relay_media.hdr import DolbyVisionConfig, StaticHdr
from upscale_cli.auto_config import AUTO_MODEL_NAME
from upscale_cli.fit import RESIZE_ALGORITHMS

from .display_mapping import DisplayMapper, DisplayTarget
from .pipeline import HIGH_BIT_DEPTH_MODES, AutoPreset, VideoConfig

# Pixel shapes outside this range are not real sources; treat them as absent.
_SAMPLE_ASPECT_RATIO_RANGE = (Fraction(1, 10), Fraction(10))


class RequestError(ValueError):
    """A request that cannot be met: an ``error`` code of PROTOCOL §2 and its message."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RenderSettings:
    """The ``open_session`` fields that decide what the picture looks like."""

    model: str
    model_path: str | None
    auto: AutoPreset | None
    quality_tier: str
    display: tuple[int, int] | None  # None: the size of the source
    fit_mode: str
    resize_algorithm: str
    high_bit_depth: str | None
    display_target: DisplayTarget | None

    @classmethod
    def from_wire(
        cls, msg: dict, *, models: Mapping[str, str], auto: AutoPreset | None,
        default_resize_algorithm: str, display_mapper: DisplayMapper | None,
    ) -> RenderSettings:
        """The settings in ``msg``; RequestError for one the server does not know."""
        high_bit_depth = msg.get("high_bit_depth")
        if high_bit_depth is not None and high_bit_depth not in HIGH_BIT_DEPTH_MODES:
            raise RequestError("bad_message", "invalid high_bit_depth")
        display_target = None
        if msg.get("display_target") is not None:
            display_target = DisplayTarget.from_wire(msg["display_target"])
            if display_target is None:
                raise RequestError("bad_message", "invalid display_target")
            if display_mapper is None or high_bit_depth is None:
                display_target = None  # §3.5's stream: nothing to map for
        model = msg.get("model") or "passthrough"
        if model != AUTO_MODEL_NAME:
            auto = None
        if auto is None and model not in ("passthrough", *models):
            raise RequestError("unknown_model", str(model))
        display = msg.get("display") or None
        if display is not None:
            try:
                display = int(display["w"]), int(display["h"])
            except (TypeError, KeyError, ValueError, OverflowError):
                raise RequestError("bad_message", "invalid display") from None
            if min(display) < 2:  # the smallest 4:2:0 picture
                raise RequestError("bad_message", "invalid display")
        fit_mode = msg.get("fit_mode", "fit")
        if fit_mode not in ("fit", "cover"):
            raise RequestError("bad_message", "invalid fit_mode")
        resize_algorithm = msg.get("resize_algorithm", default_resize_algorithm)
        if resize_algorithm not in RESIZE_ALGORITHMS:
            raise RequestError("unknown_resize_algorithm", str(resize_algorithm))
        return cls(
            model=model, model_path=models.get(model), auto=auto,
            quality_tier=msg.get("quality_tier", "lossless-hevc"),
            display=display, fit_mode=fit_mode, resize_algorithm=resize_algorithm,
            high_bit_depth=high_bit_depth, display_target=display_target,
        )


def preparing_message(model: str) -> str:
    """What a client may show while a pipeline is built."""
    return (f"Preparing {model} — the first use of a model builds a "
            "TensorRT engine and can take several minutes")


def sample_aspect_ratio(video: dict) -> Fraction:
    """open_session.video.sample_aspect_ratio, or 1 when absent or invalid."""
    raw = video.get("sample_aspect_ratio")
    if (
        isinstance(raw, list) and len(raw) == 2
        and all(type(part) is int and part > 0 for part in raw)
    ):
        sar = Fraction(raw[0], raw[1])
        if _SAMPLE_ASPECT_RATIO_RANGE[0] <= sar <= _SAMPLE_ASPECT_RATIO_RANGE[1]:
            return sar
    return Fraction(1)


def video_extradata(video: dict) -> bytes | None:
    return base64.b64decode(video["extradata_b64"]) if video.get("extradata_b64") else None


def video_config(video: dict, **source) -> VideoConfig:
    """The pipeline's description of ``open_session.video``. ``source`` holds
    what an uplink and a library file learn in different ways: the pixel
    shape, the colour tags and the sample depth."""
    return VideoConfig(
        codec=video["codec"],
        extradata=video_extradata(video),
        width=video["width"],
        height=video["height"],
        time_base=Fraction(*video["time_base"]),
        avg_rate=Fraction(*video["avg_rate"]) if video.get("avg_rate") else None,
        hdr_static=StaticHdr.from_wire(video.get("hdr")),
        dolby_vision=DolbyVisionConfig.from_wire(video.get("dolby_vision")),
        hdr10plus=video.get("hdr10plus") is True,
        **source,
    )


def library_video_config(track: VideoTrack, display_target: DisplayTarget | None) -> VideoConfig:
    """The pipeline's description of a library file's video. Reads the file."""
    video = track.open_session_video_dict()
    if display_target is not None and track.first_keyframe_hdr10plus():
        video["hdr10plus"] = True  # what an uplink reports (§3.6)
    return video_config(
        video, sample_aspect_ratio=sample_aspect_ratio(video),
        color_tags=track.color_tags, bit_depth=track.bit_depth or None,
    )
