"""Colour description shared by relay and offline encoding.

Encoded output has to say how its YUV is to be read: matrix, range,
primaries and transfer. Untagged, a player guesses from the *output* size,
so an upscaled SD source is read as BT.709 and a full-range one as limited.

The description comes from the source and is resolved once. Tags the source
leaves unspecified are filled in as mpv fills them for the source's own size
(video/csputils.c mp_csp_guess_colorspace / mp_csp_guess_primaries; limited
range; BT.709 transfer), so a relayed picture matches the original played
locally and only the upscale differs. The same description drives every
YUV<->RGB conversion and the encoder's tags.
"""

from __future__ import annotations

from dataclasses import dataclass

from av.video.reformatter import Interpolation

# FFmpeg enum values (libavutil/pixfmt.h).
_SPC_RGB, _SPC_BT709, _SPC_FCC, _SPC_BT470BG, _SPC_SMPTE170M, _SPC_SMPTE240M = 0, 1, 4, 5, 6, 7
_SPC_BT2020_NCL, _SPC_BT2020_CL = 9, 10
_RANGE_LIMITED, _RANGE_FULL = 1, 2
_PRI_BT709, _PRI_BT470BG, _PRI_SMPTE170M = 1, 5, 6
_TRC_BT709, _TRC_PQ, _TRC_HLG = 1, 16, 18
_UNSPECIFIED = (0, 2)  # 0 is "reserved" for primaries/transfer, 2 "unspecified"
_SPC_UNSPECIFIED = 2
_CHROMA_LOC_UNSPECIFIED, _CHROMA_LOC_LEFT = 0, 1

# libswscale coefficient set (SWS_CS_*) for each matrix it converts.
_SWS_MATRIX = {
    _SPC_BT709: 1, _SPC_FCC: 4, _SPC_BT470BG: 5, _SPC_SMPTE170M: 5,
    _SPC_SMPTE240M: 7, _SPC_BT2020_NCL: 9, _SPC_BT2020_CL: 9,
}

# YUV->RGB through swscale's exact path. Its default for a conversion at the
# same size is a fast table converter that reads pictures dark: 1-1.5 levels
# for 8-bit sources, ~2 for 10-bit ones into rgb24 (white comes out 253), and
# 1.7-2.2 for 8-bit into rgb48le. It also repeats each chroma sample over its
# 2x2 block. Accurate rounding with full chroma input and interpolation avoids
# it, and BICUBIC interpolates the chroma. Not BILINEAR: with full chroma it
# writes garbage into rgb48le (swscale 10.1, FFmpeg 9.0.2).
_TO_RGB_FLAGS = (
    Interpolation.BICUBIC | Interpolation.ACCURATE_RND
    | Interpolation.FULL_CHR_H_INT | Interpolation.FULL_CHR_H_INP
)


def _is_hd(width: int, height: int) -> bool:
    return width >= 1280 or height > 576


def color_tags_of(tagged) -> tuple[int, int, int, int]:
    """(matrix, range, primaries, transfer) of a frame or codec context."""
    return (
        int(tagged.colorspace), int(tagged.color_range),
        int(tagged.color_primaries), int(tagged.color_trc),
    )


def fill_unspecified(tags, fallback) -> tuple[int, int, int, int]:
    """``tags`` with each one they leave unspecified taken from ``fallback``
    (both (matrix, range, primaries, transfer))."""
    matrix, color_range, primaries, transfer = tags
    return (
        fallback[0] if matrix == _SPC_UNSPECIFIED else matrix,
        color_range if color_range in (_RANGE_LIMITED, _RANGE_FULL) else fallback[1],
        fallback[2] if primaries in _UNSPECIFIED else primaries,
        fallback[3] if transfer in _UNSPECIFIED else transfer,
    )


@dataclass(frozen=True)
class VideoColor:
    """How YUV samples are to be read, as FFmpeg enum values."""

    matrix: int
    range: int
    primaries: int
    transfer: int

    @classmethod
    def resolve(cls, tags, width: int, height: int) -> "VideoColor":
        """From anything carrying FFmpeg colour tags (a frame or codec context)."""
        return cls.resolve_values(*color_tags_of(tags), width, height)

    @classmethod
    def resolve_values(
        cls, matrix: int, color_range: int, primaries: int, transfer: int,
        width: int, height: int,
    ) -> "VideoColor":
        """Fill unspecified tags as mpv would for a ``width`` x ``height`` source.

        RGB and matrices libswscale cannot convert get the guessed YUV matrix,
        since the output is YUV either way.
        """
        hd = _is_hd(width, height)
        if matrix not in _SWS_MATRIX:
            matrix = _SPC_BT709 if hd else (_SPC_BT470BG if height == 576 else _SPC_SMPTE170M)
        if color_range not in (_RANGE_LIMITED, _RANGE_FULL):
            color_range = _RANGE_LIMITED
        if primaries in _UNSPECIFIED:
            if hd:
                primaries = _PRI_BT709
            elif height == 576:
                primaries = _PRI_BT470BG
            elif height in (480, 486):
                primaries = _PRI_SMPTE170M
            else:
                primaries = _PRI_BT709
        if transfer in _UNSPECIFIED:
            transfer = _TRC_BT709
        return cls(matrix, color_range, primaries, transfer)

    @property
    def _sws_matrix(self) -> int:
        return _SWS_MATRIX[self.matrix]

    @property
    def tags(self) -> tuple[int, int, int, int]:
        """(matrix, range, primaries, transfer), the order FFmpeg tags travel in."""
        return self.matrix, self.range, self.primaries, self.transfer

    def tag(self, target) -> None:
        """Write this description onto an encoder codec context or a frame."""
        target.colorspace = self.matrix
        target.color_range = self.range
        target.color_primaries = self.primaries
        target.color_trc = self.transfer
        # Fill only an unspecified siting so a decoded frame's explicit
        # TOPLEFT/CENTER siting is never overwritten.
        if getattr(target, "chroma_location", None) == _CHROMA_LOC_UNSPECIFIED:
            target.chroma_location = _CHROMA_LOC_LEFT

    @property
    def is_hdr(self) -> bool:
        """PQ or HLG: the picture only reads right on an HDR-aware path."""
        return self.transfer in (_TRC_PQ, _TRC_HLG)

    def to_rgb(self, reformatter, frame, format: str = "rgb24"):
        """RGB (rgb24, or rgb48le for deep colour) of a frame whose YUV this
        describes (RGB frames pass through)."""
        if frame.format.is_rgb:
            return reformatter.reformat(frame, format=format)
        # MPEG-2/H.264/HEVC/AV1 and mpv default unspecified 4:2:0 chroma siting
        # to LEFT; libswscale otherwise falls back to CENTER (JPEG), shifting
        # chroma +0.5 luma px right on untagged sources.
        orig_loc = frame.chroma_location
        if orig_loc == _CHROMA_LOC_UNSPECIFIED:
            frame.chroma_location = _CHROMA_LOC_LEFT
        try:
            return reformatter.reformat(
                frame, format=format,
                src_colorspace=self._sws_matrix, src_color_range=self.range,
                interpolation=_TO_RGB_FLAGS,
            )
        finally:
            if orig_loc == _CHROMA_LOC_UNSPECIFIED:
                frame.chroma_location = orig_loc

    def to_output(self, reformatter, frame, *, width=None, height=None,
                  pix_fmt: str, interpolation=None):
        """Scale and convert an RGB frame, or a YUV frame this describes, to
        the encoder's YUV format with this matrix, range and LEFT chroma siting."""
        # PyAV's CodecContext cannot signal non-LEFT chroma_location, so RGB->YUV
        # always subsamples at LEFT (what encoders signal and players assume).
        # Explicit non-LEFT YUV frames on the passthrough path keep their siting.
        orig_loc = frame.chroma_location
        override_loc = frame.format.is_rgb or orig_loc == _CHROMA_LOC_UNSPECIFIED
        if override_loc:
            frame.chroma_location = _CHROMA_LOC_LEFT
        result = None
        try:
            if frame.format.is_rgb:
                result = reformatter.reformat(
                    frame, width=width, height=height, format=pix_fmt,
                    dst_colorspace=self._sws_matrix, dst_color_range=self.range,
                    interpolation=interpolation,
                )
            else:
                result = reformatter.reformat(
                    frame, width=width, height=height, format=pix_fmt,
                    src_colorspace=self._sws_matrix, dst_colorspace=self._sws_matrix,
                    src_color_range=self.range, dst_color_range=self.range,
                    interpolation=interpolation,
                )
            return result
        finally:
            if override_loc and result is not frame:
                frame.chroma_location = orig_loc
