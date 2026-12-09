"""Shared application and tray icon, drawn from pure vector geometry.

Kept ``PySide6-Essentials``-only and free of ``mpv`` and ``QFont`` so:
- both ``desktop_client`` and ``relay_server.tray`` can share one source of
  truth without dragging in the player stack,
- ``packaging/make_icon.py`` renders identical pixels on Linux, Windows, and
  ``QT_QPA_PLATFORM=offscreen`` (no system font lookup), and
- ``logo_svg()`` emits the matching scalable icon for Linux hicolor themes.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)

# Palette — solid OLED black badge with flat accent geometry (no gradients).
BG_COLOR = "#000000"
RIM_COLOR = "#343a4d"
FRAME_COLOR = "#ffffff"
TILE_COLOR = "#8b7dff"
ARROW_COLOR = "#3ec9d6"

_SQUIRCLE_K = 0.27
_RIM_SQUIRCLE_K = 0.265
_SQUIRCLE_TENSION = 0.44
_FRAME_MIN = 0.21
_FRAME_MAX = 0.79
_FRAME_CORNER = 0.085
_TILE_SIZE = 0.295
_TILE_RADIUS = 0.055


def _squircle_path(rect: QRectF, k: float = _SQUIRCLE_K) -> QPainterPath:
    """Continuous-curvature rounded square (squircle)."""
    x, y, w, h = rect.x(), rect.y(), rect.width(), rect.height()
    r = min(w, h) * k
    c = r * _SQUIRCLE_TENSION
    path = QPainterPath()
    path.moveTo(x + r, y)
    path.lineTo(x + w - r, y)
    path.cubicTo(x + w - c, y, x + w, y + c, x + w, y + r)
    path.lineTo(x + w, y + h - r)
    path.cubicTo(x + w, y + h - c, x + w - c, y + h, x + w - r, y + h)
    path.lineTo(x + r, y + h)
    path.cubicTo(x + c, y + h, x, y + h - c, x, y + h - r)
    path.lineTo(x, y + r)
    path.cubicTo(x, y + c, x + c, y, x + r, y)
    path.closeSubpath()
    return path


def _squircle_svg_d(x: float, y: float, w: float, h: float, k: float) -> str:
    r = min(w, h) * k
    c = r * _SQUIRCLE_TENSION
    f = lambda v: f"{v:.2f}"
    return (
        f"M {f(x + r)} {f(y)} "
        f"L {f(x + w - r)} {f(y)} "
        f"C {f(x + w - c)} {f(y)} {f(x + w)} {f(y + c)} {f(x + w)} {f(y + r)} "
        f"L {f(x + w)} {f(y + h - r)} "
        f"C {f(x + w)} {f(y + h - c)} {f(x + w - c)} {f(y + h)} {f(x + w - r)} {f(y + h)} "
        f"L {f(x + r)} {f(y + h)} "
        f"C {f(x + c)} {f(y + h)} {f(x)} {f(y + h - c)} {f(x)} {f(y + h - r)} "
        f"L {f(x)} {f(y + r)} "
        f"C {f(x)} {f(y + c)} {f(x + c)} {f(y)} {f(x + r)} {f(y)} Z"
    )


def _geometry(size: float) -> dict[str, float]:
    """Optical sizing parameters: slightly bolder strokes & tighter margin at tray sizes."""
    compact = size <= 24
    margin = size * (0.035 if compact else 0.055)
    span = size - 2.0 * margin
    return {
        "margin": margin,
        "span": span,
        "rim_w": max(1.0, size * 0.028),
        "frame_stroke": span * (0.10 if compact else 0.078),
        "arrow_stroke": span * (0.098 if compact else 0.076),
    }


def paint_logo(size: int) -> QPixmap:
    """Draw the Upscale Relay icon at the requested pixel size."""
    pix = QPixmap(size, size)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.Antialiasing)

    g = _geometry(float(size))
    rect = QRectF(g["margin"], g["margin"], g["span"], g["span"])

    # Solid OLED black squircle background.
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(BG_COLOR))
    painter.drawPath(_squircle_path(rect, _SQUIRCLE_K))

    # Subtle flat border so the black badge stays crisp against pure-black trays.
    rim_w = g["rim_w"]
    rim_rect = rect.adjusted(rim_w / 2.0, rim_w / 2.0, -rim_w / 2.0, -rim_w / 2.0)
    painter.setPen(QPen(QColor(RIM_COLOR), rim_w))
    painter.setBrush(Qt.NoBrush)
    painter.drawPath(_squircle_path(rim_rect, _RIM_SQUIRCLE_K))

    def pt(nx: float, ny: float) -> QPointF:
        return QPointF(rect.x() + nx * rect.width(), rect.y() + ny * rect.height())

    # Outer high-res target frame (open at bottom-left for the source tile).
    lo, hi, cr = _FRAME_MIN, _FRAME_MAX, _FRAME_CORNER
    frame_path = QPainterPath()
    frame_path.moveTo(pt(lo, 0.43))
    frame_path.lineTo(pt(lo, lo + cr))
    frame_path.quadTo(pt(lo, lo), pt(lo + cr, lo))
    frame_path.lineTo(pt(hi - cr, lo))
    frame_path.quadTo(pt(hi, lo), pt(hi, lo + cr))
    frame_path.lineTo(pt(hi, hi - cr))
    frame_path.quadTo(pt(hi, hi), pt(hi - cr, hi))
    frame_path.lineTo(pt(0.57, hi))

    painter.setPen(
        QPen(QColor(FRAME_COLOR), g["frame_stroke"], Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    )
    painter.setBrush(Qt.NoBrush)
    painter.drawPath(frame_path)

    # Bottom-left filled source tile aligned to the frame's outer edges.
    pad = g["frame_stroke"] * 0.5
    src_left = rect.x() + lo * rect.width() - pad
    src_bottom = rect.y() + hi * rect.height() + pad
    src_size = rect.width() * _TILE_SIZE
    src_rect = QRectF(src_left, src_bottom - src_size, src_size, src_size)
    tile_r = rect.width() * _TILE_RADIUS
    painter.setPen(Qt.NoPen)
    painter.setBrush(QColor(TILE_COLOR))
    painter.drawRoundedRect(src_rect, tile_r, tile_r)

    # Diagonal upscale arrow from the source tile into the high-res frame.
    painter.setPen(
        QPen(QColor(ARROW_COLOR), g["arrow_stroke"], Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    )
    painter.setBrush(Qt.NoBrush)

    stem = QPainterPath()
    stem.moveTo(pt(0.47, 0.53))
    stem.lineTo(pt(0.65, 0.35))
    painter.drawPath(stem)

    head = QPainterPath()
    head.moveTo(pt(0.51, 0.35))
    head.lineTo(pt(0.65, 0.35))
    head.lineTo(pt(0.65, 0.49))
    painter.drawPath(head)

    painter.end()
    return pix


def make_icon() -> QIcon:
    """A multi-size QIcon of the logo (crisp from tray size up to 256px)."""
    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(paint_logo(size))
    return icon


def logo_svg(size: int = 256) -> str:
    """Scalable flat SVG matching ``paint_logo`` for Linux hicolor icon themes."""
    g = _geometry(float(size))
    m, s = g["margin"], g["span"]
    rim_w = g["rim_w"]
    lo, hi, cr = _FRAME_MIN, _FRAME_MAX, _FRAME_CORNER

    def x(nx: float) -> str:
        return f"{m + nx * s:.2f}"

    def y(ny: float) -> str:
        return f"{m + ny * s:.2f}"

    bg_d = _squircle_svg_d(m, m, s, s, _SQUIRCLE_K)
    rim_d = _squircle_svg_d(
        m + rim_w / 2.0, m + rim_w / 2.0, s - rim_w, s - rim_w, _RIM_SQUIRCLE_K
    )
    frame_d = (
        f"M {x(lo)} {y(0.43)} "
        f"L {x(lo)} {y(lo + cr)} "
        f"Q {x(lo)} {y(lo)} {x(lo + cr)} {y(lo)} "
        f"L {x(hi - cr)} {y(lo)} "
        f"Q {x(hi)} {y(lo)} {x(hi)} {y(lo + cr)} "
        f"L {x(hi)} {y(hi - cr)} "
        f"Q {x(hi)} {y(hi)} {x(hi - cr)} {y(hi)} "
        f"L {x(0.57)} {y(hi)}"
    )

    pad = g["frame_stroke"] * 0.5
    src_x = m + lo * s - pad
    src_size = s * _TILE_SIZE
    src_y = m + hi * s + pad - src_size
    tile_r = s * _TILE_RADIUS

    arrow_stem_d = f"M {x(0.47)} {y(0.53)} L {x(0.65)} {y(0.35)}"
    arrow_head_d = f"M {x(0.51)} {y(0.35)} L {x(0.65)} {y(0.35)} L {x(0.65)} {y(0.49)}"

    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="{size}" height="{size}">\n'
        f'  <path d="{bg_d}" fill="{BG_COLOR}"/>\n'
        f'  <path d="{rim_d}" fill="none" stroke="{RIM_COLOR}" stroke-width="{rim_w:.2f}"/>\n'
        f'  <path d="{frame_d}" fill="none" stroke="{FRAME_COLOR}" '
        f'stroke-width="{g["frame_stroke"]:.2f}" stroke-linecap="round" stroke-linejoin="round"/>\n'
        f'  <rect x="{src_x:.2f}" y="{src_y:.2f}" width="{src_size:.2f}" height="{src_size:.2f}" '
        f'rx="{tile_r:.2f}" ry="{tile_r:.2f}" fill="{TILE_COLOR}"/>\n'
        f'  <path d="{arrow_stem_d}" fill="none" stroke="{ARROW_COLOR}" '
        f'stroke-width="{g["arrow_stroke"]:.2f}" stroke-linecap="round" stroke-linejoin="round"/>\n'
        f'  <path d="{arrow_head_d}" fill="none" stroke="{ARROW_COLOR}" '
        f'stroke-width="{g["arrow_stroke"]:.2f}" stroke-linecap="round" stroke-linejoin="round"/>\n'
        f"</svg>\n"
    )
