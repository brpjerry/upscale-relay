"""Re-export the shared app logo for the server tray GUI and icon generator.

The single source of truth lives in ``desktop_client.logo`` (pure
``PySide6-Essentials`` vector geometry, mpv-free) so the desktop client,
server tray, Windows ``packaging/icon.ico``, and Linux hicolor SVG all share
the same drawing. Regenerate ``packaging/icon.ico`` and
``packaging/arch/upscale-relay.svg`` via ``python packaging/make_icon.py``
after changing the drawing.
"""

from __future__ import annotations

from desktop_client.logo import ICON_SIZES, logo_svg, make_icon, paint_logo

__all__ = ["ICON_SIZES", "logo_svg", "make_icon", "paint_logo"]
