"""Regenerate ``packaging/icon.ico`` and ``packaging/arch/upscale-relay.svg``.

Both assets are checked in so release builds never have to spin up Qt to
render them:
- ``packaging/icon.ico`` is embedded into the frozen Windows exes by
  PyInstaller's ``--icon`` flag (see ``.github/workflows/ci.yml``).
- ``packaging/arch/upscale-relay.svg`` is installed into the hicolor icon
  theme by ``PKGBUILD.in`` for ``upscale-relay-client.desktop`` and the Linux
  autostart entry.

Run this after changing ``desktop_client.logo``:

    python packaging/make_icon.py

The ICO container is assembled by hand because Qt's ICO writer stores a single
image; Windows expects the full size ladder (PNG-compressed entries are valid
from Vista on).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from PySide6.QtCore import QBuffer, QIODevice
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication(sys.argv)
    from desktop_client.logo import ICON_SIZES, logo_svg, paint_logo

    pngs = []
    for size in ICON_SIZES:
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        paint_logo(size).save(buf, "PNG")
        pngs.append((size, bytes(buf.data())))

    header = bytearray(struct.pack("<HHH", 0, 1, len(pngs)))
    offset = 6 + 16 * len(pngs)
    images = bytearray()
    for size, png in pngs:
        header += struct.pack(
            "<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(png), offset
        )
        images += png
        offset += len(png)

    ico_path = Path(__file__).with_name("icon.ico")
    ico_path.write_bytes(bytes(header + images))
    print(f"wrote {ico_path} ({ico_path.stat().st_size} bytes, sizes {ICON_SIZES})")

    svg_path = Path(__file__).parent / "arch" / "upscale-relay.svg"
    svg_path.write_text(logo_svg(), encoding="utf-8", newline="\n")
    print(f"wrote {svg_path} ({svg_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
