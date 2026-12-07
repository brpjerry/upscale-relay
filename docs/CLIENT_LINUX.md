# Linux client setup

The desktop client (PySide6 + libmpv + `relay_client_core`) is pure Python on
top of two native pieces: libmpv and PyAV's bundled ffmpeg. Nothing in it is
Windows-specific. Python 3.12+ required (3.13/3.14 fine); the Windows server
binaries are built on 3.14, but the client is not tied to that version.

## Arch Linux release package

Download `upscale-relay-common-<version>-<pkgrel>-any.pkg.tar.zst`,
`upscale-relay-client-<version>-<pkgrel>-any.pkg.tar.zst` and `SHA256SUMS` from the
[GitHub release](https://github.com/brpjerry/upscale-relay/releases).
In the download directory, verify and install them with yay:

```bash
sha256sum -c --ignore-missing SHA256SUMS
yay -U ./upscale-relay-common-*.pkg.tar.zst ./upscale-relay-client-*.pkg.tar.zst
relay-desktop
```

This installs the desktop player, an application-menu entry, and the headless
`relay-client` command. `upscale-relay-common` holds the protocol and media
modules the client shares with the server package. Upgrade every installed
relay package in one command: if `upscale-relay-server` is installed too, add
its matching package to the same `yay -U`.
Pacman installs the client dependencies from Arch's repositories, including
libmpv and Qt's native Wayland plugin. The client packages contain no server,
offline upscale CLI, models, or NVIDIA inference runtime; the server is
`upscale-relay-server` from the same release ([Linux server](SERVER_LINUX.md)).
No virtualenv or pip installation is needed. Continue with the connection and
firewall instructions below; the source-install steps are unnecessary.

The pure-Python packages are built on x86_64 Arch and use the build's Python
minor version. After an Arch Python minor-version upgrade they must be rebuilt
for that interpreter (or replaced with a release built for it).

To build from a checkout on Arch:

```bash
yay -S --needed base-devel python-build python-installer python-setuptools python-wheel
/usr/bin/python packaging/arch/prepare.py dist/pacman
cd dist/pacman
makepkg --syncdeps
```

The build produces the common, client and server packages. `--syncdeps`
installs only the build tools (makepkg resolves a split package's
dependencies when pacman installs it), so a client-only machine installs the
common and client packages with `yay -U` as above and never pulls in CUDA. The build
takes each package's version, Python dependencies, and command entry points
from the root `pyproject.toml`. CI runs the same build in an Arch container,
installs the client packages in a fresh one, and checks startup outside the
source tree, including an offscreen GUI/libmpv smoke with isolated settings.

## 1. System packages

Debian/Ubuntu (24.04 names):

```bash
sudo apt install python3-venv libmpv2 libxcb-cursor0
```

- `libmpv2` — libmpv runtime; python-mpv finds `libmpv.so.2` via ldconfig.
  If `import mpv` still can't find it, add `libmpv-dev` (provides the
  unversioned `libmpv.so` symlink).
- `libxcb-cursor0` — required by Qt 6.5+ on X11; PySide6 wheels bring the
  rest of Qt themselves.

Fedora: `sudo dnf install mpv-libs libxcb` · Arch: `yay -S mpv`

For hardware decode of the HEVC tiers (optional but recommended), install
your GPU's VA-API/NVDEC userspace:
- Intel: `intel-media-va-driver-non-free` (Ubuntu) / `intel-media-driver`
- AMD: `mesa-va-drivers`
- NVIDIA: the proprietary driver includes NVDEC.

FFV1 has no hardware decoder on any platform — it always decodes on the CPU.
With libmpv older than 0.38 (including Ubuntu 24.04's 0.37), FFV1 relay streams
use libavformat's Matroska demuxer because the native mpv demuxer does not
recognize the `V_FFV1` tag emitted by newer FFmpeg. This per-stream override
preserves absolute timestamps and does not change ordinary local playback.

The embedded Qt/OpenGL player chooses its Linux default from the PCI vendor of
`renderD128` (`/sys/class/drm/renderD128/device/vendor`): `vaapi,auto-copy-safe`
for Intel and `nvdec,auto-copy-safe` for NVIDIA. On hybrid systems, Qt can
render on a different GPU than `renderD128` (use `RELAY_HWDEC` to override).
When direct hardware decoding succeeds, mpv keeps decoded frames in GPU memory
for rendering, avoiding a round trip through system memory for each frame:
- On a Lunar Lake laptop, fullscreen playback drew 0.87 W less at 8 bits and
  1.20 W less at 10 (11% and 14%), and the player's CPU use fell from 44-54% to
  17-18%.
- On an RTX 5090 desktop (4K HEVC), client CPU fell by 42-71% (e.g. 20.9% to
  9.6% on 10-bit lossless relay, 12.1% to 3.7% on 10-bit local) and GPU power
  dropped by 1.2-3.4 W.

Zero-copy once crashed Intel's iHD in `paintGL → mpv_render_context_render →
vaSyncSurface`, redrawing a frame whose decoder a stream change had retired;
the player now never redraws across a stop. Other Linux GPUs (such as AMD) use
copy-back (`auto-copy-safe`): decode still runs on the GPU, and only the
decoded frame is copied before Qt renders it. The player does not read
`mpv.conf`, so a `hwdec` set there does not apply; `RELAY_HWDEC=<mode>`
replaces the mode (e.g. `auto-copy-safe`), and `--no-hwdec` disables hardware
decode completely.

## 2. Get the code onto the laptop

Clone or pull the repository normally. To copy an existing working tree from
the Windows machine instead, exclude Windows/server-local artifacts:

```bash
rsync -av --exclude '.venv*' --exclude 'mpv-dev' --exclude 'models' \
      --exclude '*.mkv' --exclude '__pycache__' \
      user@windows-box:/c/Users/b580v/Documents/CC/video-upscale-relay/ \
      ~/video-upscale-relay/
```

(or zip the directory minus those folders and copy it any way you like —
`models/`, `mpv-dev/`, and the venvs are server/Windows-only).

## 3. Install

```bash
cd ~/video-upscale-relay
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[gui]"
```

The `gui` extra pulls PySide6, qasync, and python-mpv on top of the base
deps (av, numpy, aiohttp). No onnxruntime/CUDA/TensorRT on the client —
inference is the server's job.

## 4. Run

```bash
relay-desktop
```

- **Wayland sessions** work natively through mpv's render API. If a driver has
  an OpenGL/Wayland interop problem, `QT_QPA_PLATFORM=xcb relay-desktop` is a
  useful XWayland fallback. It cannot show HDR, though.
- **HDR**: with Qt 6.10.2 or later and a compositor that implements
  wp_color_management_v1, HDR videos play as HDR while the screen is in HDR
  mode. On Hyprland that is the monitor's `cm = "hdr"`, which `hyprctl` can
  also set at runtime; switching back needs an explicit `cm = "srgb"`. In
  fullscreen Hyprland switches a screen in SDR mode to HDR by itself
  (`render:cm_auto_hdr`, on by default), and the player uses that.
  `python -m desktop_client.hdr_output` prints what each screen reports. See
  [HDR output](HDR_OUTPUT.md).
- Select a **Nearby servers** result, or enter `<windows-box-ip>:8590`, then Connect.
- Application settings and history persist in `~/.config/upscale-relay/`.
- Saved progress resumes automatically; next-video autoplay defaults on.
  Both trees retain Name/Newest sorting and show watched/last-played information.
- The scrollable settings dock keeps subtitle defaults/languages and video
  sync/interpolation as the player's own settings. The player does not read
  `mpv.conf`; key bindings come from mpv's `~/.config/mpv/input.conf`.
  Current-video track choices remain session-only.
- Diagnostics and client file logging default off. Enabled logs use timestamped
  files in the Qt-resolved Documents directory, retaining ten files; the dock
  shows the actual path. See [desktop preferences](DESKTOP_FEATURES.md) for
  resume thresholds, endpoint identities, restoration, and log bounds.

During playback, the client keeps the screen awake with two inhibitors, because
idle handlers each honour their own: the desktop's `org.freedesktop.ScreenSaver`
service (Hypridle, KDE) and a logind idle block lock (`systemd-inhibit --list`
shows it as `upscale-relay-client`). Hypridle honours both; handlers that see
only logind's state, such as a shell's own dimmer, need the second. The video
widget cannot take a Wayland idle inhibitor: Qt and PySide6 do not expose the
window's surface. Pausing, reaching the end, stopping, or closing playback
releases both. This works in windowed and fullscreen mode and respects mpv
key-binding pauses. The Linux GUI dependencies include `dbus-next`; headless
tests do not inhibit the desktop.

When a capable server-library session confirms muxed auxiliary tracks, the
desktop client gets audio and subtitles from the relay Matroska stream and does
not reopen the full source through `/media`. Subtitle fonts are downloaded by
SHA-256 into the Qt standard cache location, verified before use, and reused
across seeks and later sessions until bounded eviction. A seek never downloads
the font bodies again. Local files and old/external server confirmations retain
the original-media attach path.

## 5. Open the server's firewall (on the Windows box, once)

The server listens on 8590 (control/status) and 8591 (media). From an
admin PowerShell on the server machine:

```powershell
New-NetFirewallRule -DisplayName "upscale-relay" -Direction Inbound `
  -Protocol TCP -LocalPort 8590,8591 -Action Allow
```

Then verify from the laptop: `curl http://<windows-box-ip>:8590/status`

## 6. Client flags (all optional)

| flag | effect |
|---|---|
| `relay-desktop --debug` | enable faulthandler crash dumps in the client |
| `relay-desktop --mpv-osc` | re-enable mpv's native OSC overlay (known to destabilize seeks) |
| `relay-desktop --no-hwdec` | force software video decode |
| `relay-desktop --trace` | verbose consume-loop tracing to stderr |
| `relay-desktop --mpv-scripts` | load the scripts in mpv's scripts folder (off by default; their script-opts are not read) |
| `relay-desktop --input-conf FILE` | key bindings file instead of mpv's `input.conf` |

Run `relay-desktop --help` for all client options, including the headless and
isolated-settings flags used by smoke tests.

## 7. Bandwidth expectations

Wired GbE handles the bandwidth-labeled HEVC choices. The lossy selector spans
roughly `~50` through `~350 Mbps` P95 classes; constant-QP output remains
content-dependent. True Lossless HEVC can exceed those estimates and wants a
strong link. `lossless-ffv1` (~200-800 Mbps) is realistically Ethernet-only —
and is also CPU-decoded on the laptop. True Lossless HEVC is the recommended
lossless tier for playback.
