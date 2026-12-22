# Windows client and development setup

The Windows server release binaries do **not** need libmpv. libmpv is required
only when running the desktop client or the complete GUI test suite from a
source checkout.

## 1. Create the Python environment

From PowerShell in the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[gui]" pytest
```

The `gui` extra installs PySide6, qasync, and the `python-mpv` binding. The
binding does not include the native libmpv DLL; install that separately below.

## 2. Install libmpv for the desktop client and GUI tests

1. Open the [mpv Windows installation list](https://mpv.io/installation/) and
   follow its link to the current shinchiro Windows builds.
2. Download the archive named
   `mpv-dev-x86_64-<date>-git-<hash>.7z`. Use the `mpv-dev` archive, not the
   similarly named `mpv-x86_64` player archive. The `x86_64-v3` build is also
   available, but the plain `x86_64` build is the compatible default.
3. Extract `libmpv-2.dll` from the archive directly into the repository's
   `mpv-dev` directory. The final layout must be:

```text
upscale-relay\
├── desktop_client\
├── mpv-dev\
│   └── libmpv-2.dll
└── pyproject.toml
```

Do not leave the DLL inside an additional extracted subdirectory. `mpv-dev`
is gitignored because the DLL is roughly 100 MB.

The desktop client automatically adds `<repo>\mpv-dev` to the process DLL
search path before importing `python-mpv`; no system-wide installation or
permanent `PATH` change is needed.

Verify the environment from the repository root:

```powershell
python -c "from desktop_client.mpv_view import mpv; print('libmpv', mpv._mpv_client_api_version())"
```

A tuple such as `libmpv (2, 5)` confirms that Python loaded the native DLL. If
the command reports that it cannot find `mpv-1.dll`, `mpv-2.dll`, or
`libmpv-2.dll`, recheck the archive choice and exact file layout above.

## 3. Run the client and tests

```powershell
relay-desktop
```

Choose a **Nearby servers** result or enter a server manually, then Connect.
The Local/Server trees retain sorting and server navigation context. Saved
progress resumes automatically; alphabetical next-video autoplay defaults on.
Watched markers and the history limit are available in the browser/settings.

Subtitle defaults/languages and video sync/interpolation in the settings dock
are the player's own settings; it does not read `mpv.conf`. Key bindings come
from mpv's `input.conf` (`%APPDATA%\mpv\input.conf`, or `MPV_HOME`). Current-video
track selections remain session-only. Application preferences and versioned
history/browser records use QSettings under `upscale-relay/desktop-client`.
Client diagnostics and logging default off. Enabled client logs use timestamped
`upscale-relay-client-*.log` files under the platform Documents directory,
including OneDrive/redirection, retaining ten files. See the
[desktop feature guide](DESKTOP_FEATURES.md) for the complete behavior.

HDR videos are tone-mapped to SDR on Windows. `RELAY_HDR_WINDOWS=1` enables
the HDR output prototype: a D3D11 HDR10 swap chain fed through
`WGL_NV_DX_interop2` (NVIDIA), for screens in Windows' HDR mode. Its
transitions still run at 60-85% of the normal rate; see
[HDR output](HDR_OUTPUT.md).

For the complete local test suite, including the optional desktop modules:

```powershell
$env:RELAY_LOSSLESS_HEVC_PROFILE = "x265-ultrafast"
python -m pytest tests -q
```

For the native continuity smoke specifically, run
`python -m pytest tests/test_desktop_parity_playback.py -q`. Tests isolate
QSettings and native configuration/log paths; do not remove that isolation.

CI's Windows core job skips optional GUI tests; its Linux job exercises the
offscreen GUI and CPU inference tests. A Windows developer environment with
`.[gui]` installed collects GUI tests and must also have `mpv-dev\libmpv-2.dll`.

## 4. Server-only Windows use

The downloadable `upscale-relay-server` and `upscale-relay-server-gui`
packages are intentionally small and do not contain the multi-gigabyte NVIDIA
stack. On first launch they install the pinned TensorRT 10.16/CUDA 13.4 runtime
under `%LOCALAPPDATA%\upscale-relay\runtimes`; the GUI shows a progress window
and the console build prints progress. Setup verifies TensorRT, CUDA, and CPU
providers before publishing the versioned runtime, so a partial download is
never used and is retried on the next launch. Once a new version is verified,
the runtimes it replaces are deleted; one that is still in use is deleted at a
later start of the server. An NVIDIA driver, network access,
and several gigabytes of download and temporary disk space are required, but no
separate CUDA Toolkit or TensorRT installation is needed. CI does not download
or package the NVIDIA stack. The server packages do not load
`desktop_client.mpv_view` and do not require libmpv.

If setup fails, the GUI shows the actual installer error and the log path; its
Close button exits the application immediately. Relaunching retries from a
clean staging directory.

The tray GUI's configuration window includes a **Write server log** checkbox,
enabled by default. It applies immediately and writes normal server messages,
Python fault stacks, and native crash attribution to:

```text
%USERPROFILE%\Documents\upscale-relay-server.log
```

The checkbox shows the resolved path, including a redirected Documents folder.
When enabled, the log includes a `relay.stats` snapshot every two seconds for
each active session and a `FINAL` snapshot at teardown: pipeline/inference FPS,
per-stage milliseconds, output and encoder settings, queue depths, client
buffer/backpressure state, and frame counts.
The headless console server logs to its terminal instead.
