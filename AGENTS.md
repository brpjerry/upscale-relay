# AGENTS.md — upscale-relay

Client plays local or server-library video; a GPU server upscales each frame
through single `.onnx` models or `.multi.json` chains; the encoded stream
returns and plays in sync with the original audio/subtitles. Read
`docs/PLAN.md` (architecture), `docs/PROTOCOL.md` (wire format — PTS and epoch
semantics are load-bearing), `docs/CLIENT_LINUX.md`, `docs/SERVER_LINUX.md`,
and `docs/HDR_OUTPUT.md`.

Keep `AGENTS.md` and `CLAUDE.md` identical apart from the heading.

## Layout

- `relay_protocol/` — shared framing and handshake (imported by client and server).
- `relay_media/` — shared demux (`VideoTrack`, auxiliary tracks, cached font
  manifests) and HEVC HDR metadata injection (`hdr.py`).
- `relay_server/` — asyncio control WS (`:8590`) + TCP media (`:8591`) + a
  3-thread pipeline per session (decode+RGB → infer → fit/encode/mux) in
  `pipeline.py`. TensorRT inference runs in a **separate worker process**
  (`upscale_cli/infer_worker.py`) — do not move it in-process (heap corruption,
  see Hard rules). Display mapping (`display_mapping.py`, PROTOCOL §3.6) runs
  FFmpeg's `libplacebo` on Vulkan in a per-epoch subprocess. Upscaled downloads
  (`downloads.py`, PROTOCOL §8) run the same `Pipeline` without a session, into a
  `GrowingFile` that clients fetch over HTTP while it grows; `render_settings.py`
  holds the checks that both share. Tray GUI in
  `tray.py`, `gui_settings.py`, `autostart.py`, `logo.py` (`relay-server-gui`;
  regenerate `packaging/icon.ico` and `packaging/arch/upscale-relay.svg` via
  `packaging/make_icon.py` after icon edits).
  On Linux with the packaged systemd user unit installed, the tray controls
  that service (`user_service.py`, editing `server.env`) instead of running an
  in-process server. `server.py` must stay Qt-import-free. The tray imports
  `desktop_client.logo`, `desktop_client.theme`, and `desktop_client.widgets`,
  so those modules must stay `PySide6-Essentials`-only and mpv-free
  (`tests/test_server_tray.py` enforces this). The tray's one Configure window
  (`config_window.py`; tabs Server = `tray.ServerTab`, Presets =
  `presets_window.py`, Auto = `auto_tab.py`) saves every `WindowTab`
  (`reload`/`has_changes`/`save`) in one Save-and-restart, Presets, Auto, then
  Server; an unsaved models-folder edit disables Presets/Auto. The server GUI
  always uses the OLED palette (`theme.apply_oled_theme`, `theme.OLED`); the
  desktop player keeps `theme.apply_theme`.
- `relay_client_core/` — demux/uplink/control/downlink library + `relay-client`
  headless CLI (used by integration tests).
- `desktop_client/` — PySide6 + qasync + python-mpv player (`relay-desktop`),
  styled to match MV Player (`theme.py`, `widgets.py`). Text colors travel via
  `QPalette` and style sheets use `palette(...)` references so accent changes
  stay a ~2 ms palette update rather than a ~70 ms style-sheet re-polish.
  `naming.py` owns optional readable file names (display-only: sorting, history
  keys, tooltips, and playback keep real names). `downloads.py` (Qt-free) fetches
  upscaled downloads over HTTP while the server renders them;
  `downloads_panel.py` is their tab. HDR output uses `hdr_view.py`
  (native Wayland PQ surface + overlay mirror), `hdr_output.py` (Wayland
  `wp_color_management_v1` / Windows DXGI), and `hdr_d3d11.py` (opt-in Windows
  prototype).
- `upscale_cli/` — offline pipeline, ONNX/EP handling, uint8/rgb48 graph
  wrappers (`wrap_uint8.py`), single/multi manifests (`manifest.py`),
  GPU-resident `ChainedUpscaler` (`infer.py`), and `upscale-cli`
  (`run`/`info`/`sample`/`bench`, plus `preset`/`auto` in `manage_cli.py`).
  Qt-free cores shared by the CLI and tray: `preset_store.py` (`.multi.json`
  editing) and `auto_config.py` (`auto.json` table, Auto chain selection).
- `presets/` — curated `.multi.json` preset definitions with download URLs (no
  `.onnx` weights are committed).

## Commands & Flags

```bash
pip install -e ".[gui]"                       # client machine
python -m pytest tests -q                     # full suite (CPU-only: RELAY_LOSSLESS_HEVC_PROFILE=x265-ultrafast)
relay-desktop                                 # Wayland-native player (mpv render API)
relay-client FILE --model NAME --tier TIER --display WxH [--decode] [--buffer-s S]
upscale-cli sample out.mkv --frames 240 --size 1920x1080 --fps 24
upscale-cli preset list|show|create|add-stage|...  # edit presets in --models-dir (no restart)
upscale-cli auto show|set N|above MODEL|unset|clear  # edit auto.json (no restart)
```

On Windows, source-run desktop/GUI tests need `mpv-dev/libmpv-2.dll` at the
repo root (from `mpv-dev-x86_64-...7z`, see `docs/CLIENT_WINDOWS.md`). Server
release binaries do not need libmpv.

Server (RTX 5090 box, Arch Linux since 2026-11, see `docs/SERVER_LINUX.md`):
use the Arch systemd user unit (`systemctl --user start upscale-relay-server`,
models in `~/.local/share/upscale-relay/models`), or from a checkout
`relay-server --models-dir models --ep tensorrt` (Linux uses system Python +
managed runtime from `relay-server --install-nvidia-runtime`; Windows uses
`.venv-cuda`). `http://<server>:8590/status` returns per-session pipeline fps,
`stage_ms` (`decode`, `rgb`, `infer`, `fit`, `encode`), `active_stages`,
`model_skipped_by_bounds`, `packets_dropped` (damaged source packets the
decoder refused and the session skipped; on a display-mapped epoch, packets
whose frame never came), and `pipeline.last_seek` — first stop for any
performance or seek-latency question.

Windows release binaries stay small and bootstrap pinned NVIDIA wheels into
`%LOCALAPPDATA%` on first launch (`relay_server/runtime_bootstrap.py`). CI must
never install/package `.[nvidia]`; it smoke-installs a small wheel through each
frozen executable and verifies packaged `onnx` imports so `wrap_uint8` cannot
disappear. The tray GUI file log (`Documents/upscale-relay-server.log`)
defaults on and logs 2-second `relay.stats` samples plus a final session sample.

- **Client CLI flags:** `--debug` (faulthandler), `--trace`, `--mpv-osc` (off
  by default; destabilizes seeks), `--no-hwdec`, `--mpv-scripts` (off by
  default; LuaJIT scripts destabilize stream reloads), `--headless`,
  `--settings-scope <name>`, `--input-conf`, `--log-root`, `--no-discovery`.
- **Server CLI flags:** `--models-dir`, `--port`, `--listen` (repeatable; both
  ports), `--ep`, `--library` (repeatable), `--resize-algorithm`, `--lossless-hevc-profile`,
  `--seek-discard-max-s S` (keyframe-accurate escape hatch),
  `--reuse-held-frames` (off by default, `held_frames.py`), `--downloads-dir`
  (a start deletes the server's own files in it), `--ffmpeg PATH`
  (default `$RELAY_FFMPEG`, else `ffmpeg` on PATH; probes Vulkan `libplacebo`
  at startup before advertising `capabilities.display_mapping`),
  `--no-display-mapping`, `--no-mdns`, `--install-nvidia-runtime` (Linux),
  `--require-pairing` (off by default, PROTOCOL §7.1), and the one-shot
  `--pair`, `--paired-devices`, `--revoke ID` (`relay_server/pairing.py`).
- **Env flags:** `RELAY_NVDEC=1` (server hw source decode — off by default,
  crashes concurrently with NVENC), `RELAY_HDR_SURFACE=force|off`,
  `RELAY_HDR_WINDOWS=1`, `RELAY_HWDEC=<mpv hwdec>` (e.g. `auto-copy-safe`,
  `vaapi`, `nvdec,auto-copy-safe`), `RELAY_RENDERER=gpu-next` (player otherwise
  pins `gpu` on mpv >= 0.43).

`python -m desktop_client.hdr_output` prints screen HDR state;
`tools/hdr_desktop_check.py` benchmarks the HDR surface;
`tools/hwdec_stress.py` stress-tests zero-copy hwdec across seeks/reloads.

## Desktop State & Configuration Ownership

- `history.py`, `browser_state.py`, `discovery.py`, `diagnostics.py`, and
  `playback_state.py` own their state; `features.py` wires them into the tree
  browsers.
- History/browser records are versioned `QSettings` values. Local identities
  use normalized absolute paths; server identities key by `id:<server_id>`
  (`capabilities.server_id`) and fall back to `host:port` for older servers.
  Progress saves every 5 s; resume skips the first 10 s and final 90 s (final
  90 s counts as watched). Autoplay defaults on and advances through unwatched
  siblings in name order only after confirmed epoch EOS.
- `downloads.py` owns the downloads and depends on neither the player's
  `RelayClient` nor its connection. Its state changes only on the loop's thread;
  requests and file work run on worker threads of their own (transfers last an
  hour, and the loop's executor is small). A partial file belongs to one job id:
  another job's bytes never continue it. Save before each step a crash could
  repeat (`request_id` before the POST, the final name before the rename). A
  lock file lets only one player window run them. The POST sends
  `relay_client_core.settings_fields(...)`, the same as `open_session`: a new
  session setting belongs there. A playing download has the source `local` and
  `_playing_download` set, and keeps the library video's history key.
- The model selector keeps a saved model the server still lists; with none
  saved (fresh install) it takes the server's first `capabilities.models`
  entry (Auto when offered). `AppSettings.model` reads `passthrough` until a
  model is saved, so nothing opens a session with an empty model name.
- Open/stop/restart/fallback/autoplay transitions serialize native ownership,
  capture position/pause/track descriptors/delays from cached observations
  before teardown, and preserve the confirmed server release barrier.
- The desktop client loads the user's `input.conf` (found via `MPV_HOME`, XDG,
  `~/.mpv`, `%APPDATA%`) for key bindings only and **never reads or writes
  `mpv.conf`**. Offered mpv options (`sid`, `slang`, `video-sync`,
  `interpolation`, `tscale`) live in `AppSettings.mpv_defaults` and are applied
  at runtime; `resume-playback` stays off so standalone mpv watch-later entries
  never bleed into the player. Screenshots default to PNG in Pictures.
- Diagnostic display and client file logging default off independently (metrics
  and timed buffer reports keep running when hidden). Client logs use
  timestamped Documents files, bounded queues/rollover, 10-file retention, and
  URL/token redaction before queuing; never dump config contents.

## Hard Rules (Real Crashes, Deadlocks, and Regressions We Hit)

### PyAV / libav
- Never set `stream.time_base` on an output container; set `frame.time_base`
  and let the muxer rescale. Set `stream.codec_context.time_base` to the source
  time base (`upscale_cli.encode.add_video_encoder_stream`) or PyAV opens the
  encoder at `1/rate` and retimes VFR sources. `CodecContext` has no `.close()`.
- Never touch an `av` container/codec from two threads. A cancelled
  `asyncio.to_thread` keeps running on its worker thread — `VideoTrack`
  serializes demux/seek under a lock and uses an iterator generation counter so
  superseded iterators stop instead of stealing post-seek packets (which caused
  non-monotonic DTS → mux `EINVAL`).
- `frame.reformat()` / `to_ndarray()` rebuild a swscale context per call (~90 ms
  at 4K). Always use a cached `VideoReformatter`, one per thread.
- `av.VideoFrame.from_ndarray()` on 4K frames holds the Python GIL for 4–9.5 ms
  and page-faults a fresh 56 MB buffer per frame, stalling other pipeline
  threads. `_finish_work` packs RGB arrays via a single GIL-releasing strided
  `np.copyto` into a reused scratch `VideoFrame` (`_rgb_to_video_frame`).
- Report bitstream codec names to peers (`"hevc"`), not encoder names (`"hevc_nvenc"`).
- Test PyAV rationals for truthiness, not `is None`. From PyAV 19, packet/stream/
  codec-context rationals are `av.AVRational` and never `None` (unset is `0/1`,
  falsy; frames still use `None`). Send `[numerator, denominator]` in JSON.
- PyAV's `coded_side_data`/`decoded_side_data` are read-only, so NVENC/x265
  write no HDR metadata. Deep-color sessions inject static SEI, HDR10+, and
  Dolby Vision RPUs directly into encoded Annex B packets (`relay_media/hdr.py`,
  PROTOCOL §3.5). NVENC requires 10-bit input as `p010le` (refuses `yuv420p10le`).
- `VideoReformatter.reformat` defaults `src_color_range` to `UNSPECIFIED`, not
  the frame's range. Always pass ranges explicitly via `VideoColor.to_rgb` /
  `to_output`, and tag the encoder before the first encode/mux (a muxed audio
  packet can write the container header before any video frame).
- YUV→RGB must use `VideoColor.to_rgb` (`_TO_RGB_FLAGS`): default swscale flags
  at 1:1 size read 8-bit sources 1–1.5 levels dark and 10-bit ~2 levels dark
  into `rgb24`. Never pair `BILINEAR` with full-chroma flags (corrupts `rgb48le`).
- For server-file muxed auxiliary tracks, seek the auxiliary container using the
  video stream's keyframe cues (Matroska audio streams are often unindexed;
  seeking audio caused a 7 s scan).

### asyncio / Qt (`qasync`)
- **No modal dialogs / `exec()` / `processEvents()` from coroutine context** —
  nested loops re-enter asyncio tasks and corrupt memory (`MainWindow._error()`
  is non-modal on purpose).
- A Python exception escaping a Qt virtual (`eventFilter`, `sizeHint`,
  `paintEvent`, `paintGL`) segfaults with `<invalid frame>`. Install event
  filters only after every widget they reference exists, and guard `paintGL`.
- Never await an `asyncSlot`: calling one returns its task only up to qasync
  0.28, and `None` from 0.29 on (Arch ships 0.29). Await a plain coroutine method
  that the slot calls; tests use `tests/qt_helpers.py::run_slot`.
- Keep references to `asyncio.StreamWriter` (GC closes its socket).
- Send `buffer_report` on a timer with *live* cached values; reporting only on
  packet arrival deadlocks server watermark pause/resume.
- Keep mpv's blocking render call (`block_for_target_time`, default) and
  `video-timing-offset=0` (`mpv_view.py`). With the default 0.05 s offset,
  `render()` blocks the GUI thread ~40 ms/frame; with offset 0, frames announce
  at display time and `render()` returns immediately (~2.5 ms). Chrome slides
  and overlays step via `widgets.FrameAnimation` on `frameSwapped`. Display
  sync (`display-fps-override`) is opt-in and must be handed back to mpv when
  unexposed (an off-screen window otherwise drains the relay buffer at ~3x
  realtime).
- Sample auto-accent (`screenshot-raw`) only on open/seek start and pause
  (`_request_accent_sample`); periodic sampling stalls frame presentation by a
  refresh without incrementing mpv drop counters. Never read the video
  framebuffer back on the GUI thread (`glReadPixels`/`grabFramebuffer` stalls
  ~150 ms on Intel; `glBlitFramebuffer` from it returns black).
- No synchronous mpv property reads in periodic GUI-thread code (deadlocks/stalls
  against render); read `_OBSERVED_PROPERTIES` cached by mpv's event thread.
- Media pumps must batch per loop turn (`_UPLINK_BATCH`, `_DOWNLINK_BATCH`,
  `_DOWNLINK_BATCH_BYTES`, and the blocking downlink socket thread via
  `_ThreadBridgeQueue` in `relay_client_core/client.py`).
- On Windows, `requestUpdate()` and Qt timers (`asyncio.sleep`) arrive via
  `WM_TIMER` only when the message queue empties, so frame-paced animations can
  starve child-window update requests until they end.

### mpv (`python-mpv`, embedded)
- Downlink feeds mpv over a per-load localhost `tcp://` socket with a dedicated
  sender thread (python-mpv's custom-stream callback copies byte-by-byte in
  Python and caps lossless HEVC near 200 Mbps).
- Relay `loadfile` must pass `network-timeout=0`: pausing silences the TCP pipe,
  and the default 60 s timeout caused false EOF after resume.
- When the window is unexposed (another Wayland workspace), acknowledge render
  updates with `skip_rendering=True` and a current GL context so mpv does not
  count hidden frames as renderer drops.
- Post-seek: **never** pass `start=`; we use `rebase-start-time=no` so absolute
  PTS aligns playback and external audio. Reload = `stop`, close old buffer,
  `await asyncio.sleep(0.15)`, `loadfile` — no sync property reads during teardown.
- Keep mpv OSC and user scripts off by default (LuaJIT intermittently crashes
  mpv's event thread on reloads). On Windows, LuaJIT's benign caught SEH
  `0xe24c4a02` triggered multi-thread `faulthandler` dumps that themselves
  crashed tests; `tests/conftest.py` and `--debug` limit Windows dumps to the
  faulting thread.
- Zero-copy Linux hwdec (`vaapi,auto-copy-safe` on Intel `0x8086`,
  `nvdec,auto-copy-safe` on NVIDIA `0x10de` via `/sys/class/drm/renderD128/device/vendor`;
  other GPUs stay `auto-copy-safe`) is safe only with `_freeze_picture`: from
  just before every `stop` until `playback-restart` of the *new* `loadfile`
  entry id (`MpvPlayerView._loadfile`), paint the frozen copy and acknowledge
  frames with `skip_rendering=True` so retired VA-API/CUDA surfaces are never
  synced after decoder teardown.
- During active video-widget resizes (slides, fullscreen, splitter drags, +100 ms
  settle), blit mpv's last framebuffer scaled into the letterboxed picture rect
  (`_paint_scaled`) instead of reallocating mpv targets every frame; skip
  immediate mpv render inside `resizeEvent` and call `update()`. Overlays must
  stay children of the window's root widget (re-parenting onto `QOpenGLWidget`
  drops them from the composited frame).
- mpv's render context is bound to one GL context; switch between the widget
  and HDR surface only in `_prepare_surface` with mpv stopped (reload on mid-
  playback changes via `hdr_surface_stale`).
- On Wayland, `HdrPresenter` spans the full window and never moves (`cover`) so
  subsurface geometry changes do not force full-window repaints. Mirror
  overlays with `DrawChildren` only (no `DrawWindowBackground`, graphics effect
  disabled while rendering, clipped to `mirror_rect`). Declare PQ peak and SDR
  white via `hdr_output.describe_pq_surface` with **no** `QColorSpace.Bt2100Pq`
  on the Qt surface format (adding both creates two `wp_color_management_v1`
  objects for one `wl_surface` → protocol disconnect).
- External auxiliary media: load the video-only epoch paused, then issue one
  raw-argument `audio-add` (or `sub-add` when metadata confirms subtitles
  without audio; nothing for video-only) after `playback-restart`, then release
  the load-time pause hold preserving user pause intent. For confirmed
  `aux_tracks:"muxed"` server-file sessions, never attach `/media` or call
  `audio-add`; prepare cached fonts before `loadfile` and remap tracks each epoch.

### GPU Stacks, Inference Worker & Teardown
- **TensorRT heap corruption → subprocess isolation:** `SubprocessUpscaler`
  runs TensorRT out-of-process with restart-once-on-crash. A close never waits
  out a hung or restarting worker: `cancel_leases` cuts the wait short
  (`CLOSE_GRACE`) and the inference thread kills the worker. While a session
  opens there is no upscaler to call yet: `Session.close` sets the `cancel`
  event it gave `Pipeline`, and the constructor kills the worker. The uint8/rgb48
  wrapper tails must stay `Transpose(float) → Cast(uint8)` (3–5x faster TRT
  engines; uint8 only legal at network boundaries). `rgb48le` crosses TRT as
  uint8 byte pairs `[N, H, W, 3, 2]` (`wrap_rgb48_io`). Keep
  `trt_auxiliary_streams=0` and synchronize `io_binding` outputs before reading.
- **Multi-stage GPU chaining & 3-slot `shm_out` ring:** `ChainedUpscaler` keeps
  intermediate tensors on CUDA via cached ORT `io_binding`; `infer_worker` binds
  final output directly into the `shm_out` slot (`infer_into`). On Linux, the
  worker must attach with `attach_shared_memory` (`track=False` / unregistered
  from resource tracker) so worker exit does not unlink parent blocks. On
  Windows, `SharedMemory` rounds `len(buf)` up to 4096-byte pages, so the
  parent passes `--slot-bytes` explicitly alongside `--out-slots`. Always drain
  `_q_dec` and `_q_up` (releasing leased `_Frame` views) *after* joining stage
  threads and *before* `upscaler.close()`, or `shm_out.close()` raises
  `BufferError` and latches `restart_required`.
- **Linux managed NVIDIA runtime:** CUDA/cuDNN come from Arch; only
  `onnxruntime-gpu` and `tensorrt-cu13-libs` live in the managed runtime.
  Because ORT's TensorRT provider `.so` lacks RUNPATH, `libnvinfer.so.10` must
  be on `LD_LIBRARY_PATH` (set by `activate_runtime`) or preloaded (`infer.py`)
  or TRT silently falls back to CPU. Installing a runtime, and starting a server on
  it, deletes the other finished runtimes nobody uses
  (`remove_old_runtimes`): never run that against a real runtime folder in tests
  (`UPSCALE_RELAY_RUNTIME_DIR`).
- **NVDEC + NVENC in one server process crashes natively** (`RELAY_NVDEC` stays
  off by default).
- **Display mapping (`ffmpeg` libplacebo subprocess):** Runs per epoch with a
  warm spare for seeks; passes Annex B packets in and 10-bit frames out as NUT
  over localhost TCP (exact PTS, avoids tiny Windows pipes). Stamps increasing
  DTS <= PTS for B-frame sources, prepends `setparams` for container-only HDR
  tags, disables implicit Vulkan overlay layers (`VK_LOADER_LAYERS_DISABLE=~implicit~`),
  and caps muxed-aux `hold()` at 4096 items (`_HOLD_MAX`) with a 0.25 s idle
  flush (`_idle()`) that must also run in the reader's `accept()` wait while
  ffmpeg probes its input (otherwise a full `hold()` deadlocks). ffmpeg skips
  damaged packets without telling, and may hold thousands of packets not yet
  decoded: count a loss only once a later frame is out or the epoch is over
  (`write_off`), never from packets written minus frames. Only DV
  profile 5 is mapped for PQ targets (FFmpeg `libplacebo` lacks a target-peak
  option).
- **Session release barrier & resume:** Never open a session while an earlier
  one may still hold native owners. After an unacknowledged teardown, clients
  remember the session and poll `GET /status` before the next `open_session`
  (PROTOCOL §1.1, 60 s against the server's 45 s worst case;
  `_confirm_previous_release` is the single desktop gate). Resumable sessions
  (`SESSION_RESUME_GRACE_S = 120 s`) outlive a dead control socket, so always
  keep the `resume_token` alongside the session ID wherever an unacknowledged
  teardown is recorded and pass it to `wait_session_released(resume_token=...)`
  to resume and tear them down first. A WS handler superseded by resume
  (`session.ws is not ws`) must leave the session untouched.
- **Lost media connections** (PROTOCOL §1.3): `RelayClient` replaces them and
  then calls `on_media_reattached`, which must seek: a replacement carries only
  epochs newer than the interrupted one, in both directions.
- **Pairing:** a new HTTP route is covered by `RelayServer._only_paired` without
  doing anything; never log a pairing code or a credential. Clients make a
  `RelayClient` for a server with that address's `CredentialStore` entry as its
  `credential` (`MainWindow._new_client`).
- **Auto:** a valid `<models-dir>/auto.json` (`upscale_cli/auto_config.py`)
  adds `Auto` as the first `capabilities.models` entry (no `scale_factor`)
  and reserves the name; `Pipeline(auto=AutoPreset)` picks and display-trims
  the chain; `/status` shows `pipeline.auto`. Read once at startup.
- **Held frames** (`--reuse-held-frames`): the decode thread compares with the
  frame last given to the model, never with the previous one, so that slow drift
  cannot add up. A repeat re-encodes the finished encoder frame (`_last_out`),
  not the leased `shm_out` slot, which is long back in the ring. Both ends reset
  on `_FlushCmd`.
- **Downloads:** one worker thread owns a render's native objects from open to
  close; the event loop only sets `Job.stop`. An unfinished `GrowingFile` closes
  before its mux, or the trailer fails on a full disk and latches
  `restart_required`. Clients rely on `head_size`: the muxer may rewrite only what
  it wrote before the first cluster. `RelayServer(downloads_dir=None)`, the
  default, turns the feature off; never give a test the real cache folder, which
  a start clears. Never log a whole job id: it is all one needs to fetch the file.
- **Resolution guards:** Single models and `.multi.json` stages enforce
  manifest `max_height` (with 16:9-derived `max_width`; default `2159` for >1x,
  uncapped for 1x). When all stages skip, the server runs passthrough with no
  worker and sets `session_opened.model_skipped_by_bounds = true`.
- **Benchmarking & repro:** Reproduce any playback bug on `passthrough` first
  (GPU or Wi-Fi starvation mimics client frame-drop bugs; tells are `/status`
  `sessions[].pipeline.fps` below source rate and mpv `cache` draining toward
  zero; the desktop client says so once per video, `not_keeping_up` in its log,
  `desktop_client/keep_up.py`). TRT engine caches live in
  `<models-dir>/.trt_cache`.

## Known Limitations

- **HDR output:** Wayland-native (Qt >= 6.10.2) only; Windows D3D11 is an
  opt-in prototype (`RELAY_HDR_WINDOWS=1`). NVIDIA on Wayland lacks a 10-bit
  EGL window config, so `HdrPresenter._check_depth` falls back to tone-mapped
  widget playback instead of black output. The render API pins mpv `gpu`
  (ignores DV/HDR10+; `RELAY_RENDERER=gpu-next` is opt-in pending measurement).
- **FFV1** has no hardware decoder anywhere; use `lossless-hevc` (or `hevc-qp*`)
  for live playback.
- **Anamorphic uplinks:** If a client omits `sample_aspect_ratio`, the server
  parses it from H.264/HEVC parameter sets in `extradata_b64`
  (`relay_server/source_aspect.py`).
- **Gitignored / machine-local:** `models/` (onnx + `.trt_cache`), `mpv-dev/`,
  venvs, `*.mkv`, `artifacts/`.

## Testing Conventions

- Tests MUST isolate `settings_scope` and use temporary `input_conf_path` and
  `log_root` overrides, and disable real discovery unless testing it. Never
  touch user key bindings or production history.
- Windows CI has neither `onnx` nor `onnxruntime` installed — never import
  `onnx`, `onnxruntime`, or `upscale_cli.infer` at module top-level in tests;
  use `pytest.importorskip("onnx")` / guarded imports inside tests. Synthetic
  ONNX test models must pass `ir_version=9` (ORT 1.31 rejects IR 14).
- CPU-only CI runners lack NVENC — use `lossless-ffv1` (or `lossless-hevc` with
  `RELAY_LOSSLESS_HEVC_PROFILE=x265-ultrafast`), never `hevc-qp*`, in automated
  tests.
- Integration tests bind private ports via `tests/ports.py::free_port_pair`
  (never check-then-use ephemeral ports).
- Native Qt playback tests use `tests/qt_helpers.py::playback_loop` so closed
  qasync loops retire native timers on the GUI thread before GC.
- GUI smoke pattern: `QT_QPA_PLATFORM=offscreen` + `--headless --settings-scope <test>`.
  Seek tests need sparse keyframes (`upscale-cli sample` uses keyint 250).
- PTS equivalence is the core invariant: demux downlink MKV and compare against
  source packet PTS (`demux_downlink_pts`).
