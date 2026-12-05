# AGENTS.md — video-upscale-relay

Client plays local/SMB video; a GPU server upscales each frame through .onnx
models; the upscaled stream comes back losslessly encoded and plays in sync
with the original file's audio/subs. Read `docs/PLAN.md` (architecture +
roadmap), `docs/PROTOCOL.md` (wire format — PTS and epoch semantics are
load-bearing), `docs/CLIENT_LINUX.md` (Linux setup), and
`docs/TIER_NOTES.md` / `docs/BENCH.md` (measurements).

## Layout

- `relay_protocol/` — shared framing/handshake. Client and server both import it.
- `relay_server/` — asyncio control WS (:8590) + TCP media (:8591) + a
  3-thread pipeline per session (decode → infer → fit/encode/mux) in
  `pipeline.py`. TensorRT inference runs in a **separate worker process**
  (`upscale_cli/infer_worker.py`) — do not move it back in-process (heap
  corruption, see Hard rules). Display mapping (`display_mapping.py`,
  PROTOCOL §3.6) applies Dolby Vision and HDR10+ for a client's SDR display
  with FFmpeg's libplacebo filter, in an `ffmpeg` subprocess per epoch that
  stands in for the decoder.
- `relay_client_core/` — demux/uplink/control/downlink library + `relay-client`
  mock CLI (used by the integration tests).
- `desktop_client/` — PySide6 + qasync + python-mpv player (`relay-desktop`).
  HDR output (`docs/HDR_OUTPUT.md`) has three modules:
  - `hdr_view.py`: the native PQ surface over the player, plus the overlay
    mirror that draws the widgets above the player onto it.
  - `hdr_output.py`: reads whether a screen is in HDR mode
    (wp_color_management_v1 on Wayland via ctypes, DXGI on Windows).
  - `hdr_d3d11.py`: the opt-in Windows prototype.
- `upscale_cli/` — offline pipeline, ONNX/EP handling, uint8 graph wrapper,
  `upscale-cli` (run/info/sample/bench subcommands).

## Commands

```bash
pip install -e ".[gui]"                       # client machine: this is everything
python -m pytest tests -q                     # full suite, all green expected
relay-desktop                                 # the player (Wayland-native; mpv draws via render API)
relay-client FILE --model NAME --tier TIER --display WxH [--decode]   # headless client
upscale-cli sample out.mkv --frames 240 --size 1920x1080 --fps 24     # make test media
```

On Windows, a source-run desktop client or full GUI test environment also
needs `mpv-dev/libmpv-2.dll` at the repository root. Get it from the
`mpv-dev-x86_64-...7z` archive, not the similarly named player archive; the
client adds that directory to its DLL search path automatically. See
`docs/CLIENT_WINDOWS.md`. Server-only release binaries do not need libmpv.

Server (runs on the RTX 5090 box, not the laptop; that box is Arch Linux since
2026-11, see `docs/SERVER_LINUX.md`): the Arch package's systemd user unit
(`systemctl --user start upscale-relay-server`, models in
`~/.local/share/upscale-relay/models`), or from a checkout
`relay-server --models-dir models --ep tensorrt` (Windows: from `.venv-cuda`;
Linux: system Python plus the managed runtime that
`relay-server --install-nvidia-runtime` installs over Arch's CUDA/cuDNN).
`http://<server>:8590/status` returns per-session pipeline fps + per-stage ms —
first stop for any performance question.
Release binaries stay small and use `relay_server/runtime_bootstrap.py` to
install the pinned NVIDIA wheels into a versioned `%LOCALAPPDATA%` runtime on
first launch. CI must not install or package the multi-GB `.[nvidia]` extra; it
smoke-installs one small wheel through each frozen executable to exercise pip
without downloading the NVIDIA stack, and separately asserts packaged ONNX can
import so the uint8 graph wrapper cannot silently disappear. Runtime setup
itself verifies TensorRT, CUDA, and CPU before publishing its ready marker.
The tray GUI's optional file log is `Documents/upscale-relay-server.log` and is
enabled by default through its persisted configuration checkbox. While enabled,
the GUI server logs 2-second `relay.stats` samples and a final session sample.

Client flags: `--debug` (faulthandler), `--trace` (consume-loop trace),
`--mpv-osc` (mpv OSC overlay — known to destabilize seeks), `--no-hwdec`
(force sw decode), `--mpv-scripts` (load mpv's scripts folder — off by default,
LuaJIT scripts destabilize stream reloads), `--headless` (null vo/ao), and
`--settings-scope <name>` (isolate QSettings — tests MUST set this option or
pass the equivalent `DesktopOptions`). Server flags: `--ffmpeg PATH` (the
ffmpeg, with libplacebo on Vulkan, that display mapping runs; default
`$RELAY_FFMPEG`, else `ffmpeg` on PATH; the gyan.dev full build has it:
`winget install Gyan.FFmpeg`) and `--no-display-mapping`. The server probes
that ffmpeg at start-up and advertises `capabilities.display_mapping` only
when it maps a frame. Server env flag: `RELAY_NVDEC=1`
(server hw source decode — crashed with NVENC concurrently, off by default).
Client env flags:
- `RELAY_HDR_SURFACE=force|off` puts every video on the HDR surface, on any
  display (for testing the overlay mirror and its pacing without an HDR
  screen), or never uses the surface.
- `RELAY_HDR_WINDOWS=1` enables the Windows D3D11 prototype.
- `RELAY_HWDEC=<mpv hwdec>` replaces the player's hardware decode mode, for
  testing: `auto-copy-safe` for copy-back on an Intel or NVIDIA Linux box,
  `vaapi` for zero-copy elsewhere (`tools/hwdec_stress.py` drives the window
  through seeks, restarts and fullscreen with it).
- `RELAY_RENDERER=gpu-next` asks libmpv's render API for its gpu-next
  renderer (mpv >= 0.43, falling back to gpu if it does not start). The
  player otherwise pins `gpu`, which mpv 0.43 no longer defaults to: every
  render-path measurement below was taken on it.

`python -m desktop_client.hdr_output` prints each screen's HDR state.
`tools/hdr_desktop_check.py` plays an `upscale-cli sample --hdr` clip and times
the surface. The desktop client loads the user's `input.conf`
for key bindings only and never reads `mpv.conf`: libmpv runs without its
configuration, the mpv options the settings sheet offers are QSettings
(`AppSettings.mpv_defaults`) set on mpv at runtime, and the input.conf path
is found the way mpv finds it (`user_input_conf`: `MPV_HOME`, XDG, `~/.mpv`,
`%APPDATA%`). Screenshots default to PNG in the Pictures folder.
`resume-playback` is off: the player keeps its own history, and mpv's resume
made local playback consume standalone mpv's watch-later entries and inherit
their volume, panscan, tracks and delays.

## Desktop state and configuration ownership

- `history.py`, `browser_state.py`, `discovery.py`, `diagnostics.py`, and
  `playback_state.py` own the corresponding state;
  `features.py` integrates their controls with the retained tree browsers.
- "Simplify file names" (`naming.display_name`) changes only displayed text:
  sorting, history keys, tooltips and playback keep the real file names.
  Its rules come from a real ~3,300-file anime library
  (`tests/test_desktop_naming.py`).
- History/browser records are versioned QSettings values. Local identities use
  normalized absolute paths; server identities include configured host/port.
  Stable progress saves every five seconds; resume excludes the first ten and
  final 90 seconds. The final 90 seconds count as watched. Autoplay defaults on
  and walks unwatched siblings in name order only after confirmed epoch EOS.
- Open/stop/restart/fallback/autoplay transitions serialize native ownership.
  Capture position, pause, track descriptors, and delays before teardown using
  cached observations. Preserve the confirmed server barrier when cancelling.
- `sid`, `slang`, `video-sync`, `interpolation`, and `tscale` are the player's
  own settings (`AppSettings.mpv_defaults`, limited to the offered choices),
  set on mpv at startup, at each session start, and after a GUI edit once
  playback is stable. The player never reads or writes `mpv.conf`; an earlier
  shared-`mpv.conf` design appended a line per edit to the user's file.
  Current-file track choices stay session-only and use descriptors.
- Diagnostic display and client file logging default off independently. Metrics
  and timed buffer reports continue with diagnostics hidden. Client logs use
  timestamped Documents files, bounded queues/rollover, ten-file retention, and
  URL/token redaction before queuing. Do not dump configuration contents.
- Tests MUST isolate `settings_scope` and use temporary `input_conf_path` and
  `log_root` overrides (the options supply temporary defaults for isolated or
  headless runs). Disable real discovery unless testing it. Never touch the
  user's mpv key bindings or production history. On CPU-only test machines,
  use `RELAY_LOSSLESS_HEVC_PROFILE=x265-ultrafast` for the full suite.

## Hard rules (each one is a native crash or deadlock we actually hit)

**PyAV / libav**
- Never set `stream.time_base` on an output container; set `frame.time_base`
  and let the muxer rescale. `CodecContext` has no `.close()`.
- Never touch an `av` container/codec from two threads. A cancelled
  `asyncio.to_thread` **keeps running on its worker thread** — `VideoTrack`
  serializes all demux/seek under a lock for exactly this reason, and its
  iterator generation counter makes superseded iterators end instead of
  stealing post-seek packets (a headless batch that outlives its task shares
  the container's read position; stolen runs of packets garble B-frame
  reordering server-side → non-monotonic dts → mux EINVAL, seen as
  seek-storm flakiness).
- `frame.reformat()` / `to_ndarray()` rebuild a swscale context per call —
  ruinous at 4K (90 ms/frame). Use a cached `VideoReformatter`, one per thread.
- Report bitstream codec names to peers ("hevc"), not encoder names ("hevc_nvenc").
- Test time bases and rates for truthiness, not `is None`. From PyAV 19,
  packet, stream and codec-context rationals are `av.AVRational` and never
  `None`: unset reads as 0/1 (falsy), which an `is None` guard lets through
  to a division or a 0 s timestamp. Frames still read `None` when unset.
  `AVRational` does Fraction arithmetic but is not a `Fraction` and is not
  JSON-serializable; send `[numerator, denominator]`.
- PyAV cannot give an encoder HDR metadata: `CodecContext.coded_side_data`
  and `decoded_side_data` are read-only, so NVENC/x265 write no mastering
  display, light level, HDR10+ or Dolby Vision. Deep-colour sessions write it
  themselves into the encoded Annex B packets (`relay_media/hdr.py`, PROTOCOL
  §3.5); the Matroska muxer keeps every NAL unit. NVENC takes 10-bit input
  only as `p010le` (it refuses `yuv420p10le`; `encode.deep_pix_fmt`).
- For server-file muxed auxiliary tracks, seek the auxiliary container against
  the video stream's keyframe cues. Matroska audio streams are often not
  indexed; using audio as the seek anchor caused a measured 7-second scan.
- Set the encoder's time base: `stream.codec_context.time_base = <source
  time base>` (`upscale_cli.encode.add_video_encoder_stream` does it). PyAV
  opens an encoder that has no `codec_context.time_base` with 1/rate, and
  every timestamp is rounded onto that grid: VFR sources were retimed
  (audit #3). This is the codec context, not the output stream; the
  stream's time base stays the muxer's (see above).
- `VideoReformatter.reformat` defaults `src_color_range` to UNSPECIFIED, not
  the frame's own range (`src_colorspace` does default to the frame's).
  Pass both ranges explicitly (`upscale_cli.color.VideoColor.to_rgb` /
  `to_output`), and tag the encoder before its first encode or mux: a muxed
  audio packet can open the encoder and write the container header before
  any video frame (audit #16).
- YUV->RGB goes through `VideoColor.to_rgb`, which passes swscale's accurate
  flags (`_TO_RGB_FLAGS`). At the same size, the default flags pick a table
  converter that reads 8-bit sources 1-1.5 levels dark and 10-bit ones ~2
  into rgb24: every 8-bit model session was darker than its source
  (2026-11-02). Never pair BILINEAR with the full-chroma flags: that writes
  garbage into rgb48le.

**asyncio / Qt (qasync)**
- **No modal dialogs / exec() / processEvents from coroutine context** — the
  nested loop re-enters asyncio tasks and ends in memory corruption.
  `MainWindow._error()` is non-modal on purpose.
- A garbage-collected `asyncio.StreamWriter` closes its socket — keep refs.
- Client must send `buffer_report` on a timer with *live* values; reporting
  only on packet arrival deadlocks the server's watermark pause/resume.
- Keep mpv's render call blocking (`block_for_target_time`, the default)
  and keep `video-timing-offset=0` (set in `mpv_view.py`). With mpv's
  default offset (0.05 s) a frame is announced ~one
  period early and `render()` waits the difference out on the GUI thread
  (~40 of every 42 ms at 24 fps): sidebar slides ran at 12-14 fps, a live
  splitter drag at 9 fps (230 ms behind the pointer), and only 83-85% of
  frames landed on the 5-vsync cadence of 24 fps at 120 Hz. With offset 0
  the frame is announced at its display time and `render()` returns at once:
  paints ~2.5 ms, frames submitted 3 ms median after target (p95 5-6 ms),
  99.6-100% on cadence, 0 drops (2026-10-07, Lunar Lake 120 Hz; MV Player
  has run offset 0 since its first commit). The rejected alternatives never
  included offset 0. Measured on 2026-10-03 and rejected: rendering without
  `block_for_target_time` shows every frame a period early (39.5 ms at 24 fps,
  video ahead of audio, invisible to mpv's `avsync`); waiting on a Qt timer
  for `next_frame_info.target_time` (nanoseconds, despite the header) is on
  time in steady state, but any other repaint of the video widget then
  consumes the pending frame early, and `screenshot-raw` intermittently
  stalls frame delivery ~0.3 s (with offset 0 and the blocking call, 15 s of
  sampling once a second dropped nothing).
- A fluid UI during playback no longer needs display sync. With
  `video-timing-offset=0` the GUI thread is free between frames. Chrome
  slides and the overlays (control bar, track card, settings sheet) step
  once per presented frame (`widgets.FrameAnimation` on the video widget's
  `frameSwapped`; a timer while the window is unexposed, and plain
  QVariantAnimation, capped near 60 steps/s by Qt's 16 ms timer, where no
  frames are presented, e.g. the tray GUI): 100-120 fps at 1080p on AC
  (the fullscreen control bar went from ~15 to ~100-116 updates/s), ~80-100
  on battery's low-power profile. The splitter resizes live (~110 fps,
  edge 2-3 px behind the pointer, ~15 ms lag). Measured and rejected on
  2026-10-08 (battery, low-power profile): sliding the settings sheet as a
  cached picture and marking it `WA_OpaquePaintEvent` cut its GUI-thread
  cost from ~15 to ~10 ms a frame without a visible difference. A window
  that holds a QOpenGLWidget pays ~6 ms of CPU per composited frame however
  little changed (a minimal PySide6 window with an empty QOpenGLWidget
  measures the same; without one, ~0.2 ms), so overlay motion over the
  video stays near 80-90 fps on battery whatever the overlay does.
  `WA_OpaquePaintEvent` also stops Qt painting a style sheet background:
  the widget must paint it itself. "Sync video to the display
  while windowed" (off by default; formerly "Fluid interface during
  playback") opts into mpv's display sync: `MpvPlayerView` reports the
  screen's refresh rate (`display-fps-override`; the render API cannot see
  the display), so `video-sync=display-*` renders once per refresh and
  Motion interpolation, which needs a display mode, can take effect. It
  hands timing back to mpv ~0.9 s after entering fullscreen
  (`_apply_display_pacing`) and while the window is not presenting
  (`_report_display_rate`); mpv switches either way in ~0.2 s with no
  drop. Display sync takes each render call as one refresh, and a hidden
  window's frames are acknowledged at once: with the rate still reported
  on another workspace, mpv ran the video ~3x realtime off-screen (as fast
  as it decoded, draining the relay buffer) and on return held it near
  2 fps until audio caught up, a minute after 30 s away. Measured on
  battery 2026-10-07 (1080p24 at 120 Hz, 60 s runs): display pacing costs
  ~3 W (7.8 -> 10.7 W windowed, 8.6 -> 11.2 W fullscreen), and with gpu-hq
  scalers (then from mpv.conf) it rendered only ~103 of 120
  refreshes a second in fullscreen (~360 mistimed and ~620 late frames a
  minute; mpv's default scalers kept up). Audio timing already lands 24 fps
  on the 120 Hz cadence 99.6% of the time. Display sync still drops
  a few frames while the video widget resizes, because mpv counts every
  extra `render()` as a vsync: 2-4 per slide or fullscreen transition and
  3-5 per live splitter drag (13-18 and 70-77 before the resize work below).
  `interpolation` only blends frames.
- The auto accent samples the picture (`screenshot-raw`) only as playback
  (re)starts after open or seek, and on pause (`_request_accent_sample`). A
  screenshot of the full frame holds mpv's frame delivery up: sampling every
  2 s put 13-14% of frames a refresh or more off schedule in fullscreen relay
  playback (22% with the old blocking render), against ~1% without it, while
  mpv counted no dropped frames (2026-10-07, VRR panel, presented frames
  timed against DRM vblank timestamps). Judge frame pacing by when frames
  reach the screen, not by mpv's drop counters.
- No synchronous mpv property reads in periodic GUI-thread code. A read
  waits for mpv's core, which can be waiting for the GUI thread to render:
  two of `_stats_loop`'s reads stalled ~210 ms under display sync. The stats
  tick reads `_OBSERVED_PROPERTIES`, cached by mpv's event thread (they stay
  live while paused, so `buffer_report` still carries live values).
- Under qasync the loop turned ~once per rendered frame (~25/s) while
  `render()` waited out each frame (before `video-timing-offset=0`). Media
  pumps must move batches per loop turn regardless: per-packet
  `to_thread`+`drain` capped the uplink at ~12 pkt/s (starved the server
  below realtime), and the 64 KiB StreamReader default capped the downlink
  at ~1.6 MB/s. See `_UPLINK_BATCH` / `_DOWNLINK_READ_LIMIT` in
  `relay_client_core/client.py`.

**mpv (python-mpv, embedded)**
- The downlink is a live Matroska stream via a per-load localhost `tcp://`
  socket. Keep the dedicated sender thread: python-mpv's custom-stream adapter
  copies bytes one at a time in Python and capped lossless HEVC near 200 Mbps.
- Relay `loadfile` options must disable mpv's network timeout for that epoch.
  Pausing legitimately silences the TCP pipe; the default 60-second read timeout
  became a false EOF after resume drained the cache. Stop/seek and real transport
  failures still close the pipe explicitly; ordinary local playback keeps its
  configured timeout.
- When Qt's window is unexposed (e.g. another Wayland workspace), acknowledge
  render updates with `skip_rendering=True` and a current OpenGL context. Relying
  only on Qt paints makes libmpv count every hidden frame as a renderer drop.
- Post-seek: **never** pass `start=`; we run `rebase-start-time=no` so the new
  stream's absolute PTS place playback and external audio aligns itself.
  Reload = `stop`, close old buffer, `await asyncio.sleep(0.15)`, then
  `loadfile` — no synchronous mpv property reads during teardown.
- mpv OSC (LuaJIT) intermittently crashes mpv's event thread on stream
  reloads → OSC off by default. LuaJIT's caught SEH exception `0xe24c4a02`
  in faulthandler output is *benign noise*, not a crash. mpv's built-in
  scripts (stats, console, select…) still run on LuaJIT with
  `load_scripts=no`. But on Windows each such exception makes faulthandler
  dump every thread while they run, and that dump itself crashed 2 of 8
  desktop test runs (access violation; 0 of 16 with faulthandler off).
  `tests/conftest.py` and `relay-desktop --debug` limit Windows dumps to
  the faulting thread.
- Zero-copy VA-API (the Linux default on an Intel GPU,
  `hwdec=vaapi,auto-copy-safe`) is safe only with `_freeze_picture`. mpv
  keeps its last frame across `stop`; a redraw once that decoder is gone
  syncs a retired surface, and iHD crashes in
  `paintGL → mpv_render_context_render → vaSyncSurface` (a real core in
  August 2026; reproduced ~5 min into `tools/hwdec_stress.py` with
  `RELAY_HWDEC=vaapi` on 2026-11-03). From just before every `stop` (and
  before its input closes) until the playback restart of the entry id the
  next `loadfile` returned, nothing draws mpv's frames: the widget paints a
  copy of its last picture and the HDR surface its own framebuffer. Both
  take each frame with `skip_rendering`, which never maps its surface: mpv
  waits ~200 ms for a frame to be taken, the new stream's first included,
  before it reports the restart, and leaving them stalled every load by that
  much (37 "not being called or stuck" logs in 31 loads). Thawing on any
  restart crashed the HDR surface within 1.5 minutes: a late restart of the
  stopped file arrived after the stop. python-mpv's `loadfile()` drops the
  entry id; `MpvPlayerView._loadfile` keeps it.
  With the freeze, 35 minutes of stress (~1,330 actions: relay seeks and
  session restarts, the HDR surface, local loads) ran clean, and so did 333
  natural ends of file, which no freeze precedes (8- and 10-bit HEVC,
  `hwdec_stress.py --local FILE --eof`; the unfixed build crashed after ~150
  stops). NVIDIA GPUs on Linux also decode zero-copy (`nvdec,auto-copy-safe`,
  verified 2026-12-04 on the RTX 5090 / driver 620.73.04 under Wayland and
  XWayland: 136 relay seek/restart/fullscreen/sidebar actions across 8-bit
  lossless and 10-bit streams, 41 natural 10-bit EOF teardowns, HDR10 and FFV1
  fallback all ran clean with 0 errors; client CPU fell 42-71% and GPU power
  dropped 1.2-3.4 W). Other Linux GPUs keep copy-back (`auto-copy-safe`;
  their zero-copy paths are untested). Measured in the player on battery
  (2026-11-03, fullscreen, a 2880x1620 relay stream): zero-copy drew 7.10 W
  at 8 bits and 7.24 W at 10, copy-back 7.97 and 8.44 W, and the client's
  CPU fell from 44-54% to 17-18%.
- Fullscreen transitions resize the video widget at every step of the
  chrome slides. Pinning it at its final size (`_pin_player`) used to
  replace 17-23 resizes per transition (100-200 ms stalls, ~12 drops while
  each cost ~80 ms) with one jump of the picture to that size: 28% in scale
  and 144 px entering, 22% leaving ~0.6 s later. With the scaled picture
  below, transitions run at 107-117 fps for 1080p and 4K sources alike, the
  picture moving at most ~6% per frame (2026-10-07). Hyprland
  sends one configure for fullscreen and animates the rest itself. The
  control bar slides through a stand-in in the root layout
  (`_controls_dock`) so the video grows into its space; it rides on top and
  becomes the overlay (or re-docks) where it lands. The sidebar slides
  resize the video the same way in both directions; its hide slide used to
  pin the video instead, which made collapsing look unlike expanding.
- While the video widget is being resized (slides, fullscreen, splitter
  drags; until 100 ms after the last resize) it does not render mpv at each
  size. mpv renders into a framebuffer of ours only for a new video frame
  (re-allocated once the view has grown or shrunk 15%), and each paint blits
  that picture scaled into the widget, anchored on the letterboxed picture
  rect so it never stretches (`_paint_scaled`); then one sharp render at the
  settled size. Rendering at every size cost up to ~5 ms of the 8.3 ms frame
  (mpv re-creates its targets per size): fullscreen transitions ran at ~90
  fps (58-73 for 4K), 4K drags at 82-85. Cover mode, zoom/pan/align/rotate
  and other non-plain geometry render at each size as before. Verified with
  screen captures of a marker pattern: never blank, upright, unstretched.
  Any exception in that path disables it and renders directly (an exception
  escaping `paintGL` is a native crash).
- `MpvPlayerView.resizeEvent` also skips the mpv render QOpenGLWidget makes
  inside its resize handling and calls `update()` instead: a slide step
  resized the widget two or three times per frame. Keep the `update()`: Qt
  does not always repaint a resized QOpenGLWidget on its own, and without it
  116 frames of one fullscreen test were composited from the freshly
  allocated, unrendered framebuffer.
- mpv's render context is bound to one GL context. Freeing it while a video
  plays tears the video down ("Video was forcefully killed"). It moves
  between the widget and the HDR surface only in `_prepare_surface`, before a
  `loadfile` and with mpv stopped. When the right surface changes during a
  video, the player reloads at the position instead (`hdr_surface_stale`).
- On Wayland every geometry change of a native child window (a subsurface)
  makes Qt expose the parent window, which repaints and presents it in full
  at once. An HDR surface that followed the player per Move/Resize event held
  slides to 15-57 steps a second (the widget: 110-186). On Wayland the
  surface now spans the window and never moves (`HdrPresenter.cover`): the
  picture moves within it, and the surface is clear around it, so the window
  repaints as it does around the widget. Everything the surface paints is on
  the GUI thread, inside the window's 8.3 ms frame: time it by phase
  (`HdrPresenter.last_phases`, `tools/hdr_desktop_check.py`) before blaming
  the compositor.
- `QWidget.render` draws nothing for a widget that carries a graphics effect.
  `RenderFlag.DrawWindowBackground` (the default) first fills the widget with
  its palette's Window colour. The overlay mirror renders with `DrawChildren`
  only, with the fade's effect switched off, and applies the opacity when
  compositing. A widget over the player that paints only part of itself
  names that part (`mirror_rect`). The busy ring spans the player, and
  mirroring all of it at every resize step cost 1.3-5 ms of each frame.
- Declare the HDR surface's luminances. Hyprland tone-maps a surface whose
  range exceeds the output's peak, and Qt's `QColorSpace.Bt2100Pq` tag
  carries no luminances, so it claimed PQ's 10000 nits. mpv had already
  mapped the video to the 1107-nit panel, and Hyprland compressed it again:
  white 203 -> 111 nits, highlights 1107 -> 258 (2026-11-02). On Wayland
  `HdrPresenter` describes itself (`hdr_output.describe_pq_surface`: peak,
  SDR white) and its format carries no colour space. Never add one back
  there: Qt would create a second colour management surface for the same
  `wl_surface`, a protocol error that ends the connection.
- On Windows `requestUpdate()` (and every Qt timer, so `asyncio.sleep` too)
  arrives on a `WM_TIMER`, which Windows generates only once the message
  queue is empty. A frame-paced animation keeps the queue busy, so a child
  window's update requests wait until it ends.
- For external auxiliary media, load the video-only epoch paused, then issue
  exactly one raw-argument `audio-add` after mpv's `playback-restart`; use
  `sub-add` instead only when source metadata confirms subtitles without audio.
  Video-only originals need no external attachment. The single external
  demuxer contributes both audio and subtitle tracks. Attaching during
  `loadfile` positions the original demuxer at zero and makes far seeks decode
  through old media. On desktop, release the load-time hold when the attachment command
  returns (`audio-pts` is not reliable while paused), and preserve the caller's
  pause intent across that hold.
- For a server-file session confirmed as `aux_tracks:"muxed"`, never attach
  `/media` or issue `audio-add`. Prepare any confirmed cached font view before
  the first `loadfile`, then re-enumerate and remap track choices after every
  fresh epoch. Requested mode alone is not authoritative.

**GPU stacks (server box: RTX 5090 "Blackwell"; Windows until 2026-11, now Arch
Linux — the rules below were found on Windows unless they say Linux)**
- Linux: CUDA and cuDNN come from Arch (`cuda`, `cudnn`); only
  `onnxruntime-gpu` and `tensorrt-cu13-libs` live in the managed runtime
  (`--no-deps`; Arch's onnxruntime has no TensorRT provider, the AUR's
  TensorRT 11 is too new for ORT 1.31). ORT's TensorRT provider `.so` has
  no RUNPATH: `libnvinfer.so.10` must be preloaded or on the
  `LD_LIBRARY_PATH` the process started with, or TensorRT sessions
  silently land on CPU (`activate_runtime` sets the variable for the
  worker; `upscale_cli.infer` preloads).
- Linux: the inference worker attaches the parent's shared memory with
  `attach_shared_memory` (no resource tracker). A plain attach let the
  worker's tracker unlink the parent's blocks at worker exit, so the
  restart-once-on-crash replacement could not attach.
- ORT TensorRT EP corrupts the process heap under streaming → it lives in a
  subprocess (`SubprocessUpscaler`), restart-once-on-crash. The uint8 graph
  wrapper's tail must stay `Transpose(float) → Cast(uint8)` (3-5x faster TRT
  engines than NCHW-uint8 output; uint8 only legal at network boundaries).
  TRT has no 16-bit integer tensors: deep-colour sessions' rgb48 frames cross
  the graph boundary as uint8 byte pairs (`wrap_rgb48_io`, [N,H,W,3,2]) so the
  CPU side only reinterprets buffers; the 10-bit output is exact in fp16.
- NVDEC decode + NVENC encode concurrently in one process → native AV.
- Display mapping's libplacebo (Vulkan) runs in an `ffmpeg` subprocess,
  never in the pipeline process beside NVENC. Each epoch gets its own, and a
  spare is started for the next seek (device creation is ~0.3 s; first
  mapped frame ~0.4 s from a spare, ~0.65 s cold; ~90 fps at 4K DV). Packets
  go in, and 10-bit frames come out, as NUT over localhost TCP:
  - NUT keeps the source's PTS exactly; Matroska rounds to milliseconds.
  - A Windows anonymous pipe passes a few KB per read: 4K frames moved at
    ~1 fps through one.
  - PyAV cannot give a new stream the source's hvcC, so packets go in as
    Annex B with the parameter sets in band. The DV RPU decodes without
    its configuration record.
  - NUT's muxer needs increasing DTS no later than each PTS (Matroska B-frame
    sources have none), so the mapper stamps its own decode clock below the
    PTS.
  - NUT carries no colour description, and HEVC's decoder resets what its
    VUI leaves out: a `setparams` ahead of libplacebo fills those tags from
    the container (`container_fill`), or a container-only PQ source is
    mapped as SDR.
  - Muxed audio and subtitles wait in `hold()` for the frames written
    before them. When nothing goes in and nothing comes out for 0.25 s they
    go on regardless (a long audio tail after the last video packet), and
    `hold()` blocks beyond 4096 items. The reader also checks while it
    waits for ffmpeg to connect: ffmpeg sends nothing until it has probed
    its input, and a capped `hold()` deadlocked there.
  - The child runs with `VK_LOADER_LAYERS_DISABLE=~implicit~`: the box's
    overlay layers (Steam, OBS, Galaxy, EOS, ASUS) otherwise load into it.
  - FFmpeg's libplacebo filter takes the target's luminance from the source
    frame and has no target-peak option (9.0.2 and master), so PQ targets
    are not fitted to the display: only DV profile 5 is mapped for them.
- Never open a session while an earlier one may still hold its native
  owners. A teardown the server did not acknowledge (control connection
  already dead: suspend, network drop) leaves that unknown, so clients
  remember the session and poll `GET /status` before the next
  `open_session` (`docs/PROTOCOL.md` §1.1; 60 s against the server's 45 s
  worst case). On the desktop `_confirm_previous_release` is the one gate,
  in `_open_session`; do not add an open path around it.
- A session opened with `resume` (`docs/PROTOCOL.md` §1.2; the desktop
  client and `relay-client` ask for it) outlives its control connection by
  the server's grace period (`SESSION_RESUME_GRACE_S`, 120 s) and is listed
  in `/status` all that time, past the 60 s poll. The release gate therefore
  resumes and tears it down first (`wait_session_released(resume_token=)`);
  keep the token with the session id wherever an unacknowledged teardown is
  remembered. While held, the server's pipeline holds at the watermark and
  `_emit_downlink`'s 30 s stall deadline is suspended: the grace period alone
  ends the session. A handler whose session a resume took over
  (`session.ws is not ws`) must leave it alone.
- TRT builds engines from *live timing measurements*: engines built while the
  GPU is busy (user games on this box) are permanently slow — delete
  `<models-dir>/.trt_cache` (it sits beside the models) and rebuild with an
  idle GPU.
- **Reproduce any playback bug on the `passthrough` model first.** This GPU is
  shared with whatever the owner is doing on the box, so a model that normally
  keeps up can quietly fall under realtime — and a starved pipeline produces
  exactly the client-side symptoms you are usually trying to measure: dropped
  frames, rebuffers, stalls. Passthrough takes inference out of the picture;
  put the model back once the behaviour is understood. The tells that you are
  measuring contention rather than the bug are `/status →
  sessions[].pipeline.fps` below the source frame rate and the client's mpv
  `cache` draining toward zero. Desktop shows buffering and optional metrics;
  the actionable "server is not keeping up" warning is an Android feature
  and remains unimplemented on desktop. This cost a round of confounded
  frame-drop measurements
  on 2026-07-26. Match the *network* the same way: a tier the client's Wi-Fi
  cannot carry starves it just as effectively, and looks identical.

## Known issues / current debugging front

- **Intermittent server crash** (~1 in 5 full 4K lossless-hevc runs), native
  AV, cause not yet pinned — need a faulthandler stack from a crash (server
  prints it to its terminal). If it lands in NVENC, the plan is to move encode
  into the worker subprocess like TRT.
- Single-box operation contends (server pipeline + client decode); the Linux
  laptop client is the intended topology.
- FFV1 has no hardware decoder anywhere (codec-inherent); lossless-hevc is
  the recommended lossless tier for live playback.
- **HDR output: Wayland only, Windows a prototype** (`docs/HDR_OUTPUT.md`).
  - Qt Widgets' backing store is SDR on every platform, QOpenGLWidget
    included. So an HDR video on a screen in HDR mode plays on a native PQ
    surface over the player (Qt >= 6.10.2, wp_color_management_v1), with the
    overlays mirrored onto it. The surface declares the display's peak, so
    the compositor does not tone-map it again. Everything else stays on the
    widget unchanged.
  - Hyprland shows it as HDR with the monitor's `cm = "hdr"`, and in
    fullscreen on an SDR screen it switches the screen to HDR itself for the
    surface (`render:cm_auto_hdr`). The player moves an HDR video onto the
    surface when fullscreen settles and back to the widget when it ends
    (one reload each way); docs/HDR_OUTPUT.md has the steps.
  - On the laptop the surface matches the widget for steady playback,
    overlay motion, sidebar slides and splitter drags (2026-11-02, 120 Hz).
    Fullscreen transitions run at 101-110 fps entering (the widget: 118) and
    84-99 leaving (111-112).
  - Windows (`RELAY_HDR_WINDOWS=1`): a D3D11 HDR10 swap chain fed through
    `WGL_NV_DX_interop2`. Its transitions run at 60-85% of the widget's rate.
  - NVIDIA on Wayland has no 10-bit EGL window configuration, so the HDR
    surface fails its colour-depth check (`HdrPresenter._check_depth`) and
    HDR videos play tone-mapped on the widget. Before the check they played
    black. A 16-bit float surface works there but needs EGL outside Qt
    (docs/HDR_OUTPUT.md, "NVIDIA").
  - Judged by eye on the laptop panel and on the Windows prototype
    (2026-11-02): white matches the interface's, highlights reach the
    display's peak. Screenshots in HDR mode are 8-bit conversions and cannot
    show that (`tools/hdr_desktop_check.py --hold` keeps a clip up to look at).
  - The player pins the render API to mpv's `gpu` renderer, which ignores
    Dolby Vision and HDR10+ (gpu-next, through the render API from mpv 0.43,
    is `RELAY_RENDERER=gpu-next` until it has been measured).
- Anamorphic uplinks: when a client sends no
  `open_session.video.sample_aspect_ratio`, the server reads it from the
  H.264 SPS / HEVC parameter sets in `extradata_b64`
  (`relay_server/source_aspect.py`); Android sends only what the container
  declares.
- `gitignore`d and machine-local: `models/` (onnx + trt cache), `mpv-dev/`
  (Windows libmpv DLL), venvs, `*.mkv` test media. The laptop needs none of
  them (distro libmpv + no models client-side).

## Testing conventions

- Integration tests spin the real server in-process on a private port pair
  (see `tests/ports.py::free_port_pair` — never check-then-use ephemeral
  ports; Linux's default ephemeral range starts at 32768).
- Native Qt playback tests use `tests/qt_helpers.py::playback_loop` so closed
  qasync loops retire their remaining native timers on the GUI thread. Leaving
  those timers for cyclic GC caused a reproducible crash in the next Qt loop.
- GUI verification: offscreen smoke pattern — `QT_QPA_PLATFORM=offscreen` +
  `relay-desktop --headless --settings-scope <test>` (or pass matching
  `DesktopOptions`) and drive `MainWindow` slots directly. Seek verification needs a file with a
  sparse keyframe interval (`upscale-cli sample` output has keyint 250).
- PTS equivalence is the core invariant: demux the downlink MKV and compare
  against source packet timestamps (see `demux_downlink_pts`).
