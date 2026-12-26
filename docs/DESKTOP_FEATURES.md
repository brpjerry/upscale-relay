# Desktop library and playback preferences

The desktop client keeps its Local and Server tree browsers, and a Downloads tab
for upscaled videos kept on this computer. The controls below are shared by Linux
and Windows; no protocol upgrade is required.

## Finding a server

Use **Nearby servers** beside the address field to browse
`_upscalerelay._tcp.local.` advertisements. Selecting a result fills the address;
press **Connect** to connect. Discovery updates and removals never replace a
manually entered address. Manual host/port entry remains available when multicast
is unavailable. The server advertises by default; `relay-server --no-mdns`
disables advertisement. `relay-desktop --no-discovery` disables browsing.

A server can require pairing (`relay-server --require-pairing`, off by default).
**Connect** then shows a field for a pairing code beside the address. Have the
server show one (`relay-server --pair`), enter it and press **Pair**. That is
needed once per server address. The credential is kept in
`~/.local/state/upscale-relay/server-credentials.json` (or under
`$XDG_STATE_HOME`), which only you can read. On Windows it is in
`%LOCALAPPDATA%\upscale-relay`, with that folder's permissions. It is sent only to
the address it was made at. `relay-client --pair CODE` does the same, and
both use the same file. If the server revokes this computer, it asks again. The
connection is not encrypted: see [Security status](PROTOCOL.md#7-security-status).

## History, resume, and autoplay

Stable playback progress is saved every five seconds and before stop, source
changes, local fallback, and close. Reopening automatically resumes positions of
at least ten seconds that are more than 90 seconds from the end. The final
90 seconds count as watched. Unknown-duration media retains an explicitly marked
watched state. Scrub previews, pending seeks, and intermediate reload positions
are excluded from history.

The Local and Server trees show watched state or percentage and last-played time,
the Downloads tab the watched state. Right-click a video for **Mark watched** or **Mark unwatched**; marking unwatched clears its
resume position. History keeps the 50 most recently played entries by default.
The Library settings group permits a limit from 1 to 1,000. There is no separate
Recent destination or history backup/import command.

Local identities use normalized absolute paths. Server identities combine the
normalized configured hostname/IP and control port with the library-relative
path. Different endpoints remain separate, even if they serve the same file;
alternate DNS names for the same machine are deliberately different identities.

**Play the next video automatically** defaults on. After natural completion and
confirmed current-epoch relay EOS, the next unwatched sibling is opened in
alphabetical order, regardless of browser sorting. Server pages are traversed
lazily. Eligible partial progress on the next file resumes normally. Autoplay
never enters subdirectories or wraps to the beginning, and stops at directory
end or on an open failure. Transport failures and direct local fallback playback
do not auto-advance. Turning autoplay off leaves the browser context in place.

## Upscaled downloads

Right-click a video in the Server tab and choose **Download upscaled** to keep an
upscaled copy, for example for a trip. The entry is there when the server offers
downloads (`capabilities.downloads`), for single videos only. The copy is made
with what playing the video now would use: model, stream quality, framing, resize
algorithm, 10-bit setting, and the size of the full player on this screen. Later
changes to the settings do not touch it. One thing differs from playing: with HDR
output on, Dolby Vision and HDR10+ are applied for the screen as it is in
fullscreen, because a file cannot be mapped again when the window changes.

The server renders the video, and the client fetches it meanwhile. The Downloads
tab shows the progress and the time left, and every row ends in the action that
fits it: cancel, try again, or delete. Playing something else, disconnecting the
player from the server, and closing the player are all fine: a download goes on
where it was once the player runs and the server answers. A server that restarted
has forgotten its renders, so the client asks again and starts that file over.

Finished videos play from disk without a server, HDR included. Double-click one.
Watched state and resume position are those of the library video, so a stream goes
on where the download was left and the other way round. Autoplay goes on to the
next finished, unwatched download from the same library folder. Deleting a finished
video removes the file and asks first.

Files go to **Settings → Downloads → Folder**, `Upscale Relay` in the Videos folder
by default. A changed folder is for new downloads only. A name that is taken gets a
number. While it is fetched a file is called `<name>.<job>.part`. With several
player windows open, the first one runs the downloads.

## Sorting and browser restoration

The persisted **Name / Newest** preference applies to both trees and to finished
downloads. Directories come first; names are compared without case, including
timestamp tie-breaks.
Server requests send `sort=name` or `sort=mtime` only when that key is advertised
in `library_sort`. Older servers keep their supported name order while the
client retains the selected preference.

The selected tab and each endpoint's expanded folders, selected
path, and scroll anchor survive refreshes and session transitions. Restoration
loads ancestors before descendants and at most ten pages per directory. Removed
paths fall back to the nearest available ancestor. Without library capability,
Local remains usable. The local root directory continues to be remembered.

## When the server does not keep up

If video keeps arriving slower than it plays, a line over the top of the video
says so and suggests a smaller model or a lower stream quality, or a look at the
connection if neither is possible. It leaves by itself after eight seconds,
takes no click or key, and appears once per video until the player is closed. It
waits for a problem that lasts: three 10-second stretches in a row in which less
than 95% of the video that playback needs arrived, with playback waiting for
data at least once, or three interruptions spread over at least 20 seconds
within 90. The first 15 seconds after opening or seeking do not count, nor does
a single network interruption, a pause, or a lost connection to the server. The
cause can be the model or the network.

## When a connection to the server is lost

Playback goes on from what is buffered while the player reconnects by itself, to
the control connection and to the ones that carry the video. After losing the
latter the video continues at the position on screen, with the short wait of a
seek, and a line over the video says so if reconnecting takes more than a
second. If the video connection stays away for 60 seconds while the control
connection is there, playback ends with an error. The position is saved as after
any other end: opening the video again resumes there by the rules for resuming.
A video connection that stays open but brings nothing for 15 seconds, while the
player waits for it, is replaced in the same way; the first video after opening
has 60 seconds. With a server older than this feature, a lost video connection
ends playback at once, and a silent one leaves the player waiting, as before.

## Playback settings and mpv options

The scrollable settings dock separates Streaming, Video timing, Subtitles,
Controls, Library, Appearance, and Diagnostics. It opens from the top bar, and
in fullscreen from the control bar, over the video. Model, stream quality,
framing, and resize-filter changes restart
at the cached playback position while preserving pause intent, audio/subtitle
choices (including subtitles off), and delays. Rapid changes coalesce; new user
actions supersede older startup work. Track choices are remapped using type,
language, title, codec, channel/default/forced metadata, and duplicate occurrence
rather than relying on old numeric IDs.

Resolution ceilings (including skipping 4K and UHD-scope sources such as
3840x2160 and 3840x1600) are enforced server-side via each model's or
`.multi.json` preset's `max_height` manifest (default `2159` for >1x upscalers,
uncapped for 1x models), so no client-side pre-probe or 4K passthrough toggle
is needed. When the server skips every stage for exceeding `max_height` /
`max_width`, `session_opened.model_skipped_by_bounds` is `true` and the
now-playing line reads `passthrough (above max resolution)`. Users who want a
1x model to skip 4K sources should set an explicit `max_height` (such as
`2159`) in that model's `.json` sidecar; resolution guards require a server
with manifest `max_height` support.

HDR sources (PQ or HLG) always stream with 10-bit color and their HDR metadata:
mastering display and light level, HDR10+, and the Dolby Vision RPU of a
profile 8 source (docs/PROTOCOL.md §3.5). **Use 10 bit video** (off by
default) streams every other video at 10 bits too, whatever the source's own
depth; off, they stream at 8 bits, 10-bit sources included. The model's output
keeps its in-between levels, so gradients band less, and the stream is smaller
at the same quality tier. At `hevc-qp4`, 2880x1620, through AnimeJaNai, a
10-bit anime episode took 78 Mbps instead of 113, and an 8-bit one 24.9 instead
of 46.0. It costs more elsewhere:
- **On the server**, the model runs on 16-bit RGB. For a 1080p source its
  throughput on the RTX 5090 fell from 51 to 31.5 fps, enough for 24p but
  marginal for 30p.
- **On the Lunar Lake laptop**, fullscreen playback on battery drew 7.24 W
  instead of 7.10 with zero-copy decoding, the Intel default. With copy-back
  decoding (`RELAY_HWDEC=auto-copy-safe`) it drew 8.44 W
  instead of 7.97, most of the difference spent copying twice the bytes back
  from the GPU.

Toggling it restarts an SDR stream; an HDR one is 10-bit either way.

**Show HDR videos in HDR** (on by default) plays an HDR video as HDR while the
window's screen is in HDR mode. That works on Wayland with Qt 6.10.2 or later;
on Hyprland, set the monitor's `cm = "hdr"`, or go fullscreen: Hyprland then
switches a screen in SDR mode to HDR for the video, and back afterwards
(`render:cm_auto_hdr`, on by default). Entering and leaving fullscreen each
reload the video at its position. The video then renders on a
native PQ surface over the player, with mpv converting it for the display's
peak brightness. The control bar, the cards and the settings sheet are drawn
over it at the display's SDR white level. The hint under the switch says when
a video is playing in HDR. Switching the display's HDR mode, or moving the
window to a screen of the other kind, reloads the video at its position. In
every other case (the switch off, an SDR screen, an SDR video, another
platform) mpv tone-maps HDR to SDR from the 10-bit signal and its mastering
metadata, as before. A local fallback keeps the source's HDR, as the server
read it. The libmpv render API runs mpv's `gpu` renderer, which uses static
metadata only, so a server that can apply Dolby Vision and HDR10+ does it for
the display the video is shown on (docs/PROTOCOL.md §3.6).
Where the video plays as SDR, the server tone-maps Dolby Vision and HDR10+ to
SDR by their metadata. Where it plays as HDR, the server reshapes Dolby Vision
profile 5 to PQ; other Dolby Vision profiles and HDR10+ arrive on their HDR10
or HLG base, which mpv fits to the display's peak as it does HDR10. When that
changes (the display's HDR mode, the setting, fullscreen where Hyprland
switches to HDR), the reload asks the server to map for the new display. The
info card says when the server applied them, and follows each remap. Other
servers, and local playback, send Dolby Vision and HDR10+ along unused, as
before. docs/HDR_OUTPUT.md has the design and its measurements.

These controls set mpv options; the player keeps their values itself
(`AppSettings.mpv_defaults` in QSettings) and sets them on mpv at startup, at
each session start, and after an edit once playback is stable:

| Control | mpv option |
|---|---|
| Default subtitle selection: Auto or Off | `sid` |
| Ordered preferred subtitle languages, e.g. `en,ja` | `slang` |
| Video synchronization: audio, display-resample, display-vdrop | `video-sync` |
| Motion interpolation | `interpolation` |
| Interpolation scaler | `tscale` |

**The player does not read or write `mpv.conf`.** libmpv runs without its
configuration, so standalone mpv settings (scalers, profiles, `hwdec`, screenshot
options) do not reach the player and its settings do not reach standalone mpv.
Key bindings are the exception: the user's `input.conf` is loaded from the folder
mpv itself uses (`MPV_HOME`, `$XDG_CONFIG_HOME/mpv` or `~/.config/mpv`, `~/.mpv`,
`%APPDATA%\mpv`). Screenshots (`s`, `S`) are PNG files in the Pictures folder.
mpv's resume (`resume-playback`) is off: the player keeps its own history.

Language preferences use native mpv semantics; there is intentionally no
additional persistent subtitle-title preference. The current-video track picker
is session-only and takes precedence for that session. Relay-owned options such
as absolute timestamps, buffering, stream timeout, and the hardware decode
mode are application-controlled.

Scrubbing displays the proposed timestamp and signed delta. Release commits one
seek; Escape or loss of slider focus cancels it. The two skip buttons move by
the **Skip amount** in the settings, 85 seconds by default. They, keyboard
seeking, and chapter markers use the same bounded seek path. Proposed timestamps
do not replace actual playback progress in history.

## Diagnostics and logs

**Show playback diagnostics** and **Write client diagnostic logs** are independent,
persisted settings, both off by default. Hiding diagnostics leaves metrics,
buffer reports, history, and enabled logging running.

Client logs are timestamped `upscale-relay-client-*.log` files beneath the platform
Documents directory (including redirected Documents locations). Settings show
the actual file path. The writer keeps ten files, rolls at approximately 2 MiB,
and bounds its queue and line length. On overload, records may be dropped;
logging failures are shown in settings and never interrupt playback.

Logs include application/session lifecycle, discovery failures, seek/restart/
autoplay events, telemetry every ten seconds, mpv warnings/errors, and uncaught
Python, thread, and asyncio exceptions. Media URLs and authentication tokens
are redacted before records enter the writer queue. Configuration contents are
not dumped. Existing `--debug` and `--trace` console behavior is unchanged.
Server logs remain separate and retain their own defaults.

## Verification and test isolation

Tests must pass an isolated `settings_scope`. `DesktopOptions.input_conf_path`
and `log_root` (also `--input-conf` / `--log-root`) override filesystem
locations. An isolated scope or headless mode supplies temporary input.conf/log
paths when overrides are omitted; real discovery is disabled by default in those
modes. Tests never use the user's mpv key bindings or production history.

The feature tests cover history policy, configuration merging/watchers, discovery,
sorting/restoration, startup cancellation, pause/track continuity, autoplay,
logging, and scrub controls. Real passthrough tests cover local and server sources,
resume, paused restart, seek, reopen, natural completion, and hidden-diagnostics
buffer reporting, with both native and libavformat Matroska demuxers. Run native
Qt tests through `tests/qt_helpers.py::playback_loop`.

```bash
python -m pytest tests -q
# CPU-only test host, with no NVIDIA encoder:
RELAY_LOSSLESS_HEVC_PROFILE=x265-ultrafast python -m pytest tests -q
# On a machine with an active Wayland compositor:
QT_QPA_PLATFORM=wayland RELAY_TEST_WAYLAND=1 python -m pytest tests/test_desktop_parity_playback.py -q
```

The full Linux suite passed on 2026-09-26: **344 passed, 4 skipped**, using
`RELAY_LOSSLESS_HEVC_PROFILE=x265-ultrafast` on the CPU-only test host. Native
Wayland and headless passthrough checks also passed for both sources. This is not
a new GPU throughput benchmark. Windows playback smoke still needs a Windows
machine with the documented libmpv DLL; it was not run on this Linux host.
Warnings about dropped frames, recents, and backups
remain outside these changes; the
[comparison with Android](DESKTOP_ANDROID_PARITY.md) lists what is still open.
