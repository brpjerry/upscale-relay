# Upscaled downloads: design (2026-12-25)

## What and why
Owner's request: download a server-library video upscaled, with the settings playback uses, from the Android
app and the desktop player. A third tab, "Downloads", beside Server and Local. Long press (Android) or right
click (desktop) on something in the server library starts one. The folder they go to is configurable.
The owner wants the feature DELIVERED fast, without cutting quality. Encode speed is a nice-to-have.

Owner's decisions (2026-12-25): the transfer runs WHILE the server renders, not after it; single videos
only, no folders.

Non-goals: folders, parallel segment rendering, downloads of local files, re-downloading when settings
change, playing a video before its download has finished, a queue UI on the server.

## Approaches
1. **The server renders a file, clients fetch it over HTTP while it grows (chosen).** The result is a normal
   indexed MKV with every audio/subtitle track, fonts and chapters. The client may sleep, close or lose
   Wi-Fi meanwhile, and an interrupted transfer resumes where it stopped. Both clients stay thin. Costs temporary
   disk on the server, and both ends need the new version.
2. Clients record the playback stream. No server change, but a relay stream is an unindexed live MKV
   without its large fonts, chapters or (for PGS) its subtitles. Android has no muxer for that, and the
   client must stay connected for the whole render. Slower to build well.

## Contract (HTTP on the control port, additive, no protocol version bump)
`capabilities.downloads: true` when the server has a library and this API. Pairing applies as to every route.

`POST /downloads`, JSON body: `path` (library-relative) plus the `open_session` fields with their
`open_session` meaning, validation and defaults: `model`, `quality_tier`, `display {w,h}`, `fit_mode?`,
`resize_algorithm?`, `high_bit_depth?`, `display_target?`. Answers 201 with a job.
`request_id?`: 32 hex characters the client chose for this download. If the server still has a job (any
state) that was posted with the same `request_id`, it answers 200 with that job and starts nothing. Clients
save it before they post, keep it when they repeat a POST whose answer they did not get, and choose a new one
after `unknown_download`, after `failed`, and on Retry.
Errors: `{"error": code, "message": str}`. A client decides by the HTTP status and shows `message`.
- Final: 400 `bad_message`, `unknown_model`, `unknown_tier`, `unknown_resize_algorithm`; 404 `not_found` (not
  a playable library file).
- Worth repeating later with the same `request_id`: 429 `too_many_downloads` (200 jobs held), 503
  `server_restart_required`, 503 `downloads_unavailable` (no usable downloads folder, or shutting down).
- A repeat that arrives while the first POST with its `request_id` is still being checked waits for that check
  and gets the same outcome: 200 with the job, or the first one's error.

`GET /downloads/{id}`: 200 job, 404 `unknown_download`.
`GET /downloads/{id}/file`: the bytes that exist now, also while the job renders.
- With `Range: bytes=N-` or `N-M`: 206 with what exists of the range at that moment. `Content-Range` ends in
  `/*` until the job is ready, then in `/<size>`. 416 `range_not_satisfiable` when nothing exists at N yet,
  and for `bytes=-N` before the job is ready. 400 `bad_message` for a malformed Range.
- The server cuts the connection when it drops the job during a transfer. A short body means: poll again.
- Without Range: 200 with the whole file once ready, 409 `not_ready` before.
- No ETag or If-Range: the job id in the URL names one file for good.
`DELETE /downloads/{id}`: 204, cancels a render or deletes the file; also 204 for an unknown id. Clients
send it once they hold the whole file, and when the user cancels.

Job:
```
{ "id": str (32 hex, unguessable), "path": str, "file_name": str ("<source stem>.mkv"),
  "state": "queued" | "rendering" | "ready" | "failed",
  "progress": float 0..1 | null, "fps": float | null, "eta_s": float | null,
  "message": str | null,        // to show in any state: engine build, waiting for disk space, a track left out
  "available": int,             // bytes that can be fetched now; only grows
  "size": int | null,           // final size in bytes, once ready
  "head_size": int | null,      // once ready: the first head_size bytes were rewritten at the end
  "duration_s": float | null, "width": int | null, "height": int | null,
  "bit_depth": int | null, "color": {primaries,transfer,matrix,range} | null,   // as downlink_*
  "model": str, "quality_tier": str, "error": str | null }
```
Unknown fields are ignored. Clients poll about every 2 s while a job is queued or rendering.

**Fetching a growing file.** The Matroska muxer appends while it renders and at the end goes back to fill in
its header (duration, seek head, segment size). So a client appends `have..available-1` after each poll;
once the job is `ready` and it holds `size` bytes, it fetches `0..head_size-1` again over the old ones, checks
the size, renames, and only then sends DELETE. Repeating the last steps after a crash is harmless. The server
measures `head_size` from the writes the muxer really made below the end of the file, so it is right for any
source. `available` counts only bytes another reader of the file can already see. A job that ends `failed`
or `404` makes the client drop its partial file: another job's bytes never continue it.

Server rules: one render at a time, first in first out, beside playback (measured: two 1080p to 4K streams
each keep 47 fps on the RTX 5090). No pacing. Files live in a private per-user cache directory
(`--downloads-dir` overrides it), cleared at start-up; a ready file nobody fetched goes after 48 h. Jobs do
not survive a server restart: a client that gets 404 for a job it wants posts it again by itself.
A failed native close latches `restart_required`, as for sessions.

## Both clients
- The settings are taken when the user asks for the download: what an open would send now, with one
  exception. A stream is remapped when its display changes, a file never is. So `display_target` names the best
  this screen shows for playback, not a passing state: `pq` when HDR output is on in the settings and the
  screen can show HDR, also where it switches to HDR only in fullscreen (desktop) or battery saver is on right
  now (Android). `display` is the full player's size, never a small window's.
- States: waiting, upscaling and downloading (one progress, time left), finishing the transfer when it is
  behind the render, done, failed (reason, Retry).
- Transfer to a `.part` name, resumed from its length for the same job id, finished as described above. A finished name that
  exists gets " (2)". The list survives a restart of the client, and unfinished ones go on when the server is
  reachable. No error popups for automatic retries.
- Finished videos play straight from disk without a server, HDR included, with resume/watched history.
- Delete removes the entry and the file (asks first); Cancel stops the job on the server too.
- Without `capabilities.downloads` the action is not offered.

Desktop: tabs Local, Server, Downloads; the Downloads tab is there without a server too. "Download upscaled"
in the server tree's context menu above the watched actions. Folder in the settings, default
`<Videos>/Upscale Relay`. Existing palette and widgets.

Android: destination Downloads after Local. Long press on a server video, which marks watched at once today,
opens a menu: Download upscaled, Mark watched. Runs in a `dataSync` foreground service with a progress
notification, so it goes on with the screen off. Folder in Settings: the app's own storage by default, or any
folder through the system picker (SAF).
