# Upscale Relay Protocol v1

Contract between any client (desktop, Android) and the upscale server. Three
channels per session:

| channel  | transport                  | content                                   |
|----------|----------------------------|-------------------------------------------|
| control  | WebSocket `/control`       | JSON messages (this spec, §2)             |
| uplink   | TCP, framed packets (§3)   | source video elementary stream, client→server |
| downlink | TCP, framed packets (§3)   | chunks of an epoch Matroska stream, server→client |

Status/metrics: `GET /status` on the control port returns JSON. Most of it is
diagnostic (pipeline rates, stage times, queue depths; consumed by GUIs and
tests) and may change without notice. The fields in §1.1 are a stable contract.
Upscaled downloads, which need no session, have their own HTTP routes (§8).
The server-library HTTP surface is documented in
[SERVER_LIBRARY.md](SERVER_LIBRARY.md).

### 1.1 `GET /status` fields clients may rely on

A client that loses its control connection never receives `closed`, so it
cannot tell from the session protocol whether the server released its
session's native resources. It may poll `GET /status` instead.

| Field | Meaning |
|---|---|
| `sessions[].id` | one entry per session the server still holds; equals `session_opened.session_id`. `sessions` is always present (empty when there are none) and every entry has an `id` |
| `restart_required` | always present; `true` once a native session close has failed. The server then answers every `open_session` with the fatal error `server_restart_required` until it is restarted |
| `native_teardown_error` | `null`, or `{session_id, error, restart_required: true}` describing the most recent failed close. Informational: `restart_required` is `true` in every response where this is non-null (it is derived from it), and it is the flag to act on, since the named session is not necessarily the poller's |
| `sessions[].pipeline.auto` | diagnostic, present only for sessions opened with `model:"Auto"`: `{range_max_height:int\|null, model:str}`, the Auto range the source fell in (`null`: the final "above" range) and the model, preset or `passthrough` it names. `active_stages` lists the stages actually running after the display trim. `models` lists `Auto` first when it is advertised |
| `sessions[].pipeline.held_frames` | diagnostic: `{reused:int, rate:float}`, how many frames repeated the one before and got its upscaled picture instead of a run of the model, and their share of all frames that got this far, over all epochs. A seek may still discard some of them before they are encoded. `null` unless the server reuses held frames (`--reuse-held-frames`, or the switch in its tray app) and the session runs a model. A repeat is sent with its own PTS |
| `downloads` | diagnostic: `null` without the feature, else `{queued:int, ready:int, rendering}`, where `rendering` is `null` or the pipeline numbers of the download being rendered (§8). It names no job |

Ordering guarantee: a session leaves `sessions` only after its native close
(pipeline workers, encoder/mux and inference owners) has returned, whatever
ended the session: `teardown`, a dropped control connection, a failed open or
server shutdown. When that close failed, `restart_required` and
`native_teardown_error` are set no later than the removal, so no response shows
the session gone with its failure still unrecorded. A client that polls until
its session id is absent therefore reads the outcome from that same response:
`restart_required: false` is equivalent to having received `closed`; `true`
means it must not open a replacement session until the server is restarted.

Timing: the server notices a dead control connection through its WebSocket
heartbeat (a ping after 20 s without incoming data, and 10 s more for the pong,
so within 30 s), and the
pipeline close that follows is bounded at 15 s, after which it counts as
failed. A session that had finished opening, and was not opened for a resume
(§1.2), is therefore gone, or `restart_required` is set, within 45 s; it stays listed until then, so a
listed session means "keep polling", not "stuck". Closing a session whose
`open_session` is still running ends a first-use TensorRT engine build within
seconds; the unfinished engine is thrown away and the next open starts over.
One case takes longer: a model that runs inside the server process (no
TensorRT) finishes loading first.

Recovery procedure both clients implement: a client that did not receive
`closed` remembers the session id with the server's host and port. On its next
control connection to that server, before any `open_session`, it polls
`GET /status` at once and then every second, for 60 s:

0. If the session was opened for a resume (§1.2) and the server still
   advertises `session_resume`, first send `resume_session` with its
   `resume_token`, then `teardown`, and close the connection once `closed`
   arrives (the server ends it too, as after any teardown). Then poll as
   below: after `closed` the first poll no longer lists the session, and it
   still says whether the server needs a restart. A `resume_failed` error
   only means this takeover failed (the session may be gone, closing, or
   held with another token); the polling gives the verdict, with its
   usual bound. A connection lost before `closed` is
   no answer, as for a failed request below. Send the token only to the
   host and port that issued it, never to another name for the server, and
   not to a server whose `server_id` differs from the issuer's (another
   install now answering at that address).
   Without this step a held session stays listed for its whole grace period,
   past the 60 s.
1. `restart_required: true`: stop; the server must be restarted (checked first).
2. Its session id absent from `sessions[].id`: released; proceed.
3. Still listed after 60 s: stop.
4. A non-2xx or malformed answer (no `sessions` array, an entry without `id`):
   stop. A request that fails in transport is not an answer: the question
   stays open and is asked again on the next connection.

The server's worst case for an opened session is 45 s, the sum of the two
timeouts above (`CONTROL_HEARTBEAT_S` x 1.5 and `PIPELINE_CLOSE_TIMEOUT_S`).
A session opened for a resume adds its grace period (`resume_grace_s`, 120 s
today) to that, which is why step 0 comes first for one.
Clients poll for 60 s so that one which reconnects the moment its connection
died still sees the release. A server change to either timeout must stay
within 45 s, which `tests/test_server_status_contract.py` checks.

### 1.2 Resuming a session on a new control connection

A dropout longer than the heartbeat window (§2) ends the control connection
however much video the client has buffered. A client that asks for it keeps
its session through one instead. Additive: no protocol version change.

1. The server advertises `capabilities.session_resume: true`. The client sends
   `open_session.resume: true`. `session_opened` then carries `resume_token`
   (a fresh secret: session ids are public in `/status`) and `resume_grace_s`.
   Without the request nothing changes, so older clients (Android v0.24) keep
   the 45 s release of §1.1.
2. When that session's control connection is lost (it ends without
   `teardown` and without a normal close, code 1000), the server holds the session for `resume_grace_s` seconds instead of closing it. Its
   pipeline holds at the watermark (no buffer report can arrive), nothing it
   would send on the control connection is kept, and its media connections
   stay as they are: TCP carries them through a dropout, and they resume by
   themselves. `/status` lists it with `control_attached: false`
   (diagnostic). When the grace period ends, or the session fails meanwhile,
   it is closed exactly as a session whose connection dropped (§1.1 ordering).
3. The client keeps playing from its buffer and reconnects: `hello`, then
   `resume_session{session_id, resume_token}` in place of `open_session`. The
   server answers `session_resumed` and the new connection is the session's
   from then on, `teardown` included. A resume may arrive before the server
   has noticed the old connection is dead (the client's heartbeat fired
   first): the server closes the old connection with code 4001 and the
   session stays. A client whose connection closes with 4001 lost its
   session to another connection and does not try to resume it. A
   resume of an unknown, closed or closing session, or with the wrong token,
   gets the non-fatal error `resume_failed`; the session is then lost and the
   client ends playback as before.
4. `session_resumed` says what the client missed: `state`, `epoch`, the
   current epoch's `downlink_color`/`downlink_mapping` (mapped sessions,
   §3.6), `buffer_target_ms`, `uplink_attached` and `downlink_attached`.
   A `seek` sent before the drop whose `seek_ready` never came was applied if
   `epoch` is the seek's; if it is lower, the seek never arrived and the
   client sends it again (the server ignores an epoch it already has). The
   client resumes its `buffer_report`s at once.
5. The client retries with backoff, each attempt bounded (a blackholed path
   hangs rather than refuses), until the server refuses or the grace period
   has certainly ended: `resume_grace_s` plus the server's heartbeat window
   (30 s) after the client noticed the loss. An attempt that sent
   `resume_session` and then failed may have restarted the server's hold, so
   the client renews that window once per outage. It sends the token only once
   the reconnect's `capabilities` still advertise `session_resume` and name
   the issuing server's `server_id` (when it had one); anything else is a
   refusal. A control connection that a redirect took to another host or
   port is refused before anything is sent on it. It closes an attempt it gives
   up on with a code other than 1000 (`relay_client_core` uses 4000): the server
   may already have handed the session to that connection, and a normal
   close would end it. A client torn down meanwhile releases the session
   through §1.1 step 0.

A session therefore survives a dropout when two things hold: the client takes
it over before its hold ends, and its media connections survived or are
replaced (§1.3). The hold
starts when the server notices the loss, up to 30 s into it, and lasts
`resume_grace_s`. The client's backoff (at most 5 s between attempts) and
the attempt itself come on top of the dropout, so a dropout as long as
`resume_grace_s` can still miss the hold. When the `session_resumed` flags
show a media connection gone, the client replaces it (§1.3) or, where it
cannot, ends that playback as a dropped downlink always has. TCP usually keeps
such connections through a dropout of minutes (Linux retries an unacknowledged
send for about 15 minutes by default), but a middlebox or a peer may reset them
sooner.

### 1.3 Replacing a lost media connection

A media connection can die while the session lives: a reset by a middlebox, or
a dropout that the control connection survived or was resumed after (§1.2).
Additive: no protocol version change.

1. The server advertises `capabilities.media_reattach: true`. It covers the
   sessions opened with `resume: true`. In every other case nothing changes:
   a second connection for a direction that has a live one is rejected, and a
   client that lost a media connection ends the playback.
2. The client opens new connections to `media_port` with the handshake of §3.1
   and the session's own tokens, which stay valid as long as the session. It
   replaces every media connection the session uses, not only the one that
   failed: for an `uplink` source both. The server may still hold the old
   connection, because a peer that vanished is noticed late: the new one then
   takes its place and the server closes the old one. A rejection (`0x01`)
   means that the session is gone, and the client ends the playback.
3. The interrupted epoch does not go on. Its Matroska stream cannot continue
   on another connection, and neither end knows what of it was lost on the
   way. Once every new connection is accepted the client sends a `seek` (§4)
   with the next `epoch` and the position to go on from, normally the one on
   screen. The server sends nothing on a replacement downlink before the first
   epoch newer than the one it was attached in, also when the client had sent
   other seeks before attaching it, and ignores what a replacement uplink brings
   of older ones. From there on this is an ordinary seek; an
   uplink client starts the new epoch after `seek_ready` as always.
4. With the control connection lost as well, the client resumes the session
   first: the `seek` needs a control connection. The order in which the
   connections were lost does not matter.
5. A connection can also be lost without either end being told: it stays open
   and brings nothing. A client whose player has run dry, and is not paused,
   treats it as lost after 15 s in which neither media, be it a part of a
   packet, nor `seek_progress` (§2) arrived. A session's first media may take longer, and is not announced by
   `seek_progress`: allow 60 s for it.
6. A session with video that it cannot deliver waits for its replacement as
   long as the client reports buffered video, and 90 s from then on. Then it is
   closed as a stalled downlink; every other session is after 30 s. A resumed
   control connection starts the 90 s again, and reports that stop can add up
   to 90 s, in which the server notices that the control connection is dead. A
   session with nothing left to deliver has no such limit and lives as long as
   its control connection. A client that cannot get a connection accepted should
   give up within 60 s of having a control connection, end the playback with an
   error and keep the position. A connection that is accepted, and lost again
   within 15 s, does not start the 60 s again unless it brought more than the
   first packet of its epoch, which can be the container's header alone. One that
   lasted longer does: the server may have had nothing to send during a pause.

Design invariants:
- **Video PTS is never rewritten.** Outer packet timestamps and pipeline video
  timestamps are integer ticks in the *source video stream's* `time_base`, end
  to end. A server-file downlink carries the source video PTS just as an uplink
  session carries the client's. Muxed auxiliary streams retain their own
  source timestamps/time bases and the Matroska muxer performs only the normal
  container rescale.
- **Epochs guard seeks.** Every media packet carries the epoch it was produced
  in; anything from an older epoch is discarded on arrival (§4).
- **Confirmed auxiliary mode is authoritative.** A client uses in-band
  audio/subtitles only after `session_opened.aux_tracks == "muxed"`; otherwise
  it retains the external original-media path. Request fields alone never
  authorize a client to omit that fallback.
- Transport is assumed ordered and reliable per connection (TCP now; QUIC
  streams later — nothing in the spec depends on TCP specifics).

## 1. Session lifecycle & state machine

One WebSocket connection = at most one session.

```
        hello/capabilities
IDLE ──────open_session────► OPEN ──play──► PLAYING ◄──play/pause──► PAUSED
                              │                │                        │
                              └────────────────┴──────teardown─────────┴──► CLOSED
                     (or WS disconnect ⇒ CLOSED, after the §1.2 hold for a session
                      opened with resume:true that is not resumed in time)
```

- `OPEN`: pipeline allocated, media connections may attach, pre-buffering may
  begin. `play` is valid once the downlink is attached and, for an `uplink`
  source, its uplink is attached. A `server_file` session has no uplink.
- `PLAYING` vs `PAUSED` gate downlink pacing only; the server may keep filling
  the client buffer up to the watermark in both states.
- Any fatal error ⇒ server sends `error{fatal:true}` and moves to CLOSED.
- WS disconnect at any point ⇒ server tears down the pipeline and closes media
  sockets, except for a session opened for a resume, which it holds for its
  grace period first (§1.2).

## 2. Control channel (JSON over WebSocket)

Every message: `{"type": "<name>", ...fields}`. Unknown fields must be
ignored. A server returns `error{code:"bad_message"}` for an unknown client
request type; a client ignores an unknown server event type so additive
notifications remain backward compatible.

The server sends a WebSocket ping once nothing has arrived on the connection
for 20 s, and closes it when no answer arrives within 10 more seconds, so a
peer that vanished without closing (a suspended laptop, a dropped network) is
noticed while idle rather than at the next request. `relay_client_core` does
the same from its end. Anything that arrives starts the 20 s again: during
playback a client's `buffer_report`s mostly keep the server from pinging, so a
client must not take missing pings for a dead connection. It sends its own.
No message type is involved and no protocol version change is required.

### client → server

| type | fields | notes |
|---|---|---|
| `hello` | `protocol_version:int`, `client_name:str`, `display:{w:int,h:int}` | first message; server replies `capabilities` |
| `open_session` | `source:"uplink" \| {type:"server_file",path:str}` plus `file:{name:str, duration_s:float?, chapters:[{start_s:float, end_s:float?, title:str?}]?}`, `video:{codec:str, extradata_b64:str?, width:int, height:int, time_base:[num,den], avg_rate:[num,den]?, sample_aspect_ratio:[num,den]?, color:{primaries:int, transfer:int, matrix:int, range:"limited"\|"full"?}?, bit_depth:int?, hdr:{...}?, dolby_vision:{...}?, hdr10plus:bool?}`, `model:str`, `quality_tier:str`, `display:{w:int,h:int}`, `fit_mode:str?`, `resize_algorithm:str?`, `aux_tracks:"external"\|"muxed"?`, `aux_attachments:"embedded"\|"cached"?`, `high_bit_depth:"hdr"\|"all"?`, `display_target:{transfer:"pq"\|"sdr", peak_nits:float?, sdr_white_nits:float?}?`, `buffer_target_ms:int?`, `resume:bool?` | `source` defaults to `"uplink"`; `video` is omitted for `server_file`; omitting `resize_algorithm` selects the server default. `file.chapters` carries the source container's chapter marks for uplink sessions (only the client can read them). `video.codec` names the FFmpeg decoder for the source, which the server opens by that name: `h264`, `hevc`, `vp8`, `vp9`, `mpeg2video`, `mpeg4`, `ffv1` or any other its FFmpeg has. AV1 is `av1` or `libdav1d`; both mean the same, and the server picks a software decoder for it (servers up to 1.3.0 decode AV1 only as `libdav1d`). A name it does not know fails the open with `pipeline_error`. `video.sample_aspect_ratio` is the source's pixel width over height, including any container override (e.g. Matroska display dimensions); send it for anamorphic sources. Absent, zero, non-integer or implausible (outside 1/10..10) values mean square pixels, as before this field existed. The server fits and crops by the displayed shape and delivers square pixels: a 720x576 16:15 source on a 1920x1080 display gives `downlink_width/height` 1440x1080. For `server_file` the server reads it from the file itself. When an uplink omits it, the server reads the aspect from the parameter sets in `extradata_b64` where it can (H.264 SPS VUI, HEVC), so a client need only send what its container declares; an explicit value always wins. Additive: no protocol version change. `aux_tracks` defaults to `"external"`; request `"muxed"` only for `server_file` after `capabilities.muxed_aux_tracks == true`. `aux_attachments` defaults to `"embedded"`; request `"cached"` only together with muxed tracks after `attachment_cache >= 1`. The server may still confirm a fallback mode. `high_bit_depth` (after `capabilities.high_bit_depth`) and the `video.color` / `bit_depth` / `hdr` / `dolby_vision` fields are §3.5's; `display_target` (after `capabilities.display_mapping`) and `video.hdr10plus` are §3.6's; `buffer_target_ms` (how much video the server keeps buffered at the client) is §5's; `resume` (after `capabilities.session_resume`) asks the server to hold the session through a lost control connection (§1.2); all additive |
| `play` | | |
| `pause` | | |
| `seek` | `target_pts:int`, `epoch:int`, `display_target:{...}?` | epoch = client's current epoch + 1; see §4. `display_target` (§3.6) applies from this epoch on; absent keeps the current one |
| `buffer_report` | `buffered_ms:int`, `playing_pts:int?`, `buffer_target_ms:int?` | send ~every 500 ms while media attached. `buffer_target_ms` replaces the session's buffer target from this report on (§5); absent keeps it |
| `resume_session` | `session_id:str`, `resume_token:str` | in place of `open_session` on a new connection after `hello`, for a session opened with `resume:true` (§1.2). Answered by `session_resumed`, or the non-fatal error `resume_failed` |
| `teardown` | | graceful close; `closed` is sent only after pipeline workers and native encoder/mux/inference owners have released their resources |

### server → client

| type | fields | notes |
|---|---|---|
| `capabilities` | `protocol_version:int`, `server_name:str`, `models:[{name, scale_factor?, multi:bool?, auto:bool?}]`, `quality_tiers:[str]`, `quality_options:[{id,label,codec,lossless,android_supported,p95_mbps}]`, `resize_algorithms:[str]`, `default_resize_algorithm:str`, `library:bool`, `library_sort:[str]`, `muxed_aux_tracks:bool`, `attachment_cache:int`, `high_bit_depth:bool?`, `display_mapping:bool?`, `session_resume:bool?`, `media_reattach:bool?`, `downloads:bool?`, `server_id:str?` | `models` lists both single `.onnx` models and server-side `.multi.json` presets (the latter carry `multi: true` and nominal combined `scale_factor`). Single models and `.multi.json` stages enforce manifest `max_height` (with 16:9-derived `max_width` so scope crops such as 3840x1600 are guarded too): stages above the ceiling are skipped automatically, and if no stage applies the session runs passthrough without spawning an inference worker. When the server has a valid Auto table (`<models-dir>/auto.json`), `models` begins with `{name:"Auto", auto:true}`: this entry alone has no `scale_factor` (and no `multi`), and it is listed first so clients that pick the first entry default to it. A session opened with `model:"Auto"` picks a model or preset (or passthrough) from the source's height range, then drops the 2x-and-larger stages its `display`/`fit_mode` output does not need (1x stages always run); if nothing remains it runs passthrough without an inference worker. `Auto` is then a reserved name like `passthrough`: an `Auto.onnx` or `Auto.multi.json` is not advertised. Without a valid table there is no `Auto` entry and `model:"Auto"` is `unknown_model`. `auto` is informational; additive, no protocol version change. `quality_tiers` remains the authoritative ID list; `quality_options` supplies presentation metadata. `library` means the library HTTP API is available. `muxed_aux_tracks` permits the opt-in mode. `attachment_cache >= 1` permits authenticated content-addressed attachment manifests; absent/zero means embedded attachments only. `high_bit_depth` permits `open_session.high_bit_depth` (§3.5). `display_mapping` permits `display_target` (§3.6). `session_resume` permits `open_session.resume` and `resume_session` (§1.2). `media_reattach` permits replacing the media connections of a session opened with `resume` (§1.3). `downloads` permits the upscaled downloads of §8. `server_id` is an opaque, non-secret identity for this server install, for keying per-server client state (history, watched flags, recents): 1-64 characters from `[A-Za-z0-9_-]`, stable across restarts, settings changes, address or port changes and upgrades. Clients must treat a missing value, or one outside that format, as absent and fall back to their own host:port. The server generates it once and keeps it in a `server-id` file in its per-user state directory (beside the instance lock; `UPSCALE_RELAY_LOCK_DIR` overrides it); deleting the file makes a new id, and a copied state directory shares its id. Additive: no protocol version change |
| `session_opened` | `session_id:str`, `media_port:int`, `uplink_token:str?`, `downlink_token:str`, `epoch:int(=0)`, `source:str`, `time_base:[num,den]`, `duration_s:float?`, `avg_rate:[num,den]?`, `chapters:[...]?`, `downlink_container:"matroska"`, `downlink_codec:str`, `downlink_extradata_b64:str?`, `downlink_width:int`, `downlink_height:int`, `fit_mode:str`, `resize_algorithm:str`, `aux_tracks:"external"\|"muxed"`, `aux_attachments:"embedded"\|"cached"`, `attachment_manifest:[{name,mimetype,size,sha256}]?`, `attachment_token:str?`, `source_has_audio:bool?`, `source_has_auxiliary:bool?`, `downlink_bit_depth:int?`, `downlink_color:{primaries,transfer,matrix,range}?`, `downlink_dolby_vision:bool?`, `source_bit_depth:int?`, `downlink_mapping:{...}?`, `buffer_target_ms:int?`, `model_skipped_by_bounds:bool?`, `resume_token:str?`, `resume_grace_s:float?` | Effective choices are authoritative. The `downlink_*` colour fields and `source_bit_depth` are §3.5's, `downlink_mapping` §3.6's; absent means an 8-bit downlink from a server that predates them. `buffer_target_ms` is the client buffer the server keeps topped off (§5); absent means 10 000. `model_skipped_by_bounds` is true when manifest `max_height`/`max_width` skipped every stage and the session ran passthrough; absent or false otherwise (for `Auto`, false when its range is passthrough or the display trim removed every stage). `resume_token` and `resume_grace_s` come together, and only when `open_session` asked for `resume` (§1.2); absent, the session ends with its control connection. A client omits its external original-media source after muxed confirmation or confirmed absence of source audio/subtitle tracks. `cached` means attachment bodies are omitted from every epoch and both manifest and token are required; `embedded` means any accepted attachments remain in each Matroska header. Absent auxiliary mode fields mean `external` and `embedded` |
| `state` | `state:"open"\|"playing"\|"paused"\|"closed"` | emitted on every transition |
| `session_progress` | `stage:str`, `message:str`, `elapsed_s:float` | ticked ~every 2 s while a slow `open_session` is being processed (today: `stage:"pipeline_init"`, e.g. a first-use TensorRT engine build, which can run for minutes). Clients must treat it as a keepalive for the pending open — refresh the open_session timeout on every tick — and should surface `message` as a loading indicator. Quick opens send none |
| `seek_ready` | `epoch:int`, `downlink_color:{...}?`, `downlink_mapping:{...}?` | server has flushed; an uplink client may start sending the new epoch. A server-file source is restarted by the server. **Not a readiness signal for media** — it is dispatched within milliseconds, before any frame of the new epoch exists (§4) |
| `seek_progress` | `epoch:int`, `target_pts:int`, `keyframe_pts:int?`, `frames_discarded:int`, `elapsed_s:float` | ticked ~every 500 ms while a seek has produced no downlink bytes yet, starting ~750 ms after the `seek`. Purely informational: the client renders it as seek progress so a long discard window (§4 step 4) is distinguishable from a wedged pipeline. `keyframe_pts` is null until the server's demuxer reports where the seek landed. A seek that produces media promptly sends none, and the server stops ticking after 60 s without downlink bytes or advancing subtitle-index progress. Additive and safe to ignore — clients that do not know the type must skip it, so it carries no protocol-version change |
| `stats` | `pipeline_fps:float`, `queue_depths:{...}`, `buffered_ahead_ms:int` | periodic, informational |
| `error` | `code:str`, `message:str`, `fatal:bool` | non-fatal errors leave the session usable |
| `session_resumed` | `session_id:str`, `state:str`, `epoch:int`, `uplink_attached:bool`, `downlink_attached:bool`, `buffer_target_ms:int?`, `downlink_color:{...}?`, `downlink_mapping:{...}?` | answers `resume_session`: the session is on this connection now, and this is what was missed while it was held (§1.2) |
| `closed` | | resource-release barrier acknowledging successful teardown; no acknowledgement is sent if a native owner times out |

For `server_file`, the optional `source_has_audio` and `source_has_auxiliary`
booleans describe the original file, independently of the negotiated auxiliary
mode. `source_has_auxiliary` covers audio or subtitle tracks. In external mode,
a confirmed `false` omits the original-media attachment; otherwise a confirmed
`source_has_audio:false` selects one delayed `sub-add` instead of `audio-add`.
Absent source metadata preserves the older external `audio-add` behavior.
Uplink clients use their own cached source metadata.

`fit_mode` (default `"fit"`) chooses how the output frame relates to `display`.
`"fit"` preserves the full image and returns the largest same-aspect frame that
fits inside `display` (the player letterboxes it). `"cover"` center-crops the
post-ONNX image to the display aspect ratio on the server, then returns an
aligned display-sized frame. Off-screen pixels are therefore neither encoded
nor sent to the client. Unknown values produce a non-fatal `bad_message` error.

`resize_algorithm` controls the server's final post-ONNX scale. Servers
advertise their supported names and configured default. The current algorithms
are `fast-bilinear`, `bilinear`, `bicubic`, `area`, `bicublin`, `gaussian`,
`sinc`, `lanczos`, and `spline`;
`lanczos` is the default unless `relay-server --resize-algorithm` changes it.
The selected algorithm applies to both fit and cover, and is echoed in
`session_opened`. Unknown names produce `unknown_resize_algorithm`.

The current quality IDs are `lossless-hevc`, `hevc-qp2`, `hevc-qp4`,
`hevc-qp6`, `hevc-qp10`, `hevc-qp14`, `hevc-qp18`, `hevc-qp26`, and
`lossless-ffv1`. Servers may advertise additional IDs. Clients should display
`quality_options[].label` for each supported choice. Android filters on
`android_supported` and therefore omits FFV1. Up to 1.6.0 it also hides IDs
it does not know, `hevc-qp26` among them.

Error codes (initial set): `bad_message`, `unsupported_version`,
`unknown_model`, `unknown_tier`, `unknown_resize_algorithm`, `decode_error`,
`pipeline_error`, `media_timeout`, `server_restart_required`, `resume_failed`
(§1.2), `pairing_required` (§7.1), `internal`.

## 3. Media framing (uplink and downlink)

### 3.1 Connection handshake

After TCP connect, the peer sends exactly 41 bytes:

```
magic     6 bytes   "UPRLY1"
direction 1 byte    0x01 = uplink, 0x02 = downlink
token     34 bytes  ASCII hex token from session_opened
```

Tokens are 17-byte random values hex-encoded (34 ASCII chars). The server
validates the token, associates the socket with the session, and replies with
1 byte: `0x00` OK, `0x01` reject (then closes). On the downlink connection the
*server* starts sending frames after the OK byte; the client only reads. A
direction has one connection at a time; replacing a lost one is §1.3.

### 3.2 Packet format

All integers little-endian. An uplink packet contains one encoded video access
unit. A downlink packet contains one opaque chunk of the epoch's Matroska byte
stream and can therefore include header, video, audio, subtitle, attachment,
cluster, cue, or trailer bytes.

```
offset size  field
0      4     payload_len (uint32)
4      1     flags: bit0 keyframe, bit1 discontinuity, bit2 end_of_stream
5      4     epoch (uint32)
9      8     pts (int64, ticks in source stream time_base; INT64_MIN = none)
17     8     dts (int64, INT64_MIN = none)
25     n     payload (uplink access unit or downlink Matroska bytes)
```

- `discontinuity` is set on the first packet after a seek (new epoch). On
  uplink it resets the server decoder; on downlink it begins a fresh container
  and the client replaces its demuxer/player input.
- `end_of_stream`: payload_len = 0; uplink: file fully sent; downlink: pipeline
  fully drained after its source iterator(s) end (never during a seek flush).
- A payload is limited to 64 MiB. Senders enforce the limit and receivers
  reject an oversized length immediately after reading the header, before
  allocating or reading its body. File size is independent of packet size.
- Uplink payloads are in the source codec's storage format (e.g. length-
  prefixed AVCC for H.264, as extracted; codec-specific detail is carried by
  `open_session.video.codec` + `extradata_b64`).
- Downlink payloads are chunks of a **self-describing container byte stream**
  (v1: streaming Matroska, announced as `downlink_container:"matroska"` in
  `session_opened`, alongside informational `downlink_codec` and
  `downlink_width/height`). The container carries the original PTS, so any
  demuxer-based player consumes it directly; the packet-header `pts` field
  identifies the video frame that triggered that chunk's flush (buffer
  accounting only, and `INT64_MIN` for header/trailer-only flushes).
  The video stream always carries explicit colour tags (matrix, range,
  primaries, transfer): the source's own, with any it leaves unspecified
  resolved as mpv resolves them for the source's size, so a player shows
  the upscaled picture in the colours of the original.
  A negotiated server-file session may also contain stream-copied original
  audio/subtitle tracks. Attachments are either embedded in every epoch or,
  when explicitly negotiated as cached, omitted and supplied through the
  authenticated manifest endpoint. A server may confirm `external` when a
  file cannot be remuxed efficiently.
  The outer framing is unchanged. Each
  epoch is its own complete container stream: the first chunk after session
  start or a seek carries the `discontinuity` flag and begins with a fresh
  container header — the receiver reopens its demuxer there. Chunk boundaries
  otherwise carry no meaning.

### 3.3 Negotiated auxiliary-track behavior

The negotiation matrix is:

| Source / confirmation | Client media behavior |
|---|---|
| `uplink` | Relay downlink plus the client-local original as external audio/subtitles |
| `server_file`, `aux_tracks:"external"` (including absent field) | Relay downlink plus `GET /media/<path>` as one external original-media source |
| `server_file`, `aux_tracks:"muxed"` | Relay downlink alone; audio/subtitles are stream-copied into every epoch |

For a confirmed muxed session, clients must not also attach `/media`: one
`audio-add` exposes all tracks from that external file, so doing both creates
duplicate tracks, duplicate source reads, and a second seek lifecycle. Each
epoch is a fresh Matroska file. Clients must re-enumerate its tracks after
reload and reapply the user's explicit audio/subtitle choice (including
subtitles off); track IDs are not a cross-protocol identity.

`aux_attachments:"embedded"` needs no separate client transfer. With
`aux_attachments:"cached"`, clients must materialize and register the verified
font view before loading the first epoch. Seeks within that session reuse the
same view and perform no attachment HTTP reads. A later session or another
file reuses objects by SHA-256, subject to bounded eviction. If a requested
mode is not confirmed, follow the confirmed fallback; never infer that
attachments were omitted merely because `cached` was requested.

The server's auxiliary input is a second demuxer. It seeks against the source
video stream's keyframe cues while emitting only audio/subtitle packets;
Matroska audio streams are commonly not indexed, and using audio as the seek
anchor can force a long linear scan. Original auxiliary PTS and codec packets
are preserved. A small audio preroll and subtitle events overlapping the seek
target may precede the first video PTS; the player performs normal timestamp
synchronization.

The current server preserves overlapping ASS/SSA, SubRip, WebVTT, and plain-text
subtitle events with a temporary per-session packet index. Normal demux fills
it progressively; an unseen forward seek scans at most 10 s of source before
the target (never the whole unplayed prefix, which made far seeks in long files
read nearly the entire file) without decoding video, and reports `seek_progress.stage:"subtitle_index"`,
`message`, and `subtitle_indexed_s` while doing so. Repeated/backward seeks reuse
the index and retain the video-keyframe seek anchor. The index has a 256 MiB
disk limit and a 2 MiB SQLite page cache, is removed at session teardown, and
reports an explicit session error if exhausted. Stateful bitmap subtitles
(such as PGS/VobSub) currently confirm `aux_tracks:"external"` so their full
display/clear state survives seeks; clients must honor that confirmation.

### 3.4 Cached attachment objects

For a session confirming `aux_attachments:"cached"`, the client fetches each
missing manifest object with:

```text
GET /attachments/<lowercase-sha256>
Authorization: Bearer <attachment_token>
```

The server accepts only hashes declared by that active session, never accepts
a client-selected source path, and expires the token at teardown. Clients must
enforce object/session size bounds, verify the declared SHA-256 before an
atomic cache publish, and discard partial or mismatched downloads. The current
cache-capable server confirms this mode only when every attachment is a
recognized font type that a client can register with libass; otherwise it
embeds attachments or falls back to external auxiliary media.

`name` is a sanitized basename for a per-session font view, `mimetype` is
informational, `size` is the exact response size, and `sha256` is 64 lowercase
hexadecimal characters. Duplicate hashes describe one object. The current
client/server safety limits are 64 MiB per object and 256 MiB per manifest;
clients should also bound their persistent object store (the desktop default
is 512 MiB). Responses use `Cache-Control: private, max-age=31536000,
immutable`, but the content hash—not HTTP freshness—is the integrity check.
Bearer tokens and source paths must not be written to ordinary logs.

### 3.5 Deep colour and HDR

A server advertising `capabilities.high_bit_depth: true` accepts
`open_session.high_bit_depth`:

| Request | Downlink |
|---|---|
| absent | 8-bit 4:2:0, as every server before this field. HDR sources keep their PQ/HLG and BT.2020 tags but lose precision and all HDR metadata |
| `"hdr"` | 10-bit 4:2:0 (HEVC Main 10, or 10-bit FFV1) for sources whose transfer is PQ (16) or HLG (18); 8-bit for the rest |
| `"all"` | as `"hdr"`, and 10-bit for every other source too, whatever its own depth: an 8-bit source is widened, so the model's output keeps its in-between levels |

A server with no 10-bit encoder for the requested tier streams 8 bits, as if
nothing had been asked; `downlink_bit_depth` says which. A server from before
`"all"` covered every source widens only sources deeper than 8 bits, and
streams 8-bit ones at 8 bits; `downlink_bit_depth` says so too.

A 10-bit HEVC downlink of an HDR source also carries, in its bitstream,
what the source's had:

- the mastering display colour volume and content light level SEI on every
  keyframe, as the source frame encoded there has them: from the source
  bitstream, else from the source container (`video.hdr`);
- the source frame's HDR10+ messages (ITU-T T.35 SEI) on that frame;
- the Dolby Vision RPU NAL unit (type 62, last in the access unit) on its frame,
  when the source is Dolby Vision profile 8 (`video.dolby_vision.profile == 8`),
  whatever its base layer: HDR10 (8.1), HLG (8.4) or SDR (8.2, which is 10-bit
  only under `"all"`). `session_opened.downlink_dolby_vision` says so. Other
  profiles' RPUs are dropped: profile 7's composes an enhancement layer the
  relay does not carry, and profile 5 has no displayable base layer without it
  (its colours are wrong with or without this field). There is no `dvcC`
  configuration record in the Matroska header.

Static and dynamic metadata are copied from the source frame with the same
PTS, dynamic metadata byte for byte from its access unit. The FFV1 tier
carries colour tags only.

The decision is made at `open_session`, so the server needs the source's
colour and depth before any frame decodes. For `server_file` it reads them
from the file. An uplink client should send, from its own demuxer:

- `video.color`: ITU-T H.273 code points (FFmpeg's enum values) as the
  container declares them, `2` for unspecified, and `range` only when known.
  The depth is decided from these. The downlink is tagged with the first
  decoded frame's tags where the bitstream specifies them, as it always was
  (FFmpeg applies an alternative transfer SEI, such as HLG broadcast over
  BT.2020-10 signalling, only to frames), and with these where it does not,
  so container-only tags are honoured.
- `video.bit_depth`: bits per sample of the decoded format.
- `video.hdr`: container-level static metadata,
  `{mastering_display:{primaries:[[x,y] red, green, blue], white_point:[x,y], max_luminance, min_luminance}, content_light_level:{max_cll, max_fall}}`,
  chromaticities in 0.00002 units, luminance in 0.0001 cd/m², light levels in cd/m²
  (the SEI's units).
- `video.dolby_vision`: `{profile, level, bl_signal_compatibility_id}` from the
  Dolby Vision configuration record.

When an HEVC uplink omits `color` or `bit_depth`, the server reads them from
the parameter sets in `extradata_b64`. Otherwise unknown means 8-bit.

`session_opened` reports the outcome: `downlink_bit_depth` (8 or 10),
`downlink_color` (the resolved tags the downlink is encoded with, `range` by
name; for an uplink, as resolved from `video.color` before its first frame,
and null when that is unknown too),
`downlink_dolby_vision`,
and `source_bit_depth`. `GET /status` `sessions[].pipeline` adds `bit_depth`,
`color`, and `hdr_metadata` (null for SDR): the static metadata written and the
counts of frames given an RPU or HDR10+. These `/status` fields are
diagnostics, not part of the §1.1 contract.

### 3.6 Display-mapped HDR (dynamic metadata)

Dolby Vision and HDR10+ describe each scene for the display that shows it.
Clients whose renderer uses static HDR10 metadata only (the desktop player:
libmpv's render API runs mpv's `gpu` renderer) cannot apply them, so a server
advertising `capabilities.display_mapping: true` applies them for the
client's display instead, where it can.

The client describes the display it presents on in `open_session` (with
`high_bit_depth`), and again in any `seek` after it changes:

```
display_target: {transfer: "pq" | "sdr", peak_nits: float?, sdr_white_nits: float?}
```

- `"pq"`: the client shows PQ, BT.2020, as HDR, up to `peak_nits` (the
  display's peak), with SDR white at `sdr_white_nits` (203 when absent).
- `"sdr"`: the client shows SDR. `sdr_white_nits` is the display's white
  level, when known.

The sources a server maps carry dynamic metadata a client cannot use: a
Dolby Vision RPU (profiles 5, 7 and 8; profile 7's enhancement layer stays
dropped) or HDR10+ messages. What it applies depends on the target:

| `transfer` | sources mapped | downlink |
|---|---|---|
| `"sdr"` | Dolby Vision whose base layer is HDR (7, 8.1, 8.4) or not displayable (5); HDR10+ | SDR, BT.709 primaries and transfer, tone-mapped by the dynamic metadata (SMPTE ST 2094-10 for Dolby Vision, which wins when a source has both, ST 2094-40 for HDR10+); 10-bit under `high_bit_depth`. No RPU or HDR10+ messages: they are applied |
| `"pq"` | Dolby Vision profile 5 | 10-bit PQ, BT.2020: the RPU's reshaping applied at the source's own brightness. It is not fitted to `peak_nits`; the client's renderer fits it to the display, as it does HDR10. Static metadata as §3.5 writes it (the source's, when it has any) |

Every other source and target pair streams as §3.5 says: HDR10, HLG and SDR
sources whatever the target, and Dolby Vision 7 and 8 and HDR10+ sources
for a `"pq"` target, whose HDR10 or HLG base layer the client's renderer fits
to the display itself (a profile 8 RPU and HDR10+ messages still ride along
for renderers that use them). A request without `display_target`, or to a
server without the capability, is §3.5's.

The server decides at `open_session` whether a session is mapped, for any
target: a mapped epoch decodes through a different stage. Dolby Vision is
known from `video.dolby_vision`. HDR10+ messages ride in the frames, so an
uplink says whether its first keyframe carries one in `video.hdr10plus`
(`relay_media.hdr.has_hdr10plus` reads it from the packet). An uplink
that omits it is mapped for Dolby Vision only; its HDR10+ streams as §3.5
says. For `server_file` the server reads both itself.

A server advertises `display_mapping` only when it can map: it needs a
tone mapper that applies Dolby Vision RPUs and HDR10+ (FFmpeg with
libplacebo on Vulkan), and checks for it at start-up.

`session_opened.downlink_mapping` is null on a session the server never
maps: no `display_target`, or a source it maps for no target. On a session
it maps for some target it is set on every epoch, and says what that epoch
applied:

```
downlink_mapping: {transfer: "pq" | "sdr", peak_nits: float?, sdr_white_nits: float?,
                   applied: ["dolby_vision" | "hdr10plus", ...]}
```

- `transfer`: the `display_target.transfer` the epoch was made for.
- `peak_nits`, `sdr_white_nits`: the luminances the stream was fitted to,
  null when it was not fitted to the client's (both are null for now).
- `applied`: the dynamic metadata applied. Empty means that this epoch streams
  as §3.5 says for that target: a profile 8.1 source for a `"pq"` target.

`downlink_color` describes the epoch's stream (BT.709 for a mapped `"sdr"`
one), so a client that knows nothing of §3.6 still tags and plays it
correctly.

A `seek` whose `display_target` has another `transfer` remaps from that epoch
on: the client changed screens, its display switched between SDR and HDR,
or it is about to show the video fullscreen where the compositor switches to
HDR. Its `seek_ready` repeats `downlink_color` and `downlink_mapping` for the
new epoch, which is a fresh Matroska file (§4) and may change between PQ and
SDR, mapped and not. A `seek` without `display_target`, or one with the same
`transfer`, keeps the mapping. `seek_ready` carries the two fields only on a
mapped session. The first frame of a mapped epoch comes ~0.5 s later than an
unmapped seek's: the mapping stage starts again with each epoch.

## 4. Seek protocol (epochs)

Epoch is a uint32 starting at 0 per session, incremented only by seeks.

1. Client decides to seek to `T` (ticks). It sets `E' = E + 1`, immediately
   stops consuming downlink data, and sends `seek{target_pts:T, epoch:E'}`.
2. Server: aborts in-flight work, flushes decoder/inference/encoder queues,
   discards any uplink packet with `epoch < E'` (already-buffered or still
   arriving), then replies `seek_ready{epoch:E'}`.
3. For an `uplink` source, the client restarts its demux/uplink from the
   nearest keyframe at or before `T`, first packet flagged `discontinuity`, all
   packets stamped `E'`. For `server_file`, the server restarts both its video
   and (when muxed) auxiliary iterators; the client starts no uplink.
4. Server decodes and discards video frames with `pts < T`, then resumes inference/
   encode/downlink; downlink packets are stamped `E'`, first one flagged
   `discontinuity` + `keyframe`. This discard window is serial dead time and
   dominates post-seek latency — measured at ~3.6 s for a 250-frame 1080p GOP
   (see [SEEK_LATENCY_PLAN.md](SEEK_LATENCY_PLAN.md)) — so the server sends
   `seek_progress` while it runs.
5. Client discards any downlink packet with `epoch < E'`, retires the old
   localhost stream, and opens the new epoch as a fresh Matroska file. It does
   not pass `start=`: absolute Matroska PTS place the epoch. A muxed session
   gets its new audio/subtitle tracks from that file; an external session
   reattaches its one original-media demuxer after playback restart.

A server started with `--seek-discard-max-s S` trades step 4 away when the
keyframe lands more than `S` seconds before `T`: it emits from the keyframe
instead, so the first downlink packet carries `pts < T`. Absolute PTS stay
authoritative, so the client's position readout remains correct — playback
simply starts earlier than requested. Clients must therefore not assume the
first packet of a new epoch has `pts >= T`. The default is off (frame-accurate).

Coalescing: a `seek` arriving while a previous seek is being processed simply
supersedes it — the server flushes again (cheap; queues are already empty),
adopts the newest epoch, and replies `seek_ready` once with that epoch. The
client must treat any `seek_ready{epoch}` older than its current epoch as
stale and keep waiting.

Rules that make this airtight:
- Receivers drop stale-epoch packets *before* any other processing.
- The uplink must never interleave epochs: after sending `seek`, the client
  stops sending old-epoch packets immediately (in-flight ones are fine — the
  server drops them).
- `buffer_report.playing_pts` is meaningless across epochs; the server ignores
  reports whose implied epoch predates the current one (clients should simply
  suppress reports between `seek` and first new-epoch downlink data).

## 5. Backpressure / pacing

- The client reports `buffered_ms` (downlink data decoded-or-queued ahead of
  the presentation clock) every ~500 ms.
- Server pacing: run the pipeline freely while the *estimated* client buffer
  is below `HIGH_WATERMARK`; pause inference when above; resume below
  `RESUME_WATERMARK` (500 ms less). The narrow band keeps the client buffer
  topped off near the watermark — the server must not let it drain
  substantially before resuming.
- `HIGH_WATERMARK` is the session's buffer target: `open_session.buffer_target_ms`,
  or 10 000 when the client sends none, replaced by any
  `buffer_report.buffer_target_ms`. The server raises values below 2 000 to
  2 000 (below that it would pause and resume on every report) and has no
  maximum: the client holds the buffer, so it sizes the target for its
  memory, and the server's own memory does not grow with it. The server
  confirms the opening value in `session_opened.buffer_target_ms` and reports
  the current one in `/status` (`pipeline.buffer_target_ms`). A server that
  predates the field keeps 10 000, confirms nothing and ignores updates.
- The desktop client sizes it to its player's cache (the "Cache size"
  setting): it opens with the cache's length at the quality's nominal
  bitrate, then sends the cache size over the bitrate of what its player
  holds once that is a second or more, or the whole cache (a stream fast
  enough to fill it in under a second). Lower-bitrate video is buffered
  further ahead in the same memory.
- The estimate is the last reported `buffered_ms` decayed by wall time while
  PLAYING (the client consumes in real time). Pacing must never act on a raw
  stale report: if reports stall (busy client, saturated link, dead reporter),
  a frozen high value would wedge the pause while the real buffer drains to
  zero. If reports stop entirely the estimate floors out and the pipeline
  free-runs; transport backpressure (bounded downlink queue) caps production.
- The server must never silently stall: if the pipeline cannot sustain
  real-time and the client buffer empties, the client sees it as `buffered_ms`
  → 0 and handles rebuffering UX; the server additionally emits
  `stats.pipeline_fps` so clients can warn early.

## 6. Versioning

`protocol_version` is an integer (current: 1). Server rejects mismatched
majors with `error{code:"unsupported_version", fatal:true}`. Additive fields
are allowed without a version bump (receivers ignore unknown fields).

## 7. Security status

By default every device that can reach the server can use it: browse the shared
folders, stream files and open sessions. The server is meant for a trusted LAN.
Two options limit that: `relay-server --listen ADDRESS` opens both ports only at
the named addresses, and `--require-pairing` lets in paired devices only (§7.1).

**There is no TLS.** Everything travels in the clear, the pairing code and the
credential included. Pairing keeps out devices that were never let in. It does
not protect against someone who can listen on the network: they can read a
credential and use it.

The random media tokens authenticate TCP attachments to an already-open
session; the short-lived attachment bearer token authorizes only hashes in one
active manifest. The resume token lets a new control connection take one
session over (§1.2). None of them says who the client is, and all are handed out
only over a control connection.

### 7.1 Pairing

Without `--require-pairing` none of this applies: there is no `/pair`, and a
credential that a client sends is ignored.

**The credential.** A paired device has one credential, an opaque string of
visible ASCII characters. It sends it with every HTTP request to the control
port, the WebSocket upgrade of `/control` included:

```
Authorization: Bearer <credential>
```

`GET /attachments/<sha256>` is the exception and keeps its session's own bearer
token (§3.4). The media port needs nothing new, since its tokens come from
`session_opened`. A client keeps the credential private, never logs it or puts it
in a URL, and sends it only to the host and port where it was paired.

**Without a valid one:**

| Request | Answer |
|---|---|
| `/control` | the upgrade succeeds, and the first message is answered with `error{code:"pairing_required", fatal:true}`; the server then closes the connection. A client from before pairing shows its `message` like any fatal error |
| anything else, `GET /status` included | HTTP 401 with `{"error":"pairing_required","message":str}` |

**Pairing.** The owner has the server show a code (`relay-server --pair`), and
the user enters it in the client, which sends:

```
POST /pair
{"code": "123456", "device_name": "Living room tablet"}
```

| Answer | Meaning |
|---|---|
| 200 `{"device_id":str, "credential":str}` | paired. The credential is given only this once |
| 403 `{"error":"pairing_failed","message":str}` | the code is wrong, expired, used or withdrawn, or none is open. The answer does not say which |
| 400 `{"error":"bad_request","message":str}` | not a request as above |
| 404 | the server does not use pairing, or is older than it |

A code is six digits; anything else in `code`, such as a space, is ignored. It
pairs one device, is valid for 10 minutes, and is withdrawn after 5 wrong
answers. `device_name` is what the owner sees in the list of devices; the server
cuts it to 64 characters.

**Revoking.** `relay-server --revoke ID` takes effect at once: HTTP requests get
the 401, and a control connection gets `pairing_required` on its next message, or
within 5 seconds without one, which ends its session. A client that gets
`pairing_required` although it sent a credential offers to pair again.

**What the server stores:** a salted hash of each credential and of the open
code, in files that only its user can read. Neither appears in a log.

## 8. Upscaled downloads

With `capabilities.downloads: true` the server renders a library video into a
file, and the client fetches that file over HTTP on the control port while it is
still being rendered. No session, WebSocket or media connection is involved, so
the client may sleep, close or lose its network meanwhile. Pairing applies as to
every route (§7.1).

The result is a finished, indexed Matroska file: the upscaled video with the
source's PTS (all moved to start at zero for a source that starts later), the audio
and subtitle tracks, all fonts, the chapters and the title. Keyframes are at most
about 4 s apart at the source's average frame rate.

| Request | Answer |
|---|---|
| `POST /downloads` | 201 and a new job, or 200 and the job this `request_id` already has |
| `GET /downloads/{id}` | 200 and the job; 404 `unknown_download` |
| `GET /downloads/{id}/file` | the bytes that exist now, see below |
| `DELETE /downloads/{id}` | 204, also for an unknown id. Ends the render and deletes the file |

An error has the body `{"error": code, "message": str}`. Clients decide by the HTTP
status and show the `message`.

**Asking for one.** The body of the POST is a JSON object: `path`, relative to the
library, and these `open_session` fields with the meaning, checks and defaults
they have there: `model`, `quality_tier`, `display`, `fit_mode?`,
`resize_algorithm?`, `high_bit_depth?`, `display_target?`. A stream is mapped anew
when the client's display changes and a file is not, so `display_target` names
what the screen can show at its best.

`request_id?` is 32 hex characters that the client chose for this download. While
the server has a job with that `request_id`, in any state, it answers with that
job and starts nothing. A repeat that arrives while the first POST is still being
checked waits for that check and gets the same outcome. A client saves the id
before it posts, sends it again when it did not get the answer, and takes a new
one after `unknown_download` or `failed`.

| Status | `error` | |
|---|---|---|
| 400 | `bad_message`, `unknown_model`, `unknown_tier`, `unknown_resize_algorithm` | final |
| 404 | `not_found`: `path` is not a playable library file | final |
| 429 | `too_many_downloads`: the server holds 200 jobs | repeat later, with the same `request_id` |
| 503 | `server_restart_required` (§1.1); `downloads_unavailable`: the server cannot use its folder or read the library now, or is shutting down | repeat later, with the same `request_id` |

**The job:**

```
{ "id": str,                  // 32 hex characters, not guessable
  "path": str,
  "file_name": str,           // "<source stem>.mkv", a suggestion
  "state": "queued" | "rendering" | "ready" | "failed",
  "progress": float | null,   // 0..1, of the render
  "fps": float | null, "eta_s": float | null,
  "message": str | null,      // to show in any state: engine build, a wait, a track left out
  "available": int,           // bytes that can be fetched now; only grows
  "size": int | null,         // of the whole file, once ready
  "head_size": int | null,    // once ready: this many first bytes were rewritten
  "duration_s": float | null, "width": int | null, "height": int | null,
  "bit_depth": int | null, "color": {primaries,transfer,matrix,range} | null,
  "model": str, "quality_tier": str,
  "error": str | null }       // why it failed, to show
```

`available` falls back to 0 only when a job fails. Clients poll about every 2 s
while a job is queued or rendering, and ignore unknown fields. Whoever knows an id
can fetch and delete its file, so it belongs in no log.

**Fetching the file.** With `Range: bytes=N-` or `bytes=N-M` the answer is 206 with
what exists of the range at that moment. `Content-Range` ends in `/*` until the job
is ready and in the size from then on. The answer is 416 `range_not_satisfiable`
when nothing exists at N yet, and for `bytes=-N` before the job is ready; it is 400
for a malformed range. Without `Range` it is 200 with the whole file once the job is
ready, and 409 `not_ready` before. There is no `ETag`: an id names one file for
good. The server cuts the connection when it drops the job during a transfer, so a
short body means: poll again.

The muxer appends while it renders, and at the end goes back to complete the
header (duration, index position). So a client:

1. after each poll, appends bytes `have`..`available - 1`;
2. once the job is `ready` and it has `size` bytes, fetches `0`..`head_size - 1`
   again and writes them over the old ones;
3. checks the size, gives the file its name, and only then sends the DELETE.

An interrupted transfer goes on at the length of the partial file, as long as the
server still knows the job. After `failed` or a 404 the partial file is worthless:
the bytes of another job never continue it.

**On the server** one download renders at a time, in the order they were posted,
beside playback and without yielding to it. A finished file that nobody asks for
is deleted after 48 h. Jobs and files do not survive a restart of the server: a
client that gets a 404 for a job it still wants posts it again. A native close that
fails sets `restart_required`, as for a session; jobs that wait then stay `queued`.
