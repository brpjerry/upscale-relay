# Auto preset — design

Date: 2026-12-12. Status: approved by owner 2026-12-12; amended by
`2026-12-12-preset-manager-design.md` (Auto's GUI moves into the "Presets &
Auto" window; table entries are called **ranges**; `upscale-cli auto`
commands manage the table).

## Intent

The server owner curates which model chain suits which source resolution, so
clients do not have to pick a different preset per file. "Auto" is a virtual
model the server advertises. It picks a chain from the **source resolution**,
then trims that chain to what the **client's screen** needs. Configuration
lives only on the server (the tray GUI and a config file); clients just select
"Auto".

## Goals

- One server-defined table: source height ranges → an existing model or
  `.multi.json` preset (or passthrough).
- Per session, drop 2x (and larger) stages the client's screen does not need;
  always keep 1x restoration stages.
- Editable in the tray's "Presets & Auto" window and with `upscale-cli auto`
  (see the preset-manager design), stored in a file the headless server
  (systemd unit) reads.
- No client code changes. Desktop and Android see one more entry, "Auto",
  listed first, and show it as just "Auto". Both clients therefore default new
  users (and users whose saved model disappeared) to Auto.

## Non-goals

- Client-side configuration of Auto, or client UI showing which chain Auto
  picked (the owner chose "just say Auto").
- Android implementation. The only Android deliverable is a handoff doc in
  the sibling repo (`upscale-relay-android`) describing the new entry.
- Changing how existing presets or single models behave. Screen-based trimming
  applies **only** under Auto.
- Re-choosing the chain mid-session. `display` is fixed for a session
  (PROTOCOL §3.6 lets only `display_target` change at a seek).
- Hot reload of the config. Like models and presets, it is read at server
  start; the tray already restarts the server on Apply.
- Building chains inside the Auto config (ranges point at existing presets).

## Anti-goals

- Auto silently running passthrough because a range's preset is missing or
  broken. A broken config hides Auto entirely and logs why.
- Any change to protocol version or required client behaviour.

## Reference behaviour (owner's scenarios — these are acceptance tests)

Config: `ABC` (A,B,C all 2x) for `<480p`; `DE` (2x,2x) for 480p–720p; `FH`
(F 2x, H 1x) for 1080p–1440p; passthrough above.

| Client screen | Source | Auto runs |
|---|---|---|
| 1280x720  | 640x360   | A |
| 1920x1080 | 640x360   | A+B |
| 3840x2160 | 640x360   | A+B+C |
| 1280x720  | 1280x720  | passthrough |
| 1280x720  | 1920x1080 | H |
| 2560x1440 | 1920x1080 | F+H |
| 2560x1440 | 2560x1440 | H |

## Approaches considered

1. **Resolve Auto into a concrete stage list at session open (chosen).** The
   server looks up the range, loads its `ModelSpec`, applies the existing
   `max_height` filtering plus the new screen-based trim, and hands the
   pipeline the resulting stages. Worker, passthrough path and `/status` stay
   as they are.
2. Write a synthetic `.multi.json` per session. Same outcome, but temp files to
   manage and a harder trail to debug. Rejected.
3. Make screen-based trimming a general option for all presets. Changes what
   existing presets do (e.g. `SD_Anime_Clean_Grain` on a 1080p screen would
   drop stage 2). The owner asked for this under Auto only. Rejected.

Range target: the owner chose **(a) each range references one existing model or
preset by name** over (b) per-range `.onnx` chains built in the GUI.

## Decided design

### Config file

`<models-dir>/auto.json` (sits beside the presets; the tray and the unit share
`~/.local/share/upscale-relay/models` on Linux). Absent file → no Auto entry,
no warning.

```json
{
  "ranges": [
    {"max_height": 479,  "model": "SD_ABC"},
    {"max_height": 720,  "model": "HD_DE"},
    {"max_height": 1440, "model": "FH"},
    {"max_height": null, "model": "passthrough"}
  ]
}
```

- `model` is a name exactly as it appears in `capabilities.models` (an `.onnx`
  stem or a preset's `multi_model_name`), or `"passthrough"`. Not `"Auto"`.
- `max_height` is an inclusive upper bound in lines. Rows are in strictly
  ascending order. The last range must have `max_height: null` ("everything
  above"); only the last range may.
- The file is written by the tray, not meant for hand editing. Two failure
  classes, and only two:
  - **Missing model** (the case that matters: a referenced `.onnx` or preset
    was moved, renamed or deleted, or `discover_models` skipped the preset
    because its own stage files are missing): Auto is not advertised and the
    server logs a specific warning naming the range and the model, e.g.
    `Auto disabled: the range up to 1440 lines uses 'FH', which was not found
    in <models-dir>`. One line per missing model.
  - **Anything else** (bad JSON, wrong shape, unordered ranges, no final null
    range, `"Auto"` as a target): one generic warning, `Auto disabled:
    auto.json is invalid`, with no per-field diagnosis.

### Row lookup (source side)

Equivalent height = `max(stored_height, round(displayed_width * 9 / 16))`,
where displayed width applies the source's `sample_aspect_ratio` (the same
displayed shape `fit_dimensions` uses). So 1920x800 → 1080, 1440x1080 → 1080,
720x480 at 32:27 → 480. The first range whose `max_height` ≥ equivalent height
wins.

### Stage trim (client side)

Take the range's `ModelSpec`. Walk stages in order, tracking the current frame
size, applying the existing preset bounds exactly as `resolve_stages` does
(top-level and per-stage `max_height`/`max_width` skip stages), plus:

- A stage with scale > 1 runs only while the current frame **would still be
  enlarged** to reach the session's output: the scale from the current frame
  (in displayed shape, honouring SAR) to its `fit` size inside `display` is
  > 1 in `fit` mode, or to its `cover` size in `cover` mode. (For anamorphic
  sources this "fit scale > 1" rule is the definition; do not compare raw
  stored dimensions.)
- A 1x stage always runs (subject to its own bounds).
- If `open_session` omits `display`, the session already defaults it to the
  source size, so Auto keeps only 1x stages.

If nothing remains, the session runs passthrough with no worker, as today.

### Advertising

`capabilities.models` gains, when the config is valid, a **first** entry:
`{"name": "Auto", "auto": true}` — no `scale_factor` and no `multi`. Reasons:
Android's model sheet appends "Preset" for `multi` and "×N" for
`scale_factor` (`ModelDisplay.kt`), so omitting both makes it show bare
"Auto"; Android already parses `scale_factor` as nullable and the desktop
client never reads it. Listing it first makes it the default on both clients
(desktop picks the first entry; Android's `phaseOneModel` picks the first
non-preset, non-passthrough entry). PROTOCOL documents `scale_factor` as
optional for this entry. `auto` is additive and informational. `"Auto"`
becomes a reserved name like `"passthrough"`: an `Auto.onnx` or
`Auto.multi.json` is skipped with a warning when the config is valid.

### Reporting

`/status` `sessions[].pipeline` gains `auto: {range_max_height, model}` for Auto
sessions (null `range_max_height` for the final range); `active_stages` already
shows what runs. `session_opened` is unchanged. `model_skipped_by_bounds` stays
true only when preset bounds alone emptied the chain; an Auto range of
`passthrough`, or a trim that removed everything, reports false (the `auto`
block explains it).

### Tray GUI

*(Amended: this lives in the Auto tab of the "Presets & Auto" window from the
preset-manager design, not in `ConfigDialog`; that window's single "Save and
restart" button replaces Apply.)* An ordered list of ranges, each a height
spin box ("up to N lines"; the last range reads "above" and has no box) and a
dropdown of the models and presets known to the window plus "Passthrough".
Add / remove range buttons.

Error handling (owner-approved):

- On load, a range whose model is missing keeps its place, shows `<name>
  (missing)` in its dropdown, and the tab shows a note naming it (same
  wording as the server log). Any other problem shows the single generic note
  "auto.json is invalid" and an empty table.
- The Auto table never blocks saving anything else. If it was not edited,
  saving leaves `auto.json` byte-for-byte untouched.
- If the table was edited, its changes are saved only when every range is
  valid (the same validator the server uses); otherwise the note says why and
  the Auto changes are not written while the window's other changes still
  save.
- An empty table removes the file (Auto disabled). The tray never writes a
  file the server would reject.

### Android handoff

A short markdown doc in `/home/imouto/Documents/Github/upscale-relay-android`
(e.g. `docs/handoff/2026-12-auto-preset.md`) stating: the new first `Auto`
entry and its shape, that Android needs no change to show it as "Auto" and
default to it, the `auto` flag for future UI, and that `scale_factor` may now
be absent from a model entry. No Android code changes.

### Docs

PROTOCOL §capabilities (the `auto` flag, reserved name), the `/status` field,
`docs/SERVER_LINUX.md` (the file), `presets/README.md` (pointer), and
CLAUDE.md/AGENTS.md layout notes.

## Constraints

- `server.py` stays Qt-free; the config loader/validator lives in a Qt-free
  module both server and tray import (e.g. `upscale_cli/manifest.py` or a new
  `relay_server/auto_preset.py`).
- Tests follow the repo conventions (no top-level `onnx`/`onnxruntime`
  imports, isolated settings scope for the tray, CPU-safe tiers). The seven
  scenarios above are table-driven unit tests over the selection function
  using synthetic manifests (no inference needed).

## Left to the builder

- Exact module and function names (the core lives under `upscale_cli/`, Qt-free,
  shared with the preset-manager core); whether the trim extends `resolve_stages`
  with an optional display argument or wraps it.
- Widget choice for the GUI ranges and how the dropdown refreshes when the
  models-folder field changes.
- Whether to split into several PRs (e.g. selection + config + server +
  docs; tray GUI; Android handoff); decided at plan time, using the
  ticket-factory flow if it is split.
