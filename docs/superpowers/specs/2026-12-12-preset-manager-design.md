# Preset builder/manager and "Presets & Auto" window — design

Date: 2026-12-12. Status: draft for owner review. Companion to
`2026-12-12-auto-preset-design.md` (the Auto virtual preset), which this
design amends: Auto's GUI lives in the window described here, not in the
settings dialog.

## Intent

`.multi.json` presets and `auto.json` are meant to be made through tools, not
edited by hand. The owner wants one place in the tray GUI, and matching
`upscale-cli` commands for headless servers, to build and maintain presets and
the Auto table. Both front ends share one Qt-free core so their rules cannot
drift.

## Goals

- Create, duplicate, rename, delete and edit `.multi.json` presets in the
  server's models folder, from the tray GUI and from `upscale-cli`.
- Edit the Auto table from the same tray window and from `upscale-cli`.
- Never write a file the server would reject.

## Non-goals

- Downloading models, converting `.pth`, benchmarking or previewing chains.
- Editing per-model sidecar manifests (`<model>.json` beside each `.onnx`).
- Live reload: changes apply on save, which restarts the server (owner: the
  current behaviour is fine).
- Treating repo `presets/` specially. There is one kind of preset: any
  `.multi.json` in the models folder. The repo folder is just examples.
- Auto-updating `auto.json` when a preset it uses is renamed or deleted (owner:
  the resulting missing-model error is fine).

## Anti-goals

- GUI and CLI disagreeing about what is valid.
- A half-written or invalid preset or `auto.json` on disk.

## Approaches considered

1. **Shared Qt-free editing core + two thin front ends (chosen).** The core
   loads, validates, edits and atomically saves presets and the Auto table;
   `upscale-cli` and the tray window call it.
2. Separate GUI and CLI implementations. Duplicates the validation rules,
   which is how they would drift. Rejected.

## Decided design

### Preset model (what the manager edits)

- A preset's **identity is its file name** (`<Name>.multi.json`): that is what
  `discover_models` advertises and what Auto references. Rename = rename the
  file.
- Editable preset fields: `description` (optional), preset `max_height`
  (optional), ordered `stages` (at least one).
- Editable stage fields: `model` (an `.onnx` file in the models folder,
  required), `channels` (`rgb` default, or `chroma`), `max_height` and
  `max_width` (optional), `source` and `notes` (optional). All non-essential
  information is optional (owner).
- Height limits have three states, matching today's loader: **absent**
  (preset level: the default 2159; stage level: the model's own sidecar
  value), a **number**, or **null** = no limit. GUI and CLI must represent all
  three (e.g. GUI "Default (2159)" / "No limit" / a number; CLI `--max-height
  default|none|N`).
- Saving **patches** the original JSON: it changes only the edited fields and
  keeps every other key as it was, including a preset-level `max_width` and
  keys the manager does not know *(orchestrator's call)*. Preset-level
  `max_width` is also editable, with the same three states as the height
  limits (GUI field; CLI `preset create/set --max-width default|none|N`).
- The in-file `name` field (a free-text label the loader reads but no client
  ever sees) is not shown or edited; the manager drops it when it saves a
  preset, so a renamed file never carries a stale label. *(Orchestrator's
  call.)*
- Each stage displays its model's scale (1x/2x/4x from the sidecar manifest,
  via `ModelManifest.load`) so the owner can see how Auto will trim a chain.

### Validation (one implementation, used by both front ends)

- Preset name: non-empty, safe as a file name, not `Auto` or `passthrough`,
  and not equal to any existing model (`.onnx` stem) or other preset name
  (case-insensitive check, since Windows file names are).
- At least one stage; every stage's `.onnx` exists in the models folder; a
  `chroma` stage needs a 1x model (same rule `load_model_spec` enforces);
  limits are positive integers, null, or absent.
- Saving writes atomically (temp file + replace). A preset that fails
  validation is not written.
- **Missing model files are a warning, not a block** *(orchestrator's call,
  following the owner's "missing model is the error that matters" rule and
  the `presets/README.md` workflow of copying a preset before downloading its
  weights)*. A preset whose stage `.onnx` is absent is listed and marked
  `missing model: <file>` (same wording style as the server log), and can be
  edited, renamed, duplicated, deleted and saved; the server skips it until
  the file appears, as today. New stages can only be chosen from `.onnx` files
  that exist (GUI picker; CLI `add-stage`/`edit-stage --model` refuse an
  absent file).
- **Any other broken preset file** (bad JSON, wrong shape, a stage path into a
  subfolder or outside the models folder, a name clashing with an `.onnx`
  stem) is listed with the single generic note "invalid preset file" and can
  only be deleted (GUI) / `delete`d (CLI). No per-field diagnosis, matching
  the owner's rule for `auto.json`.
- Auto-table rules are AUTO-01's (Auto design), applied to the in-memory state
  of the window/CLI command.

### Auto table terminology

Each entry is a **range** of source heights, identified by its upper bound
("up to N lines"), plus one final **above** entry. The JSON key is `ranges`
(not `rows`): `{"ranges": [{"max_height": 479, "model": "SD_ABC"}, ...,
{"max_height": null, "model": "passthrough"}]}`. This amends the Auto design.

- **First range creates the catch-all** (owner, 2026-12-12): when the table is
  empty, adding the first bounded range (GUI "+ Add range", CLI `auto set N
  MODEL`) also adds `above → passthrough`, which the owner can change. The
  "above" entry cannot be removed while bounded ranges exist: CLI `auto unset
  above` resets it to passthrough, and the GUI offers no Remove on it *(orchestrator's
  call)*. A table holding only "above" is valid (every source uses one model);
  `auto clear` / removing everything deletes the file.

### CLI (`upscale-cli`)

New subcommand groups, added to `_SUBCOMMANDS` so `upscale-cli preset ...` is
not taken as the `run` shorthand:

```
upscale-cli preset list
upscale-cli preset show NAME
upscale-cli preset create NAME MODEL [MODEL ...] [--description T] [--max-height default|none|N]
upscale-cli preset set NAME [--description T] [--max-height default|none|N]
upscale-cli preset add-stage NAME MODEL [--at N] [--channels rgb|chroma]
                             [--max-height default|none|N] [--max-width default|none|N]
                             [--source URL] [--notes T]
upscale-cli preset edit-stage NAME N [same options as add-stage, MODEL as --model]
upscale-cli preset move-stage NAME N --to M
upscale-cli preset remove-stage NAME N
upscale-cli preset rename OLD NEW
upscale-cli preset duplicate SRC NEW
upscale-cli preset delete NAME

upscale-cli auto show            # table, and enabled / disabled-and-why
upscale-cli auto set 479 SD_ABC  # add or replace the range up to 479 lines
upscale-cli auto set above passthrough
upscale-cli auto unset 720
upscale-cli auto clear           # delete auto.json (Auto disabled)
```

- Stage numbers are 1-based. Every command accepts `--models-dir`; the default
  is the packaged service's folder on Linux
  (`~/.local/share/upscale-relay/models`) and `./models` elsewhere, computed
  without importing Qt (duplicate `default_models_dir`'s logic Qt-free, or move
  it to a Qt-free module both use).
- Commands refuse changes that would leave a file invalid, exit non-zero with
  a one-line reason, and after a successful write print "restart the server to
  apply". They do not restart anything.
- `auto set` with a model that does not exist is refused (the CLI never writes
  a missing-model `auto.json`). `auto show` on an existing file reports
  missing models with the same wording as the server log.
- Removing the last stage via `remove-stage` is refused; use `delete`.

### Tray window ("Presets & Auto…")

A new non-modal window opened from a new tray menu item "Presets & Auto…"
(beside "Configure…"). It works on the configured models folder:
`ServerSettings.models_dir` in-process, `ServiceSettings.models_dir` in
service mode.

```
┌ Presets & Auto ───────────────────────────────────────────────┐
│ [ Presets ] [ Auto ]                                          │
│ ┌──────────────────┐  Name   [SD_Anime_Clean_Grain       ]    │
│ │ SD_Anime_Clean.. │  Description (optional) [...........]    │
│ │ SD_Anime_Defri.. │  Max height (optional)  [2159]           │
│ │                  │  Stages                                  │
│ │                  │   1  2x  2x_AnimeJaNai_SD...  rgb  ≤720  │
│ │                  │   2  2x  2x_AnimeJaNai_HD...  rgb  ≤1440 │
│ └──────────────────┘   [+ Add] [Edit] [↑] [↓] [Remove]        │
│ [New] [Duplicate] [Rename] [Delete]                           │
│                  Saving restarts the server.  [Save and restart] │
└───────────────────────────────────────────────────────────────┘
Auto tab: "Up to [479] lines → [SD_ABC ▾]" ... "Above → [Passthrough ▾]",
          [+ Add range] [Remove]
```

- Edits are held in memory until **Save and restart**, one button for the
  whole window (presets and Auto). It validates everything first, writes only
  what changed (atomic per file), then restarts the server through the
  existing `TrayApp.restart` path, with the same "disconnects active playback"
  note as the settings dialog. Renames and deletes happen at save time too.
- Invalid items are marked inline with the reason. Following the owner's
  "never blocks other settings" rule from the Auto design, Save writes every
  valid edited item and leaves each invalid edited item (a preset, or the Auto
  table) unwritten and marked, saying so after the save; it restarts the
  server if anything was written. Untouched files are never rewritten.
- The Auto tab's dropdown lists the window's in-memory presets (including
  unsaved new/renamed ones) and models, plus Passthrough, and re-validates
  live, so renaming a preset Auto uses immediately shows that range as
  `<old name> (missing)`.
- Auto tab error handling is the Auto design's (owner-approved): a
  missing-model range shows `(missing)` with the server's wording; any other
  problem shows the generic "auto.json is invalid" and an empty table; an
  untouched Auto table leaves `auto.json` byte-for-byte as it is; an empty
  table deletes the file.
- Closing with unsaved changes asks to discard or keep editing, **without a
  modal `exec()` from coroutine context** (CLAUDE.md hard rule): use a
  non-modal prompt or handle it in the synchronous `closeEvent` slot.
- Styling follows the tray's existing theme (`desktop_client.theme` /
  `widgets`, palette references); keep those imports PySide6-Essentials-only.
- The settings dialog ("Configure…") gets no Auto section (amends the Auto
  design and its tray ticket).

## Constraints

- The core is Qt-free and does not import onnxruntime (the tray activates the
  managed runtime later). Put it under `upscale_cli/` (which `relay_server`
  already imports; `upscale_cli` must not import `relay_server`), together
  with the Auto config core from the Auto design.
- `server.py` stays Qt-free. Tests follow repo conventions (no top-level onnx
  imports; offscreen Qt with isolated settings scope; synthetic model files;
  test-tracking comments).

## Left to the builder

- Module and function names; whether `--json` output is offered for
  `list`/`show`.
- Widget choices (list vs table for stages, a stage editor sub-panel vs inline
  cells), as long as the sketch's information and actions are present.
- How the window learns of an external change to the models folder while open
  (reload button, or reload on focus); at minimum it reloads when reopened.
