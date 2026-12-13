"""``upscale-cli preset ...`` and ``upscale-cli auto ...``: manage the presets
and the Auto table of a models folder without hand-editing JSON.

Thin front end over :mod:`upscale_cli.preset_store` and
:mod:`upscale_cli.auto_config`, the same cores the tray's "Presets & Auto"
window uses, so both apply one set of rules. Commands refuse a change that
would leave a file the server rejects, exit 1 with a one-line reason on
refusal, print "restart the server to apply" after a write, and never restart
anything. No Qt, onnxruntime or ``relay_server`` imports.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

from .auto_config import (
    INVALID_MESSAGE,
    PASSTHROUGH_MODEL_NAME,
    AutoConfig,
    AutoConfigError,
    auto_config_path,
    auto_status,
    clear_ranges,
    load_auto_config,
    missing_model_messages,
    set_range,
    unset_range,
    write_auto_config,
)
from .manifest import MULTI_MANIFEST_SUFFIX
from .preset_store import (
    DEFAULT,
    DEFAULT_MAX_HEIGHT,
    Limit,
    PresetDraft,
    PresetError,
    PresetState,
    PresetStore,
    SaveResult,
    StageDraft,
    default_models_dir,
    parse_limit,
    read_model_scale,
)

RESTART_NOTE = "restart the server to apply"


class _Refused(Exception):
    """A command refused to act; the message is the one-line reason."""


# --- argument parsing ---------------------------------------------------------


def _limit(text: str) -> Limit:
    try:
        return parse_limit(text)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def _stage_number(text: str) -> int:
    if not (text.isascii() and text.isdigit()) or int(text) < 1:
        raise argparse.ArgumentTypeError(f"stage numbers start at 1, got {text!r}")
    return int(text)


def _add_models_dir(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--models-dir", default=None,
        help=f"models folder (default: {default_models_dir()})",
    )


def _add_preset_limits(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--description", help="free text; '' removes it")
    parser.add_argument(
        "--max-height", type=_limit, default=argparse.SUPPRESS, metavar="default|none|N",
        help=f"skip the whole preset above N source lines (default: {DEFAULT_MAX_HEIGHT})",
    )
    parser.add_argument(
        "--max-width", type=_limit, default=argparse.SUPPRESS, metavar="default|none|N",
        help="skip the whole preset above N source columns (default: 16:9 of max height)",
    )


def _add_stage_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--channels", choices=["rgb", "chroma"], help="chroma needs a 1x model")
    parser.add_argument(
        "--max-height", type=_limit, default=argparse.SUPPRESS, metavar="default|none|N",
        help="skip this stage above N input lines (default: the model's sidecar value)",
    )
    parser.add_argument(
        "--max-width", type=_limit, default=argparse.SUPPRESS, metavar="default|none|N",
        help="skip this stage above N input columns (default: the model's sidecar value)",
    )
    parser.add_argument("--source", help="where the model comes from; '' removes it")
    parser.add_argument("--notes", help="free text; '' removes it")


def add_parsers(sub: argparse._SubParsersAction) -> None:
    """Add the ``preset`` and ``auto`` command groups to ``upscale-cli``."""
    preset = sub.add_parser("preset", help="list, create and edit .multi.json presets")
    psub = preset.add_subparsers(dest="preset_command", required=True, metavar="COMMAND")

    p = psub.add_parser("list", help="list presets and their state")
    _add_models_dir(p)
    p = psub.add_parser("show", help="show one preset")
    p.add_argument("name")
    _add_models_dir(p)
    p = psub.add_parser("create", help="create a preset from one or more models")
    p.add_argument("name")
    p.add_argument("models", nargs="+", metavar="MODEL", help=".onnx file name or stem")
    _add_preset_limits(p)
    _add_models_dir(p)
    p = psub.add_parser("set", help="change a preset's description or limits")
    p.add_argument("name")
    _add_preset_limits(p)
    _add_models_dir(p)
    p = psub.add_parser("add-stage", help="add a stage (at the end unless --at)")
    p.add_argument("name")
    p.add_argument("model", help=".onnx file name or stem")
    p.add_argument("--at", type=_stage_number, metavar="N", help="1-based position")
    _add_stage_options(p)
    _add_models_dir(p)
    p = psub.add_parser("edit-stage", help="change stage N (1-based)")
    p.add_argument("name")
    p.add_argument("stage", type=_stage_number, metavar="N")
    p.add_argument("--model", help=".onnx file name or stem")
    _add_stage_options(p)
    _add_models_dir(p)
    p = psub.add_parser("move-stage", help="move stage N to position M")
    p.add_argument("name")
    p.add_argument("stage", type=_stage_number, metavar="N")
    p.add_argument("--to", type=_stage_number, required=True, metavar="M")
    _add_models_dir(p)
    p = psub.add_parser("remove-stage", help="remove stage N (not the last one)")
    p.add_argument("name")
    p.add_argument("stage", type=_stage_number, metavar="N")
    _add_models_dir(p)
    p = psub.add_parser("rename", help="rename a preset (its file)")
    p.add_argument("old")
    p.add_argument("new")
    _add_models_dir(p)
    p = psub.add_parser("duplicate", help="copy a preset under a new name")
    p.add_argument("source")
    p.add_argument("new")
    _add_models_dir(p)
    p = psub.add_parser("delete", help="delete a preset file (never its models)")
    p.add_argument("name")
    _add_models_dir(p)

    auto = sub.add_parser("auto", help="show and edit the Auto table (auto.json)")
    asub = auto.add_subparsers(dest="auto_command", required=True, metavar="COMMAND")
    p = asub.add_parser("show", help="print the table and whether Auto is enabled")
    _add_models_dir(p)
    p = asub.add_parser("set", help="add or replace the range up to N lines (or 'above')")
    p.add_argument("bound", metavar="N|above")
    p.add_argument("model", help="model, preset or passthrough")
    _add_models_dir(p)
    p = asub.add_parser("unset", help="remove the range up to N lines ('above' resets it)")
    p.add_argument("bound", metavar="N|above")
    _add_models_dir(p)
    p = asub.add_parser("clear", help="delete auto.json (Auto disabled)")
    _add_models_dir(p)


def run(args: argparse.Namespace) -> int:
    """Run a parsed ``preset``/``auto`` command; returns the exit status."""
    try:
        if args.models_dir == "":
            raise _Refused("--models-dir is empty")
        models_dir = Path(args.models_dir or default_models_dir())
        if not models_dir.is_dir():
            raise _Refused(f"models folder not found: {models_dir}")
        if args.command == "preset":
            _PRESET_COMMANDS[args.preset_command](PresetStore(models_dir), args)
        else:
            _AUTO_COMMANDS[args.auto_command](models_dir, args)
    except _Refused as err:
        print(f"upscale-cli: error: {err}", file=sys.stderr)
        return 1
    return 0


# --- presets ------------------------------------------------------------------


def _model_file(model: str) -> str:
    """Stage models are ``.onnx`` file names; accept the stem too."""
    return model if model.lower().endswith(".onnx") else model + ".onnx"


def _scale_text(store: PresetStore, model: str) -> str:
    scale = store.model_scale(model)
    return f"{scale}x" if scale is not None else "?x"


def _limit_text(value: Limit, default: str) -> str:
    if value is DEFAULT:
        return default
    return "no limit" if value is None else str(value)


def _load(store: PresetStore, name: str) -> PresetDraft:
    try:
        return store.load(name)
    except PresetError as err:
        reason = str(err)
        if reason.endswith("invalid preset file"):
            reason += f" (it can only be deleted: upscale-cli preset delete {shlex.quote(name)})"
        raise _Refused(reason) from err


def _stage_index(draft: PresetDraft, number: int, *, insert: bool = False) -> int:
    count = len(draft.stages) + (1 if insert else 0)
    if not 1 <= number <= count:
        raise _Refused(f"{draft.name} has no stage {number} (stages are 1 to {count})")
    return number - 1


def _apply_stage_options(stage: StageDraft, args: argparse.Namespace) -> bool:
    """Apply the stage options given on the command line; True if any was."""
    given = False
    if args.channels is not None:
        stage.channels = args.channels
        given = True
    for key in ("max_height", "max_width"):
        if hasattr(args, key):
            setattr(stage, key, getattr(args, key))
            given = True
    if args.source is not None:
        stage.source = args.source or None
        given = True
    if args.notes is not None:
        stage.notes = args.notes or None
        given = True
    return given


def _apply_preset_options(draft: PresetDraft, args: argparse.Namespace) -> bool:
    """Apply ``--description``/``--max-height``/``--max-width``; True if any was given."""
    given = False
    if args.description is not None:
        draft.description = args.description
        given = True
    for key in ("max_height", "max_width"):
        if hasattr(args, key):
            setattr(draft, key, getattr(args, key))
            given = True
    return given


def _report(store: PresetStore, result: SaveResult, done: str, draft: PresetDraft | None = None) -> None:
    """Print the outcome of a save, or refuse with its reasons."""
    if result.action == "skipped":
        raise _Refused("; ".join(result.errors) or f"{result.name} was not saved")
    if result.action == "unchanged":
        print(f"{result.name}: no changes")
        return
    print(done)
    if draft is not None:
        missing = store.missing_models(draft)
        if missing:
            print(
                f"warning: missing model: {', '.join(missing)} "
                f"(the server skips {draft.name} until the file is in {store.models_dir})"
            )
    _warn_auto(store)
    print(RESTART_NOTE)


def _save(store: PresetStore, draft: PresetDraft, done: str) -> None:
    _report(store, store.save(draft), done, draft)


def _model_usable(path: Path, *, chroma: bool = False) -> bool:
    """True when the server can load the model (a chroma stage also needs 1x)."""
    try:
        scale = read_model_scale(path)
    except (OSError, ValueError, TypeError):
        return False
    return scale == 1 or not chroma


def _available_by_kind(store: PresetStore) -> tuple[set[str], set[str]]:
    """Single models and presets the server would advertise (``discover_models``),
    without writing sidecars.

    Presets also need every stage's sidecar readable and chroma stages on 1x
    models, as ``load_model_spec`` requires.
    """
    models = {path.stem for path in store.models_dir.glob("*.onnx") if _model_usable(path)}
    presets = set()
    for entry in store.list_presets():
        if entry.state is not PresetState.OK:
            continue
        if all(
            _model_usable(store.models_dir / stage.model, chroma=stage.channels == "chroma")
            for stage in entry.draft.stages
        ):
            presets.add(entry.name)
    return models, presets


def _available_models(store: PresetStore) -> set[str]:
    models, presets = _available_by_kind(store)
    return models | presets


def _warn_auto(store: PresetStore) -> None:
    """After a preset write, say if ``auto.json`` now names a model that is gone."""
    status = auto_status(store.models_dir, _available_models(store))
    if status.state == "missing_models":
        for message in status.messages:
            print(f"warning: {message}")


def _preset_list(store: PresetStore, args: argparse.Namespace) -> None:
    entries = store.list_presets()
    if not entries:
        print(f"no presets in {store.models_dir}")
        return
    width = max(len(e.name) for e in entries)
    for entry in entries:
        if entry.draft is None:
            print(f"{entry.name:<{width}}  {entry.message}")
            continue
        stages = entry.draft.stages
        chain = " > ".join(_scale_text(store, s.model) for s in stages)
        count = f"{len(stages)} stage" + ("" if len(stages) == 1 else "s")
        line = f"{entry.name:<{width}}  {count:<9} {chain}"
        if entry.message:
            line += f"  ({entry.message})"
        print(line)


def _preset_show(store: PresetStore, args: argparse.Namespace) -> None:
    entry = next((e for e in store.list_presets() if e.name == args.name), None)
    if entry is None:
        raise _Refused(f"no preset named {args.name!r}")
    print(f"{entry.name}  ({entry.path})")
    if entry.draft is None:
        print(f"  {entry.message}; it can only be deleted")
        return
    draft = entry.draft
    if entry.message:
        print(f"  {entry.message}")
    if draft.description.strip():
        print(f"  description: {draft.description}")
    print(f"  max height:  {_limit_text(draft.max_height, f'default ({DEFAULT_MAX_HEIGHT})')}")
    width_default = "default (no limit)" if draft.max_height is None else "default (16:9 of max height)"
    print(f"  max width:   {_limit_text(draft.max_width, width_default)}")
    print("  stages:")
    for number, stage in enumerate(draft.stages, start=1):
        limits = (
            f"max height {_limit_text(stage.max_height, 'model default')}, "
            f"max width {_limit_text(stage.max_width, 'model default')}"
        )
        print(f"  {number:>3}  {_scale_text(store, stage.model):>3}  {stage.model}  {stage.channels}  {limits}")
        if stage.source:
            print(f"            source: {stage.source}")
        if stage.notes:
            print(f"            notes: {stage.notes}")


def _preset_create(store: PresetStore, args: argparse.Namespace) -> None:
    draft = PresetDraft(name=args.name, stages=[StageDraft(_model_file(m)) for m in args.models])
    _apply_preset_options(draft, args)
    _save(store, draft, f"created preset {args.name} ({args.name}{MULTI_MANIFEST_SUFFIX})")


def _preset_set(store: PresetStore, args: argparse.Namespace) -> None:
    draft = _load(store, args.name)
    if not _apply_preset_options(draft, args):
        raise _Refused("nothing to change: give --description, --max-height or --max-width")
    _save(store, draft, f"updated preset {args.name}")


def _preset_add_stage(store: PresetStore, args: argparse.Namespace) -> None:
    draft = _load(store, args.name)
    index = len(draft.stages) if args.at is None else _stage_index(draft, args.at, insert=True)
    stage = StageDraft(_model_file(args.model))
    _apply_stage_options(stage, args)
    draft.stages.insert(index, stage)
    _save(store, draft, f"added stage {index + 1} ({stage.model}) to {args.name}")


def _preset_edit_stage(store: PresetStore, args: argparse.Namespace) -> None:
    draft = _load(store, args.name)
    stage = draft.stages[_stage_index(draft, args.stage)]
    if args.model is not None:
        stage.model = _model_file(args.model)
    if not _apply_stage_options(stage, args) and args.model is None:
        raise _Refused(
            "nothing to change: give --model, --channels, --max-height, --max-width, --source or --notes"
        )
    _save(store, draft, f"updated stage {args.stage} of {args.name}")


def _preset_move_stage(store: PresetStore, args: argparse.Namespace) -> None:
    draft = _load(store, args.name)
    source = _stage_index(draft, args.stage)
    target = _stage_index(draft, args.to)
    draft.stages.insert(target, draft.stages.pop(source))
    _save(store, draft, f"moved stage {args.stage} of {args.name} to {args.to}")


def _preset_remove_stage(store: PresetStore, args: argparse.Namespace) -> None:
    draft = _load(store, args.name)
    index = _stage_index(draft, args.stage)
    if len(draft.stages) == 1:
        raise _Refused(
            f"{args.name} has only one stage; delete the preset instead: "
            f"upscale-cli preset delete {shlex.quote(args.name)}"
        )
    removed = draft.stages.pop(index)
    _save(store, draft, f"removed stage {args.stage} ({removed.model}) from {args.name}")


def _preset_rename(store: PresetStore, args: argparse.Namespace) -> None:
    draft = _load(store, args.old)
    draft.name = args.new
    _save(store, draft, f"renamed preset {args.old} to {args.new}")


def _preset_duplicate(store: PresetStore, args: argparse.Namespace) -> None:
    draft = _load(store, args.source).copy_as(args.new)
    _save(store, draft, f"created preset {args.new} as a copy of {args.source}")


def _preset_delete(store: PresetStore, args: argparse.Namespace) -> None:
    _report(store, store.delete(args.name), f"deleted preset {args.name}")


_PRESET_COMMANDS = {
    "list": _preset_list,
    "show": _preset_show,
    "create": _preset_create,
    "set": _preset_set,
    "add-stage": _preset_add_stage,
    "edit-stage": _preset_edit_stage,
    "move-stage": _preset_move_stage,
    "remove-stage": _preset_remove_stage,
    "rename": _preset_rename,
    "duplicate": _preset_duplicate,
    "delete": _preset_delete,
}


# --- Auto table ---------------------------------------------------------------


def _range_label(config: AutoConfig, index: int) -> str:
    bound = config.ranges[index].max_height
    if bound is not None:
        return f"up to {bound} lines"
    if index > 0:
        return f"above {config.ranges[index - 1].max_height} lines"
    return "every source height"


def _print_table(config: AutoConfig, available: set[str]) -> None:
    labels = [_range_label(config, i) for i in range(len(config.ranges))]
    width = max(len(label) for label in labels)
    for label, entry in zip(labels, config.ranges):
        missing = entry.model != PASSTHROUGH_MODEL_NAME and entry.model not in available
        print(f"  {label:<{width}}  {entry.model}" + ("  (missing)" if missing else ""))


def _load_table(models_dir: Path) -> AutoConfig:
    try:
        config = load_auto_config(models_dir)
    except AutoConfigError as err:
        raise _Refused(f"{INVALID_MESSAGE} (start over with: upscale-cli auto clear)") from err
    return config if config is not None else AutoConfig()


def _auto_model(name: str, models: set[str], presets: set[str], store: PresetStore) -> str:
    """The table name for ``name``; refuses a model the server would not find.

    A name ending in ``.onnx`` only matches a single model and one ending in
    ``.multi.json`` only a preset; a bare name matches either.
    """
    if name.casefold() == PASSTHROUGH_MODEL_NAME:
        return PASSTHROUGH_MODEL_NAME
    lowered = name.lower()
    if lowered.endswith(".onnx"):
        stem, candidates, kinds = name[: -len(".onnx")], models, ("model",)
    elif lowered.endswith(MULTI_MANIFEST_SUFFIX):
        stem, candidates, kinds = name[: -len(MULTI_MANIFEST_SUFFIX)], presets, ("preset",)
    else:
        stem, candidates, kinds = name, models | presets, ("model", "preset")
    if stem in candidates:
        return stem
    reason = f"{name!r} was not found in {store.models_dir}"
    entry = next((e for e in store.list_presets() if e.name == stem), None)
    if "model" in kinds and stem in {path.stem for path in store.models_dir.glob("*.onnx")}:
        reason += f" ({stem}.onnx is there but its sidecar manifest cannot be read)"
    elif "preset" in kinds and entry is not None:
        why = entry.message
        if not why and entry.draft is not None:
            why = "; ".join(store.validate(entry.draft)) or "the server would skip it"
        reason += f" (preset {stem}: {why})"
    raise _Refused(reason)


def _write_table(models_dir: Path, old: AutoConfig, new: AutoConfig, available: set[str]) -> None:
    if new == old:
        print("auto.json: no changes")
        return
    try:
        write_auto_config(models_dir, new)
    except (AutoConfigError, OSError) as err:
        raise _Refused(f"could not write auto.json: {err}") from err
    if not new:
        print("removed auto.json (Auto disabled)")
    else:
        print("auto.json:")
        _print_table(new, available)
        for message in missing_model_messages(new, available, models_dir):
            print(f"warning: {message}")
    print(RESTART_NOTE)


def _auto_show(models_dir: Path, args: argparse.Namespace) -> None:
    available = _available_models(PresetStore(models_dir))
    status = auto_status(models_dir, available)
    if status.state == "not_configured":
        print(f"Auto is not configured (no {auto_config_path(models_dir).name} in {models_dir})")
        return
    if status.config is not None:
        print(f"{auto_config_path(models_dir)}:")
        _print_table(status.config, available)
    if status.enabled:
        print("Auto is enabled")
    for message in status.messages:
        print(message)


def _auto_set(models_dir: Path, args: argparse.Namespace) -> None:
    store = PresetStore(models_dir)
    models, presets = _available_by_kind(store)
    available = models | presets
    config = _load_table(models_dir)
    model = _auto_model(args.model, models, presets, store)
    try:
        new = set_range(config, args.bound, model)
    except AutoConfigError as err:
        raise _Refused(str(err)) from err
    _write_table(models_dir, config, new, available)


def _auto_unset(models_dir: Path, args: argparse.Namespace) -> None:
    available = _available_models(PresetStore(models_dir))
    config = _load_table(models_dir)
    try:
        new = unset_range(config, args.bound)
    except AutoConfigError as err:
        raise _Refused(str(err)) from err
    _write_table(models_dir, config, new, available)


def _auto_clear(models_dir: Path, args: argparse.Namespace) -> None:
    if not auto_config_path(models_dir).exists():
        print("Auto is not configured; nothing to clear")
        return
    try:
        write_auto_config(models_dir, clear_ranges())
    except OSError as err:
        raise _Refused(f"could not delete auto.json: {err.strerror or err}") from err
    print("removed auto.json (Auto disabled)")
    print(RESTART_NOTE)


_AUTO_COMMANDS = {
    "show": _auto_show,
    "set": _auto_set,
    "unset": _auto_unset,
    "clear": _auto_clear,
}

__all__ = ["RESTART_NOTE", "add_parsers", "run"]
