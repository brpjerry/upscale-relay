"""The "Auto" virtual preset: ``auto.json`` table, editing and chain selection.

``<models-dir>/auto.json`` maps source-height **ranges** to one existing model
or ``.multi.json`` preset (or ``"passthrough"``)::

    {"ranges": [{"max_height": 479, "model": "SD_ABC"},
                {"max_height": null, "model": "passthrough"}]}

Per session the server picks the range from the source resolution
(:func:`lookup_range`) and drops the 2x+ stages the client's screen does not
need (:func:`trim_stages`). The server, the tray and ``upscale-cli`` share this
module so their rules cannot drift; it stays free of Qt, aiohttp, onnx and
onnxruntime imports.

Errors fall in two classes only: a range whose model is missing or has a wrong
settings file gets a message naming the range and the model; every other
problem is the one generic :data:`INVALID_MESSAGE`.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Callable, Collection, Mapping

from .manifest import ModelSpec, ResolvedStage, load_model_spec, resolve_stages
from .preset_store import PresetStore

AUTO_MODEL_NAME = "Auto"  # reserved model name, like "passthrough"
PASSTHROUGH_MODEL_NAME = "passthrough"
AUTO_CONFIG_FILENAME = "auto.json"
ABOVE = "above"  # the catch-all range's name in editing operations
INVALID_MESSAGE = "Auto disabled: auto.json is invalid"
FIT_MODES = ("fit", "cover")


class AutoConfigError(ValueError):
    """An Auto table is invalid, or an editing operation would make it so.

    The message is a one-line reason meant for editing tools; the server and
    tray report any invalid file with :data:`INVALID_MESSAGE` instead.
    """


@dataclass(frozen=True)
class AutoRange:
    """Sources up to ``max_height`` lines (``None``: everything above) use ``model``."""

    max_height: int | None
    model: str


@dataclass(frozen=True)
class AutoConfig:
    """An ordered Auto table. No ranges means no table (Auto disabled)."""

    ranges: tuple[AutoRange, ...] = ()

    def __bool__(self) -> bool:
        return bool(self.ranges)


@dataclass(frozen=True)
class AutoStatus:
    """What ``auto.json`` in a models folder amounts to.

    ``state`` is ``"not_configured"`` (no file), ``"invalid"`` (one generic
    message), ``"missing_models"`` (one message per affected range, ``config``
    still set so editors can show it) or ``"ok"``.
    """

    state: str
    config: AutoConfig | None = None
    messages: tuple[str, ...] = ()

    @property
    def enabled(self) -> bool:
        return self.state == "ok"


@dataclass(frozen=True)
class TrimResult:
    """Stages Auto runs for a session; empty means passthrough.

    ``skipped_by_bounds`` is True only when the preset's own
    ``max_height``/``max_width`` bounds emptied the chain (the case the server
    reports as ``model_skipped_by_bounds``), not when the screen trim did.
    """

    stages: list[ResolvedStage]
    skipped_by_bounds: bool


@dataclass(frozen=True)
class AutoSelection:
    """The range Auto picked for a source and the stages it runs."""

    range: AutoRange
    stages: list[ResolvedStage]
    skipped_by_bounds: bool


# --- parsing and validation ---------------------------------------------------


def _check_bound(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AutoConfigError(f"a range bound must be a positive whole number of lines, got {value!r}")
    return value


def _check_model(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AutoConfigError("a range needs a model name")
    if value == AUTO_MODEL_NAME:
        raise AutoConfigError(f"a range cannot use {AUTO_MODEL_NAME!r}")
    return value


def check_auto_config(config: AutoConfig) -> None:
    """Raise :class:`AutoConfigError` unless ``config`` is a well-formed table.

    An empty table is well formed (it means "no table"). Model availability
    is not checked here; see :func:`missing_model_messages`.
    """
    ranges = config.ranges
    previous: int | None = None
    for idx, entry in enumerate(ranges):
        _check_model(entry.model)
        last = idx == len(ranges) - 1
        if entry.max_height is None:
            if not last:
                raise AutoConfigError("only the last range may be the 'above' range")
            continue
        if last:
            raise AutoConfigError("the last range must be the 'above' range")
        bound = _check_bound(entry.max_height)
        if previous is not None and bound <= previous:
            raise AutoConfigError("range bounds must be in strictly ascending order")
        previous = bound


def parse_auto_config(data: object) -> AutoConfig:
    """Build a table from decoded ``auto.json`` content.

    Raises :class:`AutoConfigError` for anything but a non-empty, well-formed
    ``{"ranges": [...]}`` object.
    """
    if not isinstance(data, dict):
        raise AutoConfigError("auto.json must hold a JSON object")
    raw = data.get("ranges")
    if not isinstance(raw, list) or not raw:
        raise AutoConfigError("auto.json must hold a non-empty 'ranges' list")
    ranges: list[AutoRange] = []
    for item in raw:
        if not isinstance(item, dict) or "max_height" not in item or "model" not in item:
            raise AutoConfigError("each range must be an object with 'max_height' and 'model'")
        bound = item["max_height"]
        ranges.append(AutoRange(
            max_height=None if bound is None else _check_bound(bound),
            model=_check_model(item["model"]),
        ))
    config = AutoConfig(tuple(ranges))
    check_auto_config(config)
    return config


def auto_config_path(models_dir: str | Path) -> Path:
    return Path(models_dir) / AUTO_CONFIG_FILENAME


def load_auto_config(models_dir: str | Path) -> AutoConfig | None:
    """Read ``<models_dir>/auto.json``.

    Returns ``None`` when the file does not exist ("Auto not configured") and
    raises :class:`AutoConfigError` when it exists but is invalid or unreadable.
    """
    path = auto_config_path(models_dir)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as err:
        raise AutoConfigError(f"cannot read {path.name}: {err}") from err
    try:
        data = json.loads(text)
    except ValueError as err:
        raise AutoConfigError(f"{path.name} is not valid JSON") from err
    return parse_auto_config(data)


def describe_range(config: AutoConfig, index: int) -> str:
    """Human name for ``config.ranges[index]``: "the range up to 1440 lines"."""
    entry = config.ranges[index]
    if entry.max_height is not None:
        return f"the range up to {entry.max_height} lines"
    if index > 0:
        return f"the range above {config.ranges[index - 1].max_height} lines"
    return "the range for every source height"


def missing_model_messages(
    config: AutoConfig,
    available_models: Collection[str],
    models_dir: str | Path,
) -> list[str]:
    """One message per range whose model is neither available nor passthrough.

    ``available_models`` is the set of names ``discover_models`` returns.
    """
    store = PresetStore(models_dir)
    messages = []
    for idx, entry in enumerate(config.ranges):
        if entry.model == PASSTHROUGH_MODEL_NAME or entry.model in available_models:
            continue
        error = store.model_error(entry.model)
        why = f"but its settings file is wrong ({error})" if error else f"which was not found in {models_dir}"
        messages.append(f"Auto disabled: {describe_range(config, idx)} uses {entry.model!r}, {why}")
    return messages


def validate_auto_config(
    config: AutoConfig,
    available_models: Collection[str],
    models_dir: str | Path,
) -> list[str]:
    """Problems with an in-memory table; empty when it is usable.

    A malformed table yields only :data:`INVALID_MESSAGE`; otherwise the
    result is :func:`missing_model_messages`.
    """
    try:
        check_auto_config(config)
    except AutoConfigError:
        return [INVALID_MESSAGE]
    return missing_model_messages(config, available_models, models_dir)


def auto_status(models_dir: str | Path, available_models: Collection[str]) -> AutoStatus:
    """Load and validate ``<models_dir>/auto.json`` against the available models."""
    try:
        config = load_auto_config(models_dir)
    except AutoConfigError:
        return AutoStatus("invalid", None, (INVALID_MESSAGE,))
    if config is None:
        return AutoStatus("not_configured")
    missing = missing_model_messages(config, available_models, models_dir)
    if missing:
        return AutoStatus("missing_models", config, tuple(missing))
    return AutoStatus("ok", config)


# --- editing ------------------------------------------------------------------


def parse_bound(value: int | str | None) -> int | None:
    """Turn ``"above"``/``None`` into ``None`` and ``479``/``"479"`` into ``479``."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() == ABOVE:
            return None
        if not (text.isascii() and text.isdigit()):
            raise AutoConfigError(f"a range bound must be a number of lines or {ABOVE!r}, got {value!r}")
        value = int(text)
    return _check_bound(value)


def set_range(config: AutoConfig, bound: int | str | None, model: str) -> AutoConfig:
    """Add or replace the range up to ``bound`` (or ``"above"``) using ``model``.

    Adding the first bounded range to an empty table also adds
    ``above -> passthrough``. Model availability is not checked.
    """
    check_auto_config(config)
    height = parse_bound(bound)
    model = _check_model(model)
    ranges = list(config.ranges)
    if height is None:
        if ranges:
            ranges[-1] = AutoRange(None, model)
        else:
            ranges = [AutoRange(None, model)]
    else:
        if not ranges:
            ranges = [AutoRange(None, PASSTHROUGH_MODEL_NAME)]
        bounded = [r for r in ranges[:-1] if r.max_height != height]
        bounded.append(AutoRange(height, model))
        bounded.sort(key=lambda r: r.max_height)
        ranges = bounded + [ranges[-1]]
    result = AutoConfig(tuple(ranges))
    check_auto_config(result)
    return result


def unset_range(config: AutoConfig, bound: int | str | None) -> AutoConfig:
    """Remove the range up to ``bound``.

    ``"above"`` cannot be removed while bounded ranges exist: it is reset to
    passthrough instead. Removing the only remaining range empties the table.
    """
    check_auto_config(config)
    height = parse_bound(bound)
    ranges = list(config.ranges)
    if height is None:
        if not ranges:
            raise AutoConfigError("the Auto table is empty")
        if len(ranges) == 1:
            return AutoConfig()
        ranges[-1] = AutoRange(None, PASSTHROUGH_MODEL_NAME)
        return AutoConfig(tuple(ranges))
    kept = [r for r in ranges if r.max_height != height]
    if len(kept) == len(ranges):
        raise AutoConfigError(f"there is no range up to {height} lines")
    result = AutoConfig(tuple(kept))
    check_auto_config(result)
    return result


def clear_ranges() -> AutoConfig:
    """An empty table: writing it deletes ``auto.json`` (Auto disabled)."""
    return AutoConfig()


def auto_config_to_json(config: AutoConfig) -> dict:
    return {
        "ranges": [
            {"max_height": r.max_height, "model": r.model} for r in config.ranges
        ],
    }


def write_auto_config(models_dir: str | Path, config: AutoConfig) -> None:
    """Atomically write ``config`` to ``<models_dir>/auto.json``.

    An empty table deletes the file. A malformed table raises
    :class:`AutoConfigError` and leaves the file untouched. Missing models are
    not checked: callers decide whether to write such a table.
    """
    path = auto_config_path(models_dir)
    if not config:
        path.unlink(missing_ok=True)
        return
    check_auto_config(config)
    text = json.dumps(auto_config_to_json(config), indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{AUTO_CONFIG_FILENAME}.", suffix=".tmp", dir=path.parent,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


# --- selection ----------------------------------------------------------------


def _sar(sample_aspect_ratio: Fraction | int | None) -> Fraction:
    """Sample aspect ratio as a Fraction; unset (None, 0/1) means square."""
    if not sample_aspect_ratio:
        return Fraction(1)
    sar = Fraction(sample_aspect_ratio)
    return sar if sar > 0 else Fraction(1)


def _check_source(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("source dimensions must be positive")


def equivalent_height(width: int, height: int, sample_aspect_ratio: Fraction | int | None = None) -> int:
    """The 16:9 height a source counts as: 1920x800 -> 1080, 1440x1080 -> 1080."""
    _check_source(width, height)
    displayed_width = width * _sar(sample_aspect_ratio)
    return max(height, round(displayed_width * 9 / 16))


def lookup_range(
    config: AutoConfig, width: int, height: int, sample_aspect_ratio: Fraction | int | None = None,
) -> AutoRange:
    """The first range whose ``max_height`` covers the source's equivalent height."""
    if not config:
        raise AutoConfigError("the Auto table is empty")
    target = equivalent_height(width, height, sample_aspect_ratio)
    for entry in config.ranges:
        if entry.max_height is None or entry.max_height >= target:
            return entry
    raise AutoConfigError("the Auto table has no 'above' range")


def output_scale(
    width: int,
    height: int,
    display: tuple[int, int],
    fit_mode: str = "fit",
    sample_aspect_ratio: Fraction | int | None = None,
) -> Fraction:
    """Scale from a frame, in its displayed shape, to its fit/cover size in ``display``."""
    if fit_mode not in FIT_MODES:
        raise ValueError(f"unknown fit mode {fit_mode!r}")
    _check_source(width, height)
    display_w, display_h = display
    if display_w <= 0 or display_h <= 0:
        raise ValueError("display dimensions must be positive")
    sx = Fraction(display_w) / (width * _sar(sample_aspect_ratio))
    sy = Fraction(display_h, height)
    return min(sx, sy) if fit_mode == "fit" else max(sx, sy)


def trim_stages(
    spec: ModelSpec,
    width: int,
    height: int,
    display: tuple[int, int],
    fit_mode: str = "fit",
    sample_aspect_ratio: Fraction | int | None = None,
) -> TrimResult:
    """Stages of ``spec`` Auto runs for a source on a ``display``-sized output.

    The preset's bounds apply exactly as in ``resolve_stages``. On top of
    them a stage with scale > 1 runs only while the current frame would still
    be enlarged to reach the output; 1x stages always run.
    """
    sar = _sar(sample_aspect_ratio)
    # Validate the arguments even when no stage asks.
    output_scale(width, height, display, fit_mode, sar)

    def screen_needs(stage: ResolvedStage, cur_w: int, cur_h: int) -> bool:
        if (stage.manifest.scale_factor or 1) <= 1:
            return True
        return output_scale(cur_w, cur_h, display, fit_mode, sar) > 1

    stages = resolve_stages(spec, width, height, stage_filter=screen_needs)
    # Bounds alone empty the chain exactly when the bounds-only walk does: a
    # trimmed stage never grows the frame, so it cannot unblock a later one.
    skipped_by_bounds = not stages and not resolve_stages(spec, width, height)
    return TrimResult(stages, skipped_by_bounds)


def select_auto_chain(
    config: AutoConfig,
    model_paths: Mapping[str, str | Path],
    width: int,
    height: int,
    display: tuple[int, int],
    fit_mode: str = "fit",
    sample_aspect_ratio: Fraction | int | None = None,
    load_spec: Callable[[str | Path], ModelSpec] = load_model_spec,
) -> AutoSelection:
    """Pick the range for a source and trim its model's chain to ``display``.

    ``model_paths`` maps available model names to their ``.onnx`` or
    ``.multi.json`` path. A passthrough range runs no stages.
    """
    entry = lookup_range(config, width, height, sample_aspect_ratio)
    if entry.model == PASSTHROUGH_MODEL_NAME:
        return AutoSelection(entry, [], False)
    spec = load_spec(model_paths[entry.model])
    trimmed = trim_stages(spec, width, height, display, fit_mode, sample_aspect_ratio)
    return AutoSelection(entry, trimmed.stages, trimmed.skipped_by_bounds)
