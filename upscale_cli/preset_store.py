"""Qt-free editing core for ``.multi.json`` presets in a models folder.

Both preset front ends (``upscale-cli preset`` and the tray's "Presets & Auto"
window) go through this module so their rules cannot drift. It never imports
Qt, onnxruntime or ``relay_server``.

- A preset's identity is its file name (``<Name>.multi.json``); the in-file
  ``name`` label is dropped whenever a preset is written.
- :meth:`PresetStore.list_presets` reports every ``.multi.json`` as ``ok``,
  ``missing`` (a stage ``.onnx`` is absent: a warning, still editable) or
  ``invalid`` (anything else broken: delete only).
- Saving patches the original JSON: only edited fields change and every other
  key, including unknown ones, is kept. Writes are atomic.
- Height/width limits have three states: :data:`DEFAULT` (key absent: the
  preset default of 2159 lines, or a stage's sidecar value), ``None`` (no
  limit) or a positive ``int``.
- Model scales are read from the sidecar manifest when it exists and inferred
  from the file name otherwise; listing never creates sidecar files.
"""

from __future__ import annotations

import copy
import enum
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Iterable, Sequence, Union

from .manifest import (
    DEFAULT_MAX_HEIGHT,
    MULTI_MANIFEST_SUFFIX,
    VALID_CHANNELS,
    ModelManifest,
    MultiModelManifest,
    _resolve_stage_path,
    multi_model_name,
)

__all__ = [
    "DEFAULT",
    "DEFAULT_MAX_HEIGHT",
    "INVALID_PRESET_FILE",
    "RESERVED_NAMES",
    "Default",
    "Limit",
    "ModelEntry",
    "PresetDraft",
    "PresetEntry",
    "PresetError",
    "PresetState",
    "PresetStore",
    "SaveResult",
    "StageDraft",
    "default_models_dir",
    "parse_limit",
]

#: Names no preset may take (compared case-insensitively): the virtual Auto
#: preset and the passthrough entry the server always advertises.
RESERVED_NAMES = ("Auto", "passthrough")
#: The single generic message for any broken preset other than a missing model.
INVALID_PRESET_FILE = "invalid preset file"

_STAGE_KEY_ORDER = ("model", "channels", "max_height", "max_width", "source", "notes")
_PRESET_KEY_ORDER = ("description", "max_height", "max_width", "stages")
_UNSAFE_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_WINDOWS_DEVICE_NAMES = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?$", re.IGNORECASE)
_MAX_FILE_NAME_BYTES = 255
_REMOVE = object()  # patch marker: delete the key


def default_models_dir() -> str:
    """Linux: the folder the packaged systemd unit serves
    (``%h/.local/share/upscale-relay/models``, which the unit cannot take
    from XDG_DATA_HOME), so switching between the unit and the tray keeps
    the same models.  Elsewhere the historical ./models."""
    if not sys.platform.startswith("linux"):
        return "models"
    return str(Path.home() / ".local" / "share" / "upscale-relay" / "models")


class Default(enum.Enum):
    """The "key absent" state of a limit (see :data:`DEFAULT`)."""

    DEFAULT = "default"

    def __repr__(self) -> str:
        return "DEFAULT"


#: Limit state "absent": preset level means :data:`DEFAULT_MAX_HEIGHT` (or the
#: 16:9 width derived from it), stage level means the model's sidecar value.
DEFAULT = Default.DEFAULT
Limit = Union[int, None, Default]


def parse_limit(text: str) -> Limit:
    """Parse ``default``, ``none`` or a positive integer into a :data:`Limit`."""
    value = text.strip().lower()
    if value == "default":
        return DEFAULT
    if value == "none":
        return None
    if value.isascii() and value.isdigit() and int(value) > 0:
        return int(value)
    raise ValueError(f"expected default, none or a positive integer, got {text!r}")


class PresetState(str, enum.Enum):
    OK = "ok"
    MISSING = "missing"
    INVALID = "invalid"


class PresetError(ValueError):
    """A preset cannot be loaded for editing (absent or invalid)."""


@dataclass
class StageDraft:
    """One editable stage. ``raw`` is the stage's original JSON object."""

    model: str
    channels: str = "rgb"
    max_height: Limit = DEFAULT
    max_width: Limit = DEFAULT
    source: str | None = None
    notes: str | None = None
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def _from_raw(cls, raw: dict) -> "StageDraft":
        return cls(
            model=raw["model"],
            channels=raw.get("channels", "rgb"),
            max_height=raw.get("max_height", DEFAULT),
            max_width=raw.get("max_width", DEFAULT),
            source=_optional_text(raw.get("source")),
            notes=_optional_text(raw.get("notes")),
            raw=raw,
        )

    @property
    def model_changed(self) -> bool:
        """True for a new stage or one whose model differs from the file's."""
        return self.raw.get("model") != self.model

    def _render(self) -> dict:
        base = StageDraft._from_raw(self.raw) if "model" in self.raw else None
        updates: dict[str, object] = {}
        for key in _STAGE_KEY_ORDER:
            value = getattr(self, key)
            if base is not None and value == getattr(base, key):
                continue
            if key == "channels":
                updates[key] = _REMOVE if value == "rgb" else value
            elif key in ("max_height", "max_width"):
                updates[key] = _REMOVE if value is DEFAULT else value
            elif key in ("source", "notes"):
                text = _optional_text(value)
                updates[key] = _REMOVE if text is None else text
            else:
                updates[key] = value
        return _patch(self.raw, updates, _STAGE_KEY_ORDER)


@dataclass
class PresetDraft:
    """An editable preset.

    ``path`` is the file the draft was loaded from (``None`` for a new
    preset); changing ``name`` on a loaded draft renames that file on save.
    ``raw`` is the file's original JSON object, which saving patches.
    """

    name: str
    stages: list[StageDraft] = field(default_factory=list)
    description: str = ""
    max_height: Limit = DEFAULT
    max_width: Limit = DEFAULT
    path: Path | None = field(default=None, compare=False)
    raw: dict = field(default_factory=dict, compare=False, repr=False)

    @classmethod
    def _from_raw(cls, raw: dict, path: Path | None) -> "PresetDraft":
        return cls(
            name=multi_model_name(path) if path is not None else "",
            stages=[StageDraft._from_raw(item) for item in raw.get("stages", [])],
            description=raw.get("description", ""),
            max_height=raw.get("max_height", DEFAULT),
            max_width=raw.get("max_width", DEFAULT),
            path=path,
            raw=raw,
        )

    @property
    def original_name(self) -> str | None:
        """The name on disk, or ``None`` for a preset never saved."""
        return multi_model_name(self.path) if self.path is not None else None

    @property
    def is_modified(self) -> bool:
        """True when saving would write anything (new, renamed or edited)."""
        if self.path is None or self.name != self.original_name:
            return True
        return _semantic(self) != _semantic(PresetDraft._from_raw(self.raw, self.path))

    def copy_as(self, name: str) -> "PresetDraft":
        """A new, unsaved preset with this draft's contents (unknown keys included)."""
        clone = copy.deepcopy(self)
        clone.name = name
        clone.path = None
        return clone

    def render(self) -> dict:
        """The JSON object saving would write: ``raw`` patched with the edits."""
        base = PresetDraft._from_raw(self.raw, None) if self.raw else None
        updates: dict[str, object] = {}
        for key in ("description", "max_height", "max_width"):
            value = getattr(self, key)
            if base is not None and value == getattr(base, key):
                continue
            if key == "description":
                updates[key] = value if isinstance(value, str) and value.strip() else _REMOVE
            else:
                updates[key] = _REMOVE if value is DEFAULT else value
        updates["stages"] = [stage._render() for stage in self.stages]
        out = _patch(self.raw, updates, _PRESET_KEY_ORDER)
        out.pop("name", None)
        return out


@dataclass(frozen=True)
class ModelEntry:
    """An ``.onnx`` file in the models folder. ``scale`` is ``None`` when unknown."""

    name: str
    file: str
    scale: int | None


@dataclass(frozen=True)
class PresetEntry:
    """One listed ``.multi.json``. ``draft`` is ``None`` for invalid presets."""

    name: str
    path: Path
    state: PresetState
    missing: tuple[str, ...] = ()
    draft: PresetDraft | None = None

    @property
    def message(self) -> str:
        if self.state is PresetState.INVALID:
            return INVALID_PRESET_FILE
        if self.state is PresetState.MISSING:
            return "missing model: " + ", ".join(self.missing)
        return ""

    @property
    def editable(self) -> bool:
        """Missing-model presets stay editable; invalid ones can only be deleted."""
        return self.state is not PresetState.INVALID


@dataclass(frozen=True)
class SaveResult:
    """What happened to one item of a save.

    ``action`` is ``created``, ``updated``, ``renamed``, ``deleted``,
    ``unchanged`` or ``skipped``; ``errors`` says why an item was skipped.
    """

    name: str
    action: str
    errors: tuple[str, ...] = ()

    @property
    def written(self) -> bool:
        return self.action in ("created", "updated", "renamed", "deleted")


class PresetStore:
    """Lists, validates and saves the presets of one models folder.

    Every call rescans the folder; nothing is cached between calls.
    """

    def __init__(self, models_dir: str | Path):
        self.models_dir = Path(models_dir)

    # -- listing -------------------------------------------------------

    def list_models(self) -> list[ModelEntry]:
        """Every ``.onnx`` in the folder with its scale (no sidecar is created)."""
        out = []
        for path in sorted(self.models_dir.glob("*.onnx"), key=lambda p: p.name.casefold()):
            try:
                scale = read_model_scale(path)
            except (OSError, ValueError, TypeError):
                scale = None
            out.append(ModelEntry(name=path.stem, file=path.name, scale=scale))
        return out

    def model_scale(self, model_file: str) -> int | None:
        """Scale of a stage model for display; ``None`` if absent or unreadable."""
        try:
            path = _stage_file(self.models_dir, model_file)
        except ValueError:
            return None
        if not path.is_file():
            return None
        try:
            return read_model_scale(path)
        except (OSError, ValueError, TypeError):
            return None

    def list_presets(self) -> list[PresetEntry]:
        """Every ``.multi.json`` in the folder with its state."""
        model_stems = {path.stem.casefold() for path in self.models_dir.glob("*.onnx")}
        reserved = {name.casefold() for name in RESERVED_NAMES}
        out = []
        paths = sorted(
            self.models_dir.glob("*" + MULTI_MANIFEST_SUFFIX), key=lambda p: p.name.casefold()
        )
        for path in paths:
            name = multi_model_name(path)
            draft = None
            if name.casefold() not in model_stems | reserved:
                draft = _load_draft(path)
            if draft is None:
                out.append(PresetEntry(name=name, path=path, state=PresetState.INVALID))
                continue
            missing = tuple(self.missing_models(draft))
            state = PresetState.MISSING if missing else PresetState.OK
            out.append(PresetEntry(name=name, path=path, state=state, missing=missing, draft=draft))
        return out

    def load(self, name: str) -> PresetDraft:
        """The draft of an editable preset; raises :class:`PresetError` otherwise."""
        entry = self._entry(name)
        if entry is None:
            raise PresetError(f"no preset named {name!r}")
        if entry.draft is None:
            raise PresetError(f"{name}: {INVALID_PRESET_FILE}")
        return entry.draft

    def missing_models(self, draft: PresetDraft) -> list[str]:
        """Stage model files that do not exist (a warning, never a block)."""
        missing = []
        for stage in draft.stages:
            try:
                present = _stage_file(self.models_dir, stage.model).is_file()
            except ValueError:
                present = False
            if not present and stage.model not in missing:
                missing.append(stage.model)
        return missing

    def available(self) -> tuple[set[str], set[str]]:
        """Single models and presets the server would advertise
        (``discover_models``), without writing sidecars."""
        models = {path.stem for path in self.models_dir.glob("*.onnx") if _model_usable(path)}
        presets = {
            entry.name for entry in self.list_presets()
            if entry.draft is not None and self.stages_usable(entry.draft)
        }
        return models, presets

    def stages_usable(self, draft: PresetDraft) -> bool:
        """True when every stage's model is there with a readable sidecar and
        chroma stages are on 1x models, as ``load_model_spec`` requires."""
        return not self.missing_models(draft) and all(
            _model_usable(self.models_dir / stage.model, chroma=stage.channels == "chroma")
            for stage in draft.stages
        )

    def model_error(self, name: str) -> str | None:
        """What is wrong with the sidecar that makes the server skip the
        single model ``name``; ``None`` if it is usable or not there."""
        # Looked up, not joined: auto.json may name anything, a path too.
        path = next((path for path in self.models_dir.glob("*.onnx") if path.stem == name), None)
        if path is None:
            return None
        try:
            read_model_scale(path)
        except (OSError, ValueError, TypeError) as err:
            return str(err)
        return None

    # -- validation ----------------------------------------------------

    def validate(
        self, draft: PresetDraft, *, other_presets: Iterable[str] | None = None
    ) -> list[str]:
        """Reasons ``draft`` cannot be saved (empty when it can).

        ``other_presets`` are the names the draft's name must not clash with;
        by default every preset file in the folder except the draft's own.
        Missing model files are not errors unless a stage's model was added or
        changed to one.
        """
        if other_presets is None:
            other_presets = [
                multi_model_name(path)
                for path in self.models_dir.glob("*" + MULTI_MANIFEST_SUFFIX)
                if draft.path is None or path.name != draft.path.name
            ]
        model_stems = [path.stem for path in self.models_dir.glob("*.onnx")]
        errors = _name_errors(draft.name, model_stems, other_presets)

        if not isinstance(draft.description, str):
            errors.append("description must be text")
        for key in ("max_height", "max_width"):
            if not _limit_ok(getattr(draft, key)):
                errors.append(f"{key} must be a positive whole number, none or default")
        if not draft.stages:
            errors.append("a preset needs at least one stage")
        for index, stage in enumerate(draft.stages, start=1):
            errors.extend(f"stage {index}: {problem}" for problem in self._stage_errors(stage))
        return errors

    def _stage_errors(self, stage: StageDraft) -> list[str]:
        errors = []
        path = None
        if not isinstance(stage.model, str) or not stage.model.strip():
            errors.append("a model is required")
        else:
            try:
                path = _stage_file(self.models_dir, stage.model)
            except ValueError:
                errors.append(f"model must be an .onnx file in the models folder: {stage.model}")
        if path is not None and stage.model_changed:
            if not stage.model.lower().endswith(".onnx"):
                errors.append(f"model must be an .onnx file in the models folder: {stage.model}")
            elif not path.is_file():
                errors.append(f"model file not found: {stage.model}")
        if stage.channels not in VALID_CHANNELS:
            errors.append(f"channels must be one of {', '.join(VALID_CHANNELS)}")
        if path is not None and path.is_file():
            try:
                scale = read_model_scale(path)
            except (OSError, ValueError, TypeError):
                errors.append(f"cannot read the manifest of {stage.model}")
            else:
                if stage.channels == "chroma" and scale != 1:
                    shown = f"{scale}x" if scale is not None else "of unknown scale"
                    errors.append(f"chroma needs a 1x model ({stage.model} is {shown})")
        for key in ("max_height", "max_width"):
            if not _limit_ok(getattr(stage, key)):
                errors.append(f"{key} must be a positive whole number, none or default")
        for key in ("source", "notes"):
            if getattr(stage, key) is not None and not isinstance(getattr(stage, key), str):
                errors.append(f"{key} must be text")
        return errors

    # -- saving --------------------------------------------------------

    def save_changes(
        self, drafts: Sequence[PresetDraft] = (), deletes: Sequence[str] = ()
    ) -> list[SaveResult]:
        """Apply pending creates, edits, renames and deletes.

        Writes every valid item and skips each invalid one, so one bad edit
        never blocks the rest. Names are validated against the state after
        the save (a skipped rename keeps its old name taken). Deletes run
        first, then edits and renames (a rename waits for a target another
        rename frees; swapping two names is refused), then creates. Returns
        one result per item: the ``deletes`` in order, then the ``drafts`` in
        order. A draft that was written is rebased onto what was written
        (``path``/``raw``), so saving it again is a no-op. Unmodified drafts
        are never rewritten.
        """
        entries = {entry.name: entry for entry in self.list_presets()}
        delete_results = [self._delete(entries.get(name), name) for name in deletes]
        deleted = {r.name for r in delete_results if r.written}

        results: list[SaveResult | None] = [None] * len(drafts)
        active = set(range(len(drafts)))
        while True:
            # Names that stay taken: files nobody renames, plus the old names
            # of loaded drafts that were skipped.
            kept = {
                name for name in entries
                if name not in deleted
                and not any(drafts[i].original_name == name for i in active)
            }
            skipped = []
            for index in sorted(active):
                others = kept | {
                    drafts[j].name for j in active
                    if j != index and isinstance(drafts[j].name, str)
                }
                errors = self.validate(drafts[index], other_presets=others)
                if errors:
                    results[index] = SaveResult(str(drafts[index].name), "skipped", tuple(errors))
                    skipped.append(index)
            if not skipped:
                break
            active -= set(skipped)

        queue = sorted(active, key=lambda i: drafts[i].path is None)
        while queue:
            blocked = []
            for index in queue:
                result = self._save(drafts[index])
                if result is None:
                    blocked.append(index)
                else:
                    results[index] = result
            if len(blocked) == len(queue):
                for index in blocked:
                    name = drafts[index].name
                    results[index] = SaveResult(name, "skipped", (f"a preset named {name} already exists",))
                break
            queue = blocked
        return delete_results + [r for r in results if r is not None]

    def save(self, draft: PresetDraft) -> SaveResult:
        """Save one draft (create, edit or rename)."""
        return self.save_changes([draft])[0]

    def delete(self, name: str) -> SaveResult:
        """Remove ``<name>.multi.json`` (never any ``.onnx``); works on invalid presets."""
        return self.save_changes(deletes=[name])[0]

    def rename(self, old: str, new: str) -> SaveResult:
        draft = self.load(old)
        draft.name = new
        return self.save(draft)

    def duplicate(self, source: str, new: str) -> SaveResult:
        return self.save(self.load(source).copy_as(new))

    def _entry(self, name: str) -> PresetEntry | None:
        for entry in self.list_presets():
            if entry.name == name:
                return entry
        return None

    def _delete(self, entry: PresetEntry | None, name: str) -> SaveResult:
        if entry is None:
            return SaveResult(name, "skipped", (f"no preset named {name!r}",))
        try:
            entry.path.unlink()
        except OSError as err:
            return SaveResult(name, "skipped", (f"could not delete: {err.strerror or err}",))
        return SaveResult(name, "deleted")

    def _taken(self, name: str, own: Path | None) -> bool:
        """True when another preset file on disk has ``name`` (any case)."""
        folded = name.casefold()
        for path in self.models_dir.glob("*" + MULTI_MANIFEST_SUFFIX):
            if multi_model_name(path).casefold() == folded and not (
                own is not None and _same_file(path, own)
            ):
                return True
        target = self.models_dir / f"{name}{MULTI_MANIFEST_SUFFIX}"
        return target.exists() and not (own is not None and _same_file(target, own))

    def _save(self, draft: PresetDraft) -> SaveResult | None:
        """Write one validated draft; ``None`` while its target name is taken."""
        target = self.models_dir / f"{draft.name}{MULTI_MANIFEST_SUFFIX}"
        try:
            if draft.path is None:
                if self._taken(draft.name, None):
                    return None
                content = draft.render()
                _atomic_write_json(target, content)
                _rebase(draft, content, target)
                return SaveResult(draft.name, "created")
            if not draft.path.is_file():
                return SaveResult(draft.name, "skipped", ("the preset file no longer exists",))
            if not draft.is_modified:
                return SaveResult(draft.name, "unchanged")
            content = draft.render()
            if draft.name == draft.original_name:
                _atomic_write_json(draft.path, content)
                _rebase(draft, content, draft.path)
                return SaveResult(draft.name, "updated")
            if self._taken(draft.name, draft.path):
                return None
            # Patch in place first, then rename: a case-only rename on a
            # case-insensitive file system stays one file instead of two.
            _atomic_write_json(draft.path, content)
            os.rename(draft.path, target)
            _rebase(draft, content, target)
            return SaveResult(draft.name, "renamed")
        except OSError as err:
            return SaveResult(draft.name, "skipped", (f"could not write: {err.strerror or err}",))


def read_model_scale(model_path: str | Path) -> int | None:
    """A model's scale from its sidecar manifest, else inferred from its name.

    Unlike :meth:`ModelManifest.load` this never creates the sidecar. Raises
    ``OSError``/``ValueError``/``TypeError`` for an unreadable sidecar.
    """
    path = Path(model_path)
    sidecar = path.with_suffix(".json")
    if sidecar.exists(follow_symlinks=False):  # the server does not replace a broken link either
        return ModelManifest._read(sidecar).scale_factor
    return ModelManifest.generated_for(path).scale_factor


def _model_usable(path: Path, *, chroma: bool = False) -> bool:
    """True when the server can load the model (a chroma stage also needs 1x)."""
    try:
        scale = read_model_scale(path)
    except (OSError, ValueError, TypeError):
        return False
    return scale == 1 or not chroma


def _load_draft(path: Path) -> PresetDraft | None:
    """The editable draft of a preset file, or ``None`` if the file is invalid."""
    try:
        MultiModelManifest.load(path)  # the server loader's shape rules
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        for item in raw["stages"]:
            _stage_file(path.parent, item["model"])
    except (OSError, ValueError, TypeError, KeyError):
        return None
    return PresetDraft._from_raw(raw, path)


def _stage_file(models_dir: Path, model: str) -> Path:
    """The path of a stage model, which must be a plain file name in ``models_dir``."""
    resolved = _resolve_stage_path(models_dir, model)  # rejects absolute and ".." paths
    if (
        any(ch in model for ch in "/\\\x00")
        or len(Path(model).parts) != 1
        or len(PureWindowsPath(model).parts) != 1
    ):
        raise ValueError(f"stage model must be a file directly in models_dir: {model!r}")
    return resolved


def _name_errors(name: object, model_stems: Iterable[str], other_presets: Iterable[str]) -> list[str]:
    if not isinstance(name, str) or not name.strip():
        return ["a name is required"]
    if (
        name != name.strip()
        or name.startswith(".")
        or name.endswith(".")
        or _UNSAFE_NAME_CHARS.search(name)
        or _WINDOWS_DEVICE_NAMES.match(name)
        or len((name + MULTI_MANIFEST_SUFFIX).encode("utf-8")) > _MAX_FILE_NAME_BYTES
    ):
        return [f"{name!r} is not a usable file name"]
    folded = name.casefold()
    for reserved in RESERVED_NAMES:
        if folded == reserved.casefold():
            return [f"{reserved} is a reserved name"]
    for stem in model_stems:
        if folded == stem.casefold():
            return [f"the name clashes with the model {stem}"]
    for other in other_presets:
        if folded == other.casefold():
            return [f"the name clashes with the preset {other}"]
    return []


def _semantic(draft: PresetDraft) -> tuple:
    """A draft's meaning for change detection: blank text equals absent text."""
    def text(value: object) -> object:
        return _optional_text(value) if isinstance(value, str) else value

    return (
        text(draft.description), draft.max_height, draft.max_width,
        [
            (s.model, s.channels, s.max_height, s.max_width, text(s.source), text(s.notes))
            for s in draft.stages
        ],
    )


def _limit_ok(value: object) -> bool:
    if value is DEFAULT or value is None:
        return True
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text.strip() else None


def _patch(raw: dict, updates: dict[str, object], order: Sequence[str]) -> dict:
    """``raw`` with ``updates`` applied, keeping its key order.

    A key set to ``_REMOVE`` is dropped; a key ``raw`` lacks is inserted
    before the first existing key that comes after it in ``order``.
    """
    items = [
        (key, updates.get(key, value))
        for key, value in raw.items()
        if updates.get(key, value) is not _REMOVE
    ]
    for key in order:
        if key in raw or key not in updates or updates[key] is _REMOVE:
            continue
        later = set(order[order.index(key) + 1:])
        at = next((i for i, (k, _) in enumerate(items) if k in later), len(items))
        items.insert(at, (key, updates[key]))
    return copy.deepcopy(dict(items))


def _rebase(draft: PresetDraft, content: dict, path: Path) -> None:
    """Point a written draft at what was written, normalizing its fields
    (e.g. blank text becomes absent) in place so callers' references stay valid."""
    fresh = PresetDraft._from_raw(content, path)
    draft.path, draft.raw = path, content
    for key in ("description", "max_height", "max_width"):
        setattr(draft, key, getattr(fresh, key))
    for stage, written in zip(draft.stages, fresh.stages):
        for key in _STAGE_KEY_ORDER:
            setattr(stage, key, getattr(written, key))
        stage.raw = written.raw


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _atomic_write_json(path: Path, content: dict) -> None:
    """Write ``content`` beside ``path`` and replace it in one step.

    The temporary name ends in ``.tmp`` so the server never globs a
    half-written preset.
    """
    text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".preset-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
