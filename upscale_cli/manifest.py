"""ONNX model manifest loading, default generation, and .multi.json chains."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Callable, Sequence

DEFAULT_MAX_HEIGHT = 2159  # inclusive ceiling: skip 4K (>= 2160) and UHD scope (>= 3840w)
MULTI_MANIFEST_SUFFIX = ".multi.json"
VALID_CHANNELS = ("rgb", "chroma")
VALID_CHANNEL_ORDERS = ("rgb", "bgr")

_SCALE_MARKER = re.compile(
    r"(?<!\d)(?:(?P<number_first>[1-9]\d*)x|x(?P<x_first>[1-9]\d*))(?!\d)",
    re.IGNORECASE,
)


def infer_scale_factor(model_path: str | Path) -> int:
    """Infer a scale marker such as ``3x`` or ``x4`` from a model name.

    Resolution-like strings (for example, ``1080x1920``) and convolution
    labels such as ``3x3`` are intentionally ignored. Models without a scale
    marker default to the project's most common scale, 2x.
    """
    match = _SCALE_MARKER.search(Path(model_path).stem)
    if match is None:
        return 2
    return int(match.group("number_first") or match.group("x_first"))


def is_multi_manifest(path: str | Path) -> bool:
    """True when ``path`` names a ``.multi.json`` multi-model preset."""
    return Path(path).name.lower().endswith(MULTI_MANIFEST_SUFFIX)


def multi_model_name(path: str | Path) -> str:
    """Stable model identifier for a ``.multi.json`` file (filename without suffix)."""
    name = Path(path).name
    if name.lower().endswith(MULTI_MANIFEST_SUFFIX):
        return name[: -len(MULTI_MANIFEST_SUFFIX)]
    return Path(path).stem


def _validate_positive_bound(value: object, field: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field} must be a positive integer or null, got {value!r}")
    return value


def _validate_channels(value: object) -> str:
    if not isinstance(value, str) or value not in VALID_CHANNELS:
        raise ValueError(f"channels must be one of {VALID_CHANNELS}, got {value!r}")
    return value


def _validate_channel_order(value: object) -> str:
    if not isinstance(value, str) or value not in VALID_CHANNEL_ORDERS:
        raise ValueError(f"channel_order must be one of {VALID_CHANNEL_ORDERS}, got {value!r}")
    return value


def _validate_value_range(value: object) -> tuple[float, float]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in value)
        or not all(abs(v) < math.inf for v in value)  # Python's JSON reads NaN and Infinity
        or value[0] == value[1]
    ):
        raise ValueError(f"value_range must be a list of two different numbers, got {value!r}")
    return tuple(value)


def derived_max_width(max_height: int | None, max_width: int | None = None) -> int | None:
    """Effective width ceiling.

    When ``max_width`` is omitted and ``max_height`` is set, derive the 16:9
    width equivalent (``round(max_height * 16 / 9)``) so scope crops such as
    3840x1600 (2.39:1 UHD) are guarded alongside 16:9 3840x2160.
    """
    if max_width is not None:
        return max_width
    if max_height is not None:
        return round(max_height * 16 / 9)
    return None


def exceeds_bounds(
    width: int,
    height: int,
    max_height: int | None,
    max_width: int | None = None,
) -> bool:
    """True when ``(width, height)`` exceeds the configured input ceiling."""
    if max_height is not None and height > max_height:
        return True
    eff_max_w = derived_max_width(max_height, max_width)
    if eff_max_w is not None and width > eff_max_w:
        return True
    return False


def _default_max_height(scale_factor: int | None) -> int | None:
    """1x restoration models do not enlarge frames, so default them to no cap."""
    return None if scale_factor == 1 else DEFAULT_MAX_HEIGHT


@dataclass
class ModelManifest:
    scale_factor: int | None = None
    channel_order: str = "rgb"
    value_range: tuple[float, float] = (0.0, 1.0)
    max_height: int | None = DEFAULT_MAX_HEIGHT
    max_width: int | None = None

    @classmethod
    def generated_for(cls, model_path: str | Path) -> "ModelManifest":
        scale = infer_scale_factor(model_path)
        return cls(scale_factor=scale, max_height=_default_max_height(scale))

    @classmethod
    def load(cls, model_path: str | Path) -> "ModelManifest":
        """Load a sidecar manifest, creating default metadata if absent.

        A read-only models directory does not prevent use of the inferred
        defaults; it only prevents the generated sidecar from being persisted.
        Existing manifests are never modified or replaced.
        """
        manifest_path = Path(model_path).with_suffix(".json")
        if manifest_path.exists():
            return cls._read(manifest_path)

        manifest = cls.generated_for(model_path)
        try:
            # Exclusive creation prevents concurrent server/worker startup from
            # replacing a sidecar that another process just wrote.
            with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(manifest.as_dict(), stream, indent=2)
                stream.write("\n")
        except FileExistsError:
            return cls._read(manifest_path)
        except OSError:
            pass
        return manifest

    @classmethod
    def _read(cls, manifest_path: Path) -> "ModelManifest":
        """Parse a sidecar. Raises ``OSError``, or ``ValueError`` naming the
        file and the field that is wrong."""
        try:
            return cls._parse(json.loads(manifest_path.read_text(encoding="utf-8-sig")))
        except ValueError as err:  # includes malformed JSON and bad UTF-8
            raise ValueError(f"manifest {manifest_path.name}: {err}") from err

    @classmethod
    def _parse(cls, data: object) -> "ModelManifest":
        if not isinstance(data, dict):
            raise ValueError("must be a JSON object")
        scale_factor = _validate_positive_bound(data.get("scale_factor"), "scale_factor")
        max_height = (
            _validate_positive_bound(data["max_height"], "max_height")
            if "max_height" in data
            else _default_max_height(scale_factor)
        )
        max_width = (
            _validate_positive_bound(data["max_width"], "max_width")
            if "max_width" in data
            else None
        )
        return cls(
            scale_factor=scale_factor,
            channel_order=_validate_channel_order(data.get("channel_order", "rgb")),
            value_range=_validate_value_range(data.get("value_range", (0.0, 1.0))),
            max_height=max_height,
            max_width=max_width,
        )

    def as_dict(self) -> dict:
        out = {
            "scale_factor": self.scale_factor,
            "channel_order": self.channel_order,
            "value_range": list(self.value_range),
            "max_height": self.max_height,
        }
        if self.max_width is not None:
            out["max_width"] = self.max_width
        return out


@dataclass(frozen=True)
class StageSpec:
    """One model entry inside a ``.multi.json`` preset."""

    model: str
    channels: str = "rgb"
    max_height: int | None = None
    has_max_height: bool = False
    max_width: int | None = None
    has_max_width: bool = False
    source: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class MultiModelManifest:
    """Server-side multi-model chain definition stored as ``<name>.multi.json``."""

    name: str
    stages: tuple[StageSpec, ...]
    description: str = ""
    max_height: int | None = DEFAULT_MAX_HEIGHT
    max_width: int | None = None
    path: Path | None = None

    @classmethod
    def load(cls, preset_path: str | Path) -> "MultiModelManifest":
        path = Path(preset_path)
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError(f"preset {path} must be a JSON object")

        raw_stages = data.get("stages")
        if not isinstance(raw_stages, list) or not raw_stages:
            raise ValueError(f"preset {path} must define a non-empty 'stages' list")

        stages: list[StageSpec] = []
        for idx, item in enumerate(raw_stages):
            if not isinstance(item, dict):
                raise ValueError(f"preset {path} stage[{idx}] must be an object")
            model = item.get("model")
            if not isinstance(model, str) or not model.strip():
                raise ValueError(f"preset {path} stage[{idx}] missing 'model' filename")
            channels = _validate_channels(item.get("channels", "rgb"))
            has_mh = "max_height" in item
            mh = _validate_positive_bound(item["max_height"], f"stage[{idx}].max_height") if has_mh else None
            has_mw = "max_width" in item
            mw = _validate_positive_bound(item["max_width"], f"stage[{idx}].max_width") if has_mw else None
            source = item.get("source")
            notes = item.get("notes")
            stages.append(StageSpec(
                model=model,
                channels=channels,
                max_height=mh,
                has_max_height=has_mh,
                max_width=mw,
                has_max_width=has_mw,
                source=str(source) if source is not None else None,
                notes=str(notes) if notes is not None else None,
            ))

        max_height = (
            _validate_positive_bound(data["max_height"], "max_height")
            if "max_height" in data
            else DEFAULT_MAX_HEIGHT
        )
        max_width = (
            _validate_positive_bound(data["max_width"], "max_width")
            if "max_width" in data
            else None
        )
        name = data.get("name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError(f"preset {path} 'name' must be a non-empty string")
        description = data.get("description", "")
        if not isinstance(description, str):
            raise ValueError(f"preset {path} 'description' must be a string")

        return cls(
            name=name or multi_model_name(path),
            stages=tuple(stages),
            description=description,
            max_height=max_height,
            max_width=max_width,
            path=path,
        )


@dataclass(frozen=True)
class ResolvedStage:
    """A concrete model stage ready for inference or resolution filtering."""

    model_path: Path
    manifest: ModelManifest
    channels: str = "rgb"
    max_height: int | None = DEFAULT_MAX_HEIGHT
    max_width: int | None = None
    source: str | None = None
    notes: str | None = None


class MissingStageModelsError(FileNotFoundError):
    """Raised when one or more ``.onnx`` files referenced by a ``.multi.json`` are absent."""

    def __init__(self, preset_path: Path, missing: list[tuple[str, str | None]]):
        self.preset_path = preset_path
        self.missing = missing
        parts = [
            f"{name} (source: {src})" if src else name
            for name, src in missing
        ]
        super().__init__(
            f"preset {preset_path.name} is missing model file(s): {', '.join(parts)}"
        )


def _resolve_stage_path(base_dir: Path, model_ref: str) -> Path:
    ref = Path(model_ref)
    win = PureWindowsPath(model_ref)
    if ref.is_absolute() or ref.anchor or ref.drive or win.drive or win.anchor:
        raise ValueError(f"stage model path must be relative to models_dir: {model_ref!r}")
    if ".." in ref.parts or ".." in win.parts:
        raise ValueError(f"stage model path escapes models_dir: {model_ref!r}")
    # Keep symlinks inside models_dir working (e.g. linked from another library)
    # instead of calling .resolve() on the target.
    return base_dir / ref


@dataclass(frozen=True)
class ModelSpec:
    """Unified representation of a single ``.onnx`` model or a ``.multi.json`` chain."""

    stages: tuple[ResolvedStage, ...]
    max_height: int | None = DEFAULT_MAX_HEIGHT
    max_width: int | None = None
    name: str = ""
    description: str = ""
    is_multi: bool = False

    @property
    def nominal_scale_factor(self) -> int:
        return combined_scale_factor(self.stages)


def load_model_spec(path: str | Path) -> ModelSpec:
    """Load either a single ``.onnx`` model or a ``.multi.json`` preset as a ``ModelSpec``."""
    model_path = Path(path)
    if not is_multi_manifest(model_path):
        manifest = ModelManifest.load(model_path)
        stage = ResolvedStage(
            model_path=model_path,
            manifest=manifest,
            channels="rgb",
            max_height=manifest.max_height,
            max_width=manifest.max_width,
        )
        return ModelSpec(
            stages=(stage,),
            max_height=manifest.max_height,
            max_width=manifest.max_width,
            name=model_path.stem,
            is_multi=False,
        )

    multi = MultiModelManifest.load(model_path)
    base_dir = model_path.parent
    missing: list[tuple[str, str | None]] = []
    stage_paths: list[Path] = []
    for spec in multi.stages:
        resolved = _resolve_stage_path(base_dir, spec.model)
        stage_paths.append(resolved)
        if not resolved.is_file():
            missing.append((spec.model, spec.source))
    if missing:
        raise MissingStageModelsError(model_path, missing)

    resolved_stages: list[ResolvedStage] = []
    for spec, resolved in zip(multi.stages, stage_paths):
        manifest = ModelManifest.load(resolved)
        scale = manifest.scale_factor
        if spec.channels == "chroma" and scale != 1:
            raise ValueError(
                f"preset {model_path.name}: stage {spec.model!r} uses channels='chroma' "
                f"which requires a 1x model (got scale_factor={scale!r})"
            )
        mh = spec.max_height if spec.has_max_height else manifest.max_height
        mw = spec.max_width if spec.has_max_width else manifest.max_width
        resolved_stages.append(ResolvedStage(
            model_path=resolved,
            manifest=manifest,
            channels=spec.channels,
            max_height=mh,
            max_width=mw,
            source=spec.source,
            notes=spec.notes,
        ))
    return ModelSpec(
        stages=tuple(resolved_stages),
        max_height=multi.max_height,
        max_width=multi.max_width,
        name=multi.name,
        description=multi.description,
        is_multi=True,
    )


def resolve_stages(
    spec_or_path: ModelSpec | str | Path,
    width: int,
    height: int,
    stage_filter: Callable[[ResolvedStage, int, int], bool] | None = None,
) -> list[ResolvedStage]:
    """Filter stages against ``(width, height)`` using unified ``max_height`` bounds.

    Works identically for single ``.onnx`` models and ``.multi.json`` presets:
    checks the top-level ceiling against ``(width, height)``, then walks each
    stage tracking the intermediate frame size as active stages scale it.
    Returns ``[]`` when no stages apply (caller should run passthrough).

    ``stage_filter(stage, cur_w, cur_h)``, when given, is asked about each
    stage that passed its bounds, with the frame size that stage would see;
    returning False skips the stage (the frame size is left unchanged).
    """
    spec = spec_or_path if isinstance(spec_or_path, ModelSpec) else load_model_spec(spec_or_path)
    if exceeds_bounds(width, height, spec.max_height, spec.max_width):
        return []
    active: list[ResolvedStage] = []
    cur_w, cur_h = width, height
    for stage in spec.stages:
        if exceeds_bounds(cur_w, cur_h, stage.max_height, stage.max_width):
            continue
        if stage_filter is not None and not stage_filter(stage, cur_w, cur_h):
            continue
        active.append(stage)
        scale = stage.manifest.scale_factor or 1
        cur_w *= scale
        cur_h *= scale
    return active


def combined_scale_factor(stages: Sequence[ResolvedStage]) -> int:
    """Product of ``scale_factor`` across ``stages`` (``1`` when empty)."""
    scale = 1
    for stage in stages:
        scale *= stage.manifest.scale_factor or 1
    return scale
