"""Tests for the Auto virtual preset core (upscale_cli.auto_config): the
auto.json table, its editing operations, range lookup and screen-based chain
trimming. Synthetic models only; no inference and no onnx."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from upscale_cli.auto_config import (
    AUTO_MODEL_NAME,
    INVALID_MESSAGE,
    AutoConfig,
    AutoConfigError,
    AutoRange,
    auto_config_path,
    auto_status,
    equivalent_height,
    load_auto_config,
    lookup_range,
    select_auto_chain,
    set_range,
    trim_stages,
    unset_range,
    validate_auto_config,
    write_auto_config,
)
from upscale_cli.manifest import load_model_spec

# The owner's reference table (Auto design, "Reference behaviour").
REFERENCE = AutoConfig((
    AutoRange(479, "SD_ABC"),
    AutoRange(720, "HD_DE"),
    AutoRange(1440, "FH"),
    AutoRange(None, "passthrough"),
))


def _model(models: Path, name: str, scale: int, **sidecar) -> None:
    (models / f"{name}.onnx").touch()
    (models / f"{name}.json").write_text(
        json.dumps({"scale_factor": scale, **sidecar}), encoding="utf-8",
    )


def _preset(models: Path, name: str, stages: list, **top) -> Path:
    path = models / f"{name}.multi.json"
    path.write_text(json.dumps({
        "stages": [s if isinstance(s, dict) else {"model": f"{s}.onnx"} for s in stages],
        **top,
    }), encoding="utf-8")
    return path


@pytest.fixture
def models(tmp_path: Path) -> Path:
    for name in "ABCDEF":
        _model(tmp_path, name, 2)
    _model(tmp_path, "H", 1)
    _preset(tmp_path, "SD_ABC", ["A", "B", "C"])
    _preset(tmp_path, "HD_DE", ["D", "E"])
    _preset(tmp_path, "FH", ["F", "H"])
    return tmp_path


def _paths(models: Path) -> dict[str, Path]:
    out = {p.stem: p for p in models.glob("*.onnx")}
    out.update({p.name[: -len(".multi.json")]: p for p in models.glob("*.multi.json")})
    return out


def _names(stages) -> list[str]:
    return [s.model_path.stem for s in stages]


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    ("display", "source", "expected"),
    [
        ((1280, 720), (640, 360), ["A"]),
        ((1920, 1080), (640, 360), ["A", "B"]),
        ((3840, 2160), (640, 360), ["A", "B", "C"]),
        ((1280, 720), (1280, 720), []),
        ((1280, 720), (1920, 1080), ["H"]),
        ((2560, 1440), (1920, 1080), ["F", "H"]),
        ((2560, 1440), (2560, 1440), ["H"]),
    ],
)
def test_owner_reference_scenarios(models, display, source, expected):
    selection = select_auto_chain(REFERENCE, _paths(models), *source, display)
    assert _names(selection.stages) == expected
    # None of the owner's scenarios is emptied by preset bounds.
    assert selection.skipped_by_bounds is False


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    ("source", "sar", "equivalent", "range_max"),
    [
        ((1920, 800), None, 1080, 1080),       # scope crop counts by width
        ((1440, 1080), None, 1080, 1080),      # 4:3 counts by height
        ((720, 480), Fraction(32, 27), 480, 480),  # anamorphic 16:9 DVD
        ((720, 480), Fraction(8, 9), 480, 480),    # 4:3 DVD keeps its height
        ((852, 478), None, 479, 479),          # width rounds to 479: the bound is inclusive
        ((854, 480), None, 480, 480),
        ((856, 482), None, 482, 720),          # one line past a bound moves up
        ((3840, 2160), None, 2160, None),      # the final "above" range
    ],
)
def test_range_lookup_uses_displayed_16_9_equivalent_height(source, sar, equivalent, range_max):
    table = AutoConfig((
        AutoRange(479, "SD"), AutoRange(480, "DVD"), AutoRange(720, "HD"),
        AutoRange(1080, "FHD"), AutoRange(None, "passthrough"),
    ))
    assert equivalent_height(*source, sar) == equivalent
    assert lookup_range(table, *source, sar).max_height == range_max


# Bugs caught: 0, False positives: 0
def test_cover_keeps_stages_fit_drops_on_non_16_9_source(models):
    spec = load_model_spec(models / "HD_DE.multi.json")
    # 2.4:1 source on a 16:9 screen: fit is already 1:1 wide, cover still
    # has to enlarge it 1.35x to fill the height.
    fit = trim_stages(spec, 1920, 800, (1920, 1080), "fit")
    cover = trim_stages(spec, 1920, 800, (1920, 1080), "cover")
    assert _names(fit.stages) == []
    assert fit.skipped_by_bounds is False
    assert _names(cover.stages) == ["D"]


# Bugs caught: 0, False positives: 0
def test_anamorphic_source_trims_by_displayed_shape(models):
    spec = load_model_spec(models / "HD_DE.multi.json")
    # 16:9 DVD displays 853x480: it already fills 800 wide, though 720
    # stored pixels would not.
    assert _names(trim_stages(spec, 720, 480, (800, 600), "fit", Fraction(32, 27)).stages) == []
    assert _names(trim_stages(spec, 720, 480, (800, 600), "fit").stages) == ["D"]
    # 4:3 DVD displays 640x480: it still needs enlarging to fill 680x520,
    # though 720 stored pixels would not.
    assert _names(trim_stages(spec, 720, 480, (680, 520), "fit", Fraction(8, 9)).stages) == ["D"]
    assert _names(trim_stages(spec, 720, 480, (680, 520), "fit").stages) == []


# Bugs caught: 0, False positives: 0
def test_preset_bounds_still_apply_and_flag_only_bounds_emptying(models):
    _preset(models, "Capped", ["D", "E"], max_height=720)
    capped = load_model_spec(models / "Capped.multi.json")
    # Preset ceiling empties the chain even though the screen wants 2x.
    bounded = trim_stages(capped, 1920, 1080, (3840, 2160))
    assert bounded.stages == [] and bounded.skipped_by_bounds is True
    # The screen trim emptying the chain is not a bounds skip.
    trimmed = trim_stages(capped, 1280, 720, (1280, 720))
    assert trimmed.stages == [] and trimmed.skipped_by_bounds is False

    # A stage bound blocks a stage the screen would still want.
    _preset(models, "StageCap", ["A", {"model": "B.onnx", "max_height": 719}])
    stage_cap = load_model_spec(models / "StageCap.multi.json")
    assert _names(trim_stages(stage_cap, 640, 360, (3840, 2160)).stages) == ["A"]

    # Under Auto, a passthrough range is not a bounds skip either.
    selection = select_auto_chain(REFERENCE, _paths(models), 3840, 2160, (3840, 2160))
    assert selection.range.model == "passthrough"
    assert selection.stages == [] and selection.skipped_by_bounds is False


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("name", ["elsewhere/Wrong", "x" * 300])
def test_a_range_that_names_no_model_of_the_folder_is_only_missing(models, name):
    elsewhere = models / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "Wrong.onnx").touch()
    (elsewhere / "Wrong.json").write_text("{broken", encoding="utf-8")
    table = AutoConfig((AutoRange(None, name),))
    [message] = validate_auto_config(table, set(_paths(models)), models)
    assert message.endswith(f"which was not found in {models}")


# Bugs caught: 0, False positives: 0
def test_missing_models_name_range_and_model_and_file_states(models):
    available = set(_paths(models))
    table = AutoConfig((
        AutoRange(479, "SD_ABC"), AutoRange(1440, "Gone"), AutoRange(None, "AlsoGone"),
    ))
    assert validate_auto_config(table, available, models) == [
        f"Auto disabled: the range up to 1440 lines uses 'Gone', which was not found in {models}",
        f"Auto disabled: the range above 1440 lines uses 'AlsoGone', which was not found in {models}",
    ]
    only_above = AutoConfig((AutoRange(None, "Gone"),))
    [message] = validate_auto_config(only_above, available, models)
    assert "'Gone'" in message and str(models) in message

    assert auto_status(models, available).state == "not_configured"
    write_auto_config(models, table)
    status = auto_status(models, available)
    assert status.state == "missing_models" and not status.enabled
    assert status.config == table and len(status.messages) == 2
    write_auto_config(models, REFERENCE)
    status = auto_status(models, available)
    assert status.enabled and status.config == REFERENCE and status.messages == ()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        json.dumps({}),
        json.dumps({"ranges": []}),
        json.dumps({"ranges": [{"max_height": 720}]}),
        json.dumps({"ranges": [{"max_height": 720, "model": "FH"}]}),          # no "above"
        json.dumps({"ranges": [{"max_height": None, "model": "FH"},
                               {"max_height": None, "model": "FH"}]}),         # two "above"
        json.dumps({"ranges": [{"max_height": 1440, "model": "FH"},
                               {"max_height": 720, "model": "HD_DE"},
                               {"max_height": None, "model": "passthrough"}]}),  # unordered
        json.dumps({"ranges": [{"max_height": 720, "model": "HD_DE"},
                               {"max_height": 720, "model": "FH"},
                               {"max_height": None, "model": "passthrough"}]}),  # duplicate bound
        json.dumps({"ranges": [{"max_height": 0, "model": "FH"},
                               {"max_height": None, "model": "passthrough"}]}),
        json.dumps({"ranges": [{"max_height": "720", "model": "FH"},
                               {"max_height": None, "model": "passthrough"}]}),
        json.dumps({"ranges": [{"max_height": True, "model": "FH"},
                               {"max_height": None, "model": "passthrough"}]}),
        json.dumps({"ranges": [{"max_height": None, "model": AUTO_MODEL_NAME}]}),
        json.dumps({"ranges": [{"max_height": None, "model": ""}]}),
        # An invalid table whose model is also missing is still only "invalid".
        json.dumps({"ranges": [{"max_height": 720, "model": "Gone"}]}),
    ],
)
def test_every_other_problem_yields_only_the_generic_message(models, content):
    auto_config_path(models).write_text(content, encoding="utf-8")
    status = auto_status(models, set(_paths(models)))
    assert status.state == "invalid" and status.config is None
    assert status.messages == (INVALID_MESSAGE,)
    with pytest.raises(AutoConfigError):
        load_auto_config(models)


# Bugs caught: 0, False positives: 0
def test_malformed_in_memory_table_yields_only_the_generic_message(models):
    unordered = AutoConfig((AutoRange(720, "Gone"), AutoRange(480, "FH"), AutoRange(None, "passthrough")))
    assert validate_auto_config(unordered, set(_paths(models)), models) == [INVALID_MESSAGE]


# Bugs caught: 0, False positives: 0
def test_editing_operations_keep_a_valid_ordered_table():
    table = set_range(AutoConfig(), 720, "HD_DE")
    # The first bounded range also creates the catch-all.
    assert table.ranges == (AutoRange(720, "HD_DE"), AutoRange(None, "passthrough"))
    table = set_range(table, "1440", "FH")
    table = set_range(table, 479, "SD_ABC")
    table = set_range(table, "above", "Big")
    assert [r.max_height for r in table.ranges] == [479, 720, 1440, None]
    # Replacing a range keeps its place.
    table = set_range(table, 720, "Other")
    assert table.ranges[1] == AutoRange(720, "Other")
    assert table.ranges[-1] == AutoRange(None, "Big")

    # "above" cannot be removed while bounded ranges exist; it resets.
    table = unset_range(table, "above")
    assert table.ranges[-1] == AutoRange(None, "passthrough")
    table = unset_range(table, 720)
    assert [r.max_height for r in table.ranges] == [479, 1440, None]
    table = unset_range(unset_range(table, 479), 1440)
    assert table.ranges == (AutoRange(None, "passthrough"),)  # "above" alone is valid
    assert unset_range(table, "above") == AutoConfig()

    # "above" on an empty table makes an above-only table.
    assert set_range(AutoConfig(), "above", "FH").ranges == (AutoRange(None, "FH"),)

    for bad in (
        lambda: set_range(table, 720, AUTO_MODEL_NAME),
        lambda: set_range(table, 720, ""),
        lambda: set_range(table, 0, "FH"),
        lambda: set_range(table, "lots", "FH"),
        lambda: unset_range(table, 999),
        lambda: unset_range(AutoConfig(), "above"),
    ):
        with pytest.raises(AutoConfigError):
            bad()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    "malformed",
    [
        AutoConfig((AutoRange(720, "A"),)),                                       # no "above"
        AutoConfig((AutoRange(None, "A"), AutoRange(720, "B"))),                  # "above" first
        AutoConfig((AutoRange(720, "A"), AutoRange(480, "B"), AutoRange(None, "C"))),  # unordered
    ],
)
def test_editing_a_malformed_table_raises_instead_of_guessing(malformed):
    for edit in (
        lambda: set_range(malformed, 600, "X"),
        lambda: set_range(malformed, "above", "X"),
        lambda: unset_range(malformed, "above"),
        lambda: unset_range(malformed, 720),
    ):
        with pytest.raises(AutoConfigError):
            edit()


# Bugs caught: 0, False positives: 0
def test_bad_bounds_and_selection_arguments_raise_clear_errors(models):
    with pytest.raises(AutoConfigError):
        set_range(AutoConfig(), "\u00b2", "FH")  # a Unicode digit int() refuses
    spec = load_model_spec(models / "HD_DE.multi.json")
    for bad in (
        lambda: trim_stages(spec, 1280, 720, (1920, 1080), "stretch"),
        lambda: trim_stages(spec, 1280, 720, (0, 1080)),
        lambda: trim_stages(spec, 0, 720, (1920, 1080)),
        lambda: lookup_range(REFERENCE, 1280, -1),
    ):
        with pytest.raises(ValueError):
            bad()


# Bugs caught: 0, False positives: 0
def test_writer_round_trips_refuses_invalid_and_deletes_empty(models, monkeypatch):
    path = auto_config_path(models)
    write_auto_config(models, REFERENCE)
    assert load_auto_config(models) == REFERENCE
    before = path.read_bytes()

    bad = AutoConfig((AutoRange(720, "FH"),))
    with pytest.raises(AutoConfigError):
        write_auto_config(models, bad)
    assert path.read_bytes() == before

    # A write that fails before the swap leaves the old file and no temp file.
    def broken_replace(src, dst):
        raise OSError("disk full")
    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(OSError):
        write_auto_config(models, set_range(REFERENCE, 2000, "FH"))
    monkeypatch.undo()
    assert path.read_bytes() == before
    assert sorted(p.name for p in models.iterdir() if "auto" in p.name) == ["auto.json"]

    write_auto_config(models, AutoConfig())
    assert not path.exists()
    write_auto_config(models, AutoConfig())  # already absent: still fine
    assert load_auto_config(models) is None


# Bugs caught: 0, False positives: 0
def test_module_imports_no_qt_aiohttp_or_onnx():
    code = (
        "import sys, upscale_cli.auto_config; "
        "print([m for m in ('PySide6', 'aiohttp', 'onnx', 'onnxruntime') if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert out.stdout.strip() == "[]"
