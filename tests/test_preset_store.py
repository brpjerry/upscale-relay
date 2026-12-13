"""Preset editing core (upscale_cli.preset_store): listing states, validation,
patch-saving, rename/duplicate/delete and the GUI's batch save."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from relay_server.server import discover_models
from upscale_cli.manifest import load_model_spec
from upscale_cli.preset_store import (
    DEFAULT,
    INVALID_PRESET_FILE,
    PresetDraft,
    PresetError,
    PresetState,
    PresetStore,
    StageDraft,
    default_models_dir,
    parse_limit,
)

ROOT = Path(__file__).resolve().parents[1]

UP2 = "2x_Up.onnx"
UP4 = "4x_Big.onnx"
CLEAN1 = "1x_Clean.onnx"


@pytest.fixture
def models(tmp_path):
    for name in (UP2, UP4, CLEAN1):
        (tmp_path / name).touch()
    return tmp_path


def _write(path: Path, data) -> Path:
    text = data if isinstance(data, str) else json.dumps(data, indent=2)
    path.write_text(text, encoding="utf-8")
    return path


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rich_preset(models: Path) -> Path:
    return _write(models / "Rich.multi.json", {
        "name": "Rich label",
        "description": "old",
        "max_height": 1080,
        "max_width": 2000,
        "future_key": {"keep": [1, 2]},
        "stages": [
            {"model": CLEAN1, "channels": "chroma", "max_height": None,
             "source": "https://example.invalid/clean", "notes": "n1", "weights_sha": "abc"},
            {"model": UP2, "max_width": 1500},
        ],
    })


def _sidecars(models: Path) -> set[str]:
    return {p.name for p in models.glob("*.json") if not p.name.endswith(".multi.json")}


# Bugs caught: 0, False positives: 0
def test_editing_description_patches_only_that_field(models):
    path = _rich_preset(models)
    before = _read(path)
    store = PresetStore(models)

    draft = store.load("Rich")
    draft.description = "new"
    result = store.save(draft)

    assert (result.name, result.action, result.errors) == ("Rich", "updated", ())
    after = _read(path)
    expected = dict(before, description="new")
    del expected["name"]  # the in-file label is dropped on save
    assert after == expected
    assert list(after) == [k for k in before if k != "name"]  # key order kept


# Bugs caught: 0, False positives: 0
def test_unmodified_presets_are_never_rewritten(models):
    rich = _rich_preset(models)
    other = _write(models / "Other.multi.json", '{"name": "x", "stages": [{"model": "2x_Up.onnx"}]}')
    rich_bytes, other_bytes = rich.read_bytes(), other.read_bytes()
    store = PresetStore(models)

    untouched = store.load("Rich")
    reverted = store.load("Other")
    reverted.description = "temp"
    reverted.description = ""
    results = store.save_changes([untouched, reverted])

    assert [r.action for r in results] == ["unchanged", "unchanged"]
    assert rich.read_bytes() == rich_bytes
    assert other.read_bytes() == other_bytes


# Bugs caught: 0, False positives: 0
def test_limits_round_trip_all_three_states(models):
    path = _rich_preset(models)
    store = PresetStore(models)

    draft = store.load("Rich")
    assert (draft.max_height, draft.max_width) == (1080, 2000)
    assert draft.stages[0].max_height is None and draft.stages[0].max_width is DEFAULT
    draft.max_height = DEFAULT
    draft.max_width = None
    draft.stages[0].max_height = DEFAULT
    draft.stages[1].max_height = 720
    assert store.save(draft).action == "updated"

    data = _read(path)
    assert "max_height" not in data and data["max_width"] is None
    assert "max_height" not in data["stages"][0]
    assert data["stages"][1] == {"model": UP2, "max_height": 720, "max_width": 1500}
    reloaded = store.load("Rich")
    assert (reloaded.max_height, reloaded.max_width) == (DEFAULT, None)
    assert reloaded.stages[1].max_height == 720


# Bugs caught: 0, False positives: 0
def test_stage_edits_keep_unknown_stage_keys_and_server_accepts_result(models):
    path = _rich_preset(models)
    store = PresetStore(models)

    draft = store.load("Rich")
    draft.stages.reverse()
    draft.stages[1].notes = ""  # cleared text fields are dropped, not written empty
    draft.stages.append(StageDraft(model=UP4, max_height=1440, source="https://example.invalid/big"))
    assert store.save(draft).action == "updated"

    stages = _read(path)["stages"]
    assert stages[0] == {"model": UP2, "max_width": 1500}
    assert stages[1] == {"model": CLEAN1, "channels": "chroma", "max_height": None,
                         "source": "https://example.invalid/clean", "weights_sha": "abc"}
    assert stages[2] == {"model": UP4, "max_height": 1440, "source": "https://example.invalid/big"}
    spec = load_model_spec(path)
    assert [s.model_path.name for s in spec.stages] == [UP2, CLEAN1, UP4]
    assert "Rich" in discover_models(str(models))


# Bugs caught: 0, False positives: 0
def test_create_writes_a_minimal_preset_the_server_advertises(models):
    store = PresetStore(models)
    draft = PresetDraft(name="Fresh", stages=[
        StageDraft(model=CLEAN1, channels="chroma"),
        StageDraft(model=UP2, max_height=720),
    ], description="two stages")

    result = store.save(draft)

    assert result.action == "created"
    assert _read(models / "Fresh.multi.json") == {
        "description": "two stages",
        "stages": [{"model": CLEAN1, "channels": "chroma"}, {"model": UP2, "max_height": 720}],
    }
    assert discover_models(str(models))["Fresh"]["multi"] is True
    assert draft.path == models / "Fresh.multi.json" and not draft.is_modified
    assert not list(models.glob("*.tmp"))


# Bugs caught: 0, False positives: 0
def test_blank_text_is_written_as_absent_and_resaves_unchanged(models):
    store = PresetStore(models)
    draft = PresetDraft(name="Blank", description="   ",
                        stages=[StageDraft(model=UP2, source=" ", notes="")])

    assert store.save(draft).action == "created"
    assert _read(models / "Blank.multi.json") == {"stages": [{"model": UP2}]}
    assert store.save(draft).action == "unchanged"


# Bugs caught: 0, False positives: 0
def test_listing_states(models):
    _rich_preset(models)
    _write(models / "Missing.multi.json", {"stages": [{"model": UP2}, {"model": "gone.onnx"}]})
    _write(models / "BadJson.multi.json", "{not json")
    _write(models / "Shape.multi.json", {"stages": []})
    _write(models / "Sub.multi.json", {"stages": [{"model": "sub/2x_Up.onnx"}]})
    _write(models / "Escape.multi.json", {"stages": [{"model": "../2x_Up.onnx"}]})
    _write(models / "2X_UP.multi.json", {"stages": [{"model": UP2}]})  # clashes with 2x_Up.onnx
    _write(models / "auto.multi.json", {"stages": [{"model": UP2}]})

    entries = {e.name: e for e in PresetStore(models).list_presets()}

    assert entries["Rich"].state is PresetState.OK and entries["Rich"].message == ""
    missing = entries["Missing"]
    assert missing.state is PresetState.MISSING and missing.editable
    assert missing.missing == ("gone.onnx",)
    assert missing.message == "missing model: gone.onnx"
    for name in ("BadJson", "Shape", "Sub", "Escape", "2X_UP", "auto"):
        entry = entries[name]
        assert entry.state is PresetState.INVALID, name
        assert entry.message == INVALID_PRESET_FILE
        assert entry.draft is None and not entry.editable


# Bugs caught: 0, False positives: 0
def test_missing_model_preset_can_be_edited_renamed_duplicated_and_deleted(models):
    path = _write(models / "Missing.multi.json",
                  {"name": "label", "stages": [{"model": "gone.onnx", "source": "https://x.invalid"}]})
    store = PresetStore(models)

    draft = store.load("Missing")
    draft.description = "waiting for weights"
    assert store.validate(draft) == []
    assert store.save(draft).action == "updated"
    assert _read(path) == {"description": "waiting for weights",
                           "stages": [{"model": "gone.onnx", "source": "https://x.invalid"}]}

    assert store.duplicate("Missing", "Copy").action == "created"
    assert store.rename("Missing", "Renamed").action == "renamed"
    assert store.delete("Copy").action == "deleted"
    assert {e.name: e.state for e in store.list_presets()} == {"Renamed": PresetState.MISSING}


# Bugs caught: 0, False positives: 0
def test_invalid_preset_supports_delete_only(models):
    path = _write(models / "Broken.multi.json", "{not json")
    store = PresetStore(models)

    with pytest.raises(PresetError):
        store.load("Broken")
    with pytest.raises(PresetError):
        store.rename("Broken", "Fixed")
    with pytest.raises(PresetError):
        store.duplicate("Broken", "Copy")
    assert store.delete("Broken").action == "deleted"
    assert not path.exists()


def _validate_name(store: PresetStore, name: str) -> list[str]:
    return store.validate(PresetDraft(name=name, stages=[StageDraft(model=UP2)]))


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("name", ["", "   ", " lead", "trail ", "a/b", "a\\b", "a:b", "a*b",
                                  "a?b", 'a"b', "a<b", "a|b", "tab\tname", ".hidden", "dot.",
                                  "CON", "nul", "com1", "LPT9.x", "x" * 250])
def test_unusable_names_are_refused(models, name):
    assert _validate_name(PresetStore(models), name)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("name", ["Auto", "auto", "AUTO", "passthrough", "Passthrough"])
def test_reserved_names_are_refused_case_insensitively(models, name):
    assert _validate_name(PresetStore(models), name)


# Bugs caught: 0, False positives: 0
def test_name_clashes_are_case_insensitive(models):
    _write(models / "Taken.multi.json", {"stages": [{"model": UP2}]})
    store = PresetStore(models)

    assert _validate_name(store, "2X_UP")  # model stem
    assert _validate_name(store, "taken")  # other preset
    assert _validate_name(store, "SD Anime - Grain (v2)") == []
    own = store.load("Taken")
    own.name = "TAKEN"  # a case-only rename does not clash with itself
    assert store.validate(own) == []


# Bugs caught: 0, False positives: 0
def test_stage_rules(models):
    store = PresetStore(models)

    def errors(*stages, **fields):
        return store.validate(PresetDraft(name="P", stages=list(stages), **fields))

    assert errors() == ["a preset needs at least one stage"]
    assert errors(StageDraft(model=CLEAN1, channels="chroma")) == []
    assert errors(StageDraft(model=UP2, channels="chroma"))  # chroma needs a 1x model
    assert errors(StageDraft(model=UP2, channels="luma"))
    assert errors(StageDraft(model="absent.onnx"))  # a new stage must use an existing file
    assert errors(StageDraft(model="sub/2x_Up.onnx"))
    assert errors(StageDraft(model=""))
    for bad in (0, -5, True, 2.5, "720"):
        assert errors(StageDraft(model=UP2, max_height=bad)), bad
        assert errors(StageDraft(model=UP2, max_width=bad)), bad
        assert errors(StageDraft(model=UP2), max_height=bad), bad
        assert errors(StageDraft(model=UP2), max_width=bad), bad
    for good in (DEFAULT, None, 1, 2159):
        assert errors(StageDraft(model=UP2, max_height=good), max_width=good) == []


# Bugs caught: 0, False positives: 0
def test_chroma_rule_reads_the_sidecar_scale(models):
    (models / "Restore.onnx").touch()  # no scale marker: inferred 2x
    _write(models / "Restore.json", {"scale_factor": 1})
    store = PresetStore(models)

    assert store.validate(PresetDraft(name="P", stages=[StageDraft(model="Restore.onnx", channels="chroma")])) == []
    _write(models / "Restore.json", {"scale_factor": 2})
    assert store.validate(PresetDraft(name="P", stages=[StageDraft(model="Restore.onnx", channels="chroma")]))


# Bugs caught: 0, False positives: 0
def test_changing_a_stage_model_to_an_absent_file_is_refused(models):
    _write(models / "Missing.multi.json", {"stages": [{"model": "gone.onnx"}, {"model": UP2}]})
    store = PresetStore(models)

    draft = store.load("Missing")
    assert store.validate(draft) == []  # the already-missing model is only a warning
    draft.stages[1].model = "also-gone.onnx"
    assert store.validate(draft) == ["stage 2: model file not found: also-gone.onnx"]
    draft.stages[1].model = UP4
    assert store.validate(draft) == []
    result = store.save(PresetDraft(name="New", stages=[StageDraft(model="absent.onnx")]))
    assert result.action == "skipped" and not (models / "New.multi.json").exists()


# Bugs caught: 0, False positives: 0
def test_rename_moves_the_file_and_refuses_an_existing_target(models):
    rich = _rich_preset(models)
    taken = _write(models / "Taken.multi.json", {"stages": [{"model": UP2}]})
    taken_bytes = taken.read_bytes()
    store = PresetStore(models)

    refused = store.rename("Rich", "Taken")
    assert refused.action == "skipped" and refused.errors
    assert rich.exists() and taken.read_bytes() == taken_bytes

    assert store.rename("Rich", "Renamed").action == "renamed"
    assert not rich.exists()
    data = _read(models / "Renamed.multi.json")
    assert "name" not in data and data["future_key"] == {"keep": [1, 2]}


# Bugs caught: 0, False positives: 0
def test_rename_refuses_a_target_file_that_appeared_after_loading(models):
    _rich_preset(models)
    store = PresetStore(models)
    draft = store.load("Rich")
    draft.name = "Late"
    _write(models / "Late.multi.json", {"stages": [{"model": UP4}]})

    result = store.save(draft)

    assert result.action == "skipped"
    assert _read(models / "Late.multi.json") == {"stages": [{"model": UP4}]}
    assert (models / "Rich.multi.json").exists()


# Bugs caught: 0, False positives: 0
def test_case_only_rename_keeps_one_file(models):
    _rich_preset(models)
    store = PresetStore(models)

    assert store.rename("Rich", "RICH").action == "renamed"
    assert [p.name for p in models.glob("*.multi.json")] == ["RICH.multi.json"]


# Bugs caught: 0, False positives: 0
def test_duplicate_copies_everything_but_the_label(models):
    rich = _rich_preset(models)
    rich_bytes = rich.read_bytes()
    store = PresetStore(models)

    assert store.duplicate("Rich", "Copy").action == "created"
    assert store.duplicate("Rich", "copy").action == "skipped"  # case-insensitive clash
    expected = _read(rich)
    del expected["name"]
    assert _read(models / "Copy.multi.json") == expected
    assert rich.read_bytes() == rich_bytes


# Bugs caught: 0, False positives: 0
def test_delete_removes_only_the_preset_file(models):
    _rich_preset(models)
    _write(models / "2x_Up.json", {"scale_factor": 2})
    before = {p.name for p in models.iterdir()}
    store = PresetStore(models)

    assert store.delete("Rich").action == "deleted"
    assert {p.name for p in models.iterdir()} == before - {"Rich.multi.json"}
    assert store.delete("Rich").action == "skipped"


# Bugs caught: 0, False positives: 0
def test_batch_save_writes_valid_items_and_reports_skipped_ones(models):
    _rich_preset(models)
    keep = _write(models / "Keep.multi.json", {"name": "k", "stages": [{"model": UP2}]})
    _write(models / "Gone.multi.json", {"stages": [{"model": UP2}]})
    _write(models / "Broken.multi.json", "{not json")
    keep_bytes = keep.read_bytes()
    store = PresetStore(models)

    edited = store.load("Rich")
    edited.description = "edited"
    bad = store.load("Rich").copy_as("Bad")
    bad.stages[0].channels = "chroma"
    bad.stages[0].model = UP4  # chroma on a 4x model: invalid, must be skipped
    renamed = store.load("Gone")
    renamed.name = "Moved"
    created = PresetDraft(name="Made", stages=[StageDraft(model=UP4)])

    results = store.save_changes([edited, bad, renamed, created], deletes=["Broken"])

    assert [(r.name, r.action) for r in results] == [
        ("Broken", "deleted"), ("Rich", "updated"), ("Bad", "skipped"),
        ("Moved", "renamed"), ("Made", "created"),
    ]
    assert results[2].errors and not results[2].written
    assert all(r.written for i, r in enumerate(results) if i != 2)
    assert sorted(p.name for p in models.glob("*.multi.json")) == [
        "Keep.multi.json", "Made.multi.json", "Moved.multi.json", "Rich.multi.json",
    ]
    assert _read(models / "Rich.multi.json")["description"] == "edited"
    assert keep.read_bytes() == keep_bytes
    # Written drafts are rebased, so saving again changes nothing.
    assert [r.action for r in store.save_changes([edited, renamed, created])] == ["unchanged"] * 3


# Bugs caught: 0, False positives: 0
def test_batch_save_validates_names_against_the_pending_state(models):
    _write(models / "Old.multi.json", {"stages": [{"model": UP2}]})
    store = PresetStore(models)

    # Deleting "Old" frees its name for a new preset in the same save.
    replacement = PresetDraft(name="old", stages=[StageDraft(model=UP4)])
    assert [r.action for r in store.save_changes([replacement], deletes=["Old"])] == ["deleted", "created"]

    # Two pending presets may not share a name.
    a = PresetDraft(name="Same", stages=[StageDraft(model=UP2)])
    b = PresetDraft(name="SAME", stages=[StageDraft(model=UP2)])
    assert [r.action for r in store.save_changes([a, b])] == ["skipped", "skipped"]


# Bugs caught: 0, False positives: 0
def test_scale_display_never_creates_sidecars(models):
    _write(models / "4x_Big.json", {"scale_factor": 3})  # sidecar wins over the name
    _write(models / "Missing.multi.json", {"stages": [{"model": UP2}, {"model": "gone.onnx"}]})
    before = _sidecars(models)
    store = PresetStore(models)

    scales = {m.file: m.scale for m in store.list_models()}
    store.list_presets()
    store.validate(store.load("Missing"))
    store.validate(PresetDraft(name="P", stages=[StageDraft(model=CLEAN1, channels="chroma")]))

    assert scales == {CLEAN1: 1, UP2: 2, UP4: 3}
    assert [m.name for m in store.list_models()] == ["1x_Clean", "2x_Up", "4x_Big"]
    assert store.model_scale(UP2) == 2 and store.model_scale("gone.onnx") is None
    assert _sidecars(models) == before


# Bugs caught: 0, False positives: 0
def test_parse_limit():
    assert parse_limit("default") is DEFAULT
    assert parse_limit("None") is None
    assert parse_limit(" 720 ") == 720
    for bad in ("0", "-1", "1.5", "abc", "", "\u00b2"):
        with pytest.raises(ValueError):
            parse_limit(bad)


# Bugs caught: 0, False positives: 0
def test_default_models_dir_without_qt(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    monkeypatch.setattr(sys, "platform", "linux")
    assert default_models_dir() == str(tmp_path / ".local/share/upscale-relay/models")
    monkeypatch.setattr(sys, "platform", "win32")
    assert default_models_dir() == "models"


# Bugs caught: 0, False positives: 0
def test_core_imports_without_qt_onnxruntime_or_relay_server():
    code = (
        "import sys, upscale_cli.preset_store\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('PySide6', 'onnxruntime', 'onnx', 'relay_server')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True)


# Bugs caught: 0, False positives: 0
def test_batch_save_applies_chained_renames_and_refuses_swaps(models):
    for name in ("A", "B", "Draft", "Final"):
        _write(models / f"{name}.multi.json", {"description": name, "stages": [{"model": UP2}]})
    store = PresetStore(models)

    draft, final = store.load("Draft"), store.load("Final")
    draft.name, final.name = "Final", "Archive"
    assert [r.action for r in store.save_changes([draft, final])] == ["renamed", "renamed"]
    assert _read(models / "Final.multi.json")["description"] == "Draft"
    assert _read(models / "Archive.multi.json")["description"] == "Final"

    a, b = store.load("A"), store.load("B")
    a.name, b.name = "B", "A"
    assert [r.action for r in store.save_changes([a, b])] == ["skipped", "skipped"]
    assert _read(models / "A.multi.json")["description"] == "A"
    assert _read(models / "B.multi.json")["description"] == "B"


# Bugs caught: 0, False positives: 0
def test_skipped_rename_keeps_its_old_name_taken(models):
    _write(models / "Old.multi.json", {"stages": [{"model": UP2}]})
    store = PresetStore(models)

    bad_rename = store.load("Old")
    bad_rename.name = "New"
    bad_rename.stages[0].channels = "chroma"  # invalid on a 2x model
    claim = PresetDraft(name="old", stages=[StageDraft(model=UP4)])

    assert [r.action for r in store.save_changes([bad_rename, claim])] == ["skipped", "skipped"]
    assert [p.name for p in models.glob("*.multi.json")] == ["Old.multi.json"]


# Bugs caught: 0, False positives: 0
def test_blank_text_on_an_untouched_preset_is_not_an_edit(models):
    path = _write(models / "Plain.multi.json",
                  {"name": "label", "stages": [{"model": UP2, "notes": ""}]})
    before = path.read_bytes()
    store = PresetStore(models)

    draft = store.load("Plain")
    draft.description = "   "
    draft.stages[0].source = ""
    draft.stages[0].notes = " "

    assert not draft.is_modified
    assert store.save(draft).action == "unchanged"
    assert path.read_bytes() == before


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("model", ["./2x_Up.onnx", ".\\2x_Up.onnx", "2x_Up.onnx/", "bad\x00.onnx",
                                   "/abs/2x_Up.onnx", "C:\\m\\2x_Up.onnx", "2x_Up.json"])
def test_stage_models_must_be_plain_onnx_file_names(models, model):
    store = PresetStore(models)
    assert store.validate(PresetDraft(name="P", stages=[StageDraft(model=model)]))
    assert store.model_scale(model) is None


# Bugs caught: 0, False positives: 0
def test_longest_valid_name_can_be_saved(models):
    name = "x" * (255 - len(".multi.json"))
    store = PresetStore(models)

    assert store.save(PresetDraft(name=name, stages=[StageDraft(model=UP2)])).action == "created"
    assert _validate_name(store, name + "x")


# Bugs caught: 0, False positives: 0
def test_unreadable_sidecar(models):
    _write(models / "2x_Up.json", "{broken")
    store = PresetStore(models)

    assert {m.file: m.scale for m in store.list_models()}[UP2] is None
    assert store.model_scale(UP2) is None
    assert store.validate(PresetDraft(name="P", stages=[StageDraft(model=UP2)])) == [
        "stage 1: cannot read the manifest of 2x_Up.onnx"
    ]


# Bugs caught: 0, False positives: 0
def test_validate_recognizes_its_own_file_through_another_path_spelling(models, monkeypatch):
    _write(models / "Mine.multi.json", {"stages": [{"model": UP2}]})
    monkeypatch.chdir(models.parent)
    draft = PresetStore(models.name).load("Mine")
    assert PresetStore(models.resolve()).validate(draft) == []
