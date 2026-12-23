"""`upscale-cli preset ...` and `upscale-cli auto ...` (upscale_cli.manage_cli):
every command's success path and main refusal, against a temporary models
folder of synthetic `.onnx` files, sidecars and `.multi.json` presets. No
inference, no onnx."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from upscale_cli.auto_config import INVALID_MESSAGE
from upscale_cli.cli import main

ROOT = Path(__file__).resolve().parents[1]
RESTART = "restart the server to apply"


def _model(models: Path, name: str, scale: int) -> None:
    (models / f"{name}.onnx").touch()
    (models / f"{name}.json").write_text(json.dumps({"scale_factor": scale}), encoding="utf-8")


def _write(path: Path, data) -> Path:
    path.write_text(data if isinstance(data, str) else json.dumps(data, indent=2), encoding="utf-8")
    return path


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def models(tmp_path):
    _model(tmp_path, "2x_Up", 2)
    _model(tmp_path, "4x_Big", 4)
    _model(tmp_path, "1x_Clean", 1)
    _write(tmp_path / "Chain.multi.json", {
        "description": "two stages",
        "future_key": [1, 2],
        "stages": [
            {"model": "1x_Clean.onnx", "channels": "chroma", "notes": "n1"},
            {"model": "2x_Up.onnx", "max_height": 720},
        ],
    })
    return tmp_path


def _run(capsys, models: Path, *args: str) -> tuple[int, str, str]:
    code = main([*args, "--models-dir", str(models)])
    out = capsys.readouterr()
    return code, out.out, out.err


def _refused(capsys, models: Path, *args: str) -> str:
    """Run a command that must refuse: exit 1, one line on stderr, no restart note."""
    code, out, err = _run(capsys, models, *args)
    assert code == 1
    assert RESTART not in out
    lines = err.strip().splitlines()
    assert len(lines) == 1, err
    return lines[0]


def _snapshot(models: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in models.iterdir()}


# --- preset ------------------------------------------------------------------


# Bugs caught: 0, False positives: 0
def test_preset_list_shows_ok_missing_and_invalid_states(capsys, models):
    _write(models / "Gone.multi.json", {"stages": [{"model": "4x_Absent.onnx"}]})
    _write(models / "Broken.multi.json", "{not json")

    code, out, _ = _run(capsys, models, "preset", "list")

    assert code == 0
    lines = {line.split()[0]: line for line in out.splitlines()}
    assert "2 stages" in lines["Chain"] and "1x > 2x" in lines["Chain"]
    assert "missing model: 4x_Absent.onnx" in lines["Gone"]
    assert "invalid preset file" in lines["Broken"]


# Bugs caught: 0, False positives: 0
def test_preset_show_prints_fields_and_states(capsys, models):
    code, out, _ = _run(capsys, models, "preset", "show", "Chain")
    assert code == 0
    assert "description: two stages" in out
    assert "default (2159)" in out
    assert "1x_Clean.onnx  chroma" in out and "notes: n1" in out
    assert "max height 720" in out

    _write(models / "Broken.multi.json", {"stages": []})
    code, out, _ = _run(capsys, models, "preset", "show", "Broken")
    assert code == 0 and "invalid preset file" in out

    assert "no preset named 'Nope'" in _refused(capsys, models, "preset", "show", "Nope")


# Bugs caught: 0, False positives: 0
def test_preset_create_writes_preset_and_refuses_missing_model(capsys, models):
    code, out, _ = _run(
        capsys, models, "preset", "create", "New", "1x_Clean", "2x_Up.onnx",
        "--description", "fresh", "--max-height", "none", "--max-width", "3000",
    )
    assert code == 0 and RESTART in out
    assert _read(models / "New.multi.json") == {
        "description": "fresh", "max_height": None, "max_width": 3000,
        "stages": [{"model": "1x_Clean.onnx"}, {"model": "2x_Up.onnx"}],
    }

    before = _snapshot(models)
    reason = _refused(capsys, models, "preset", "create", "Other", "2x_Absent")
    assert "model file not found: 2x_Absent.onnx" in reason
    assert "reserved" in _refused(capsys, models, "preset", "create", "Auto", "2x_Up")
    assert _snapshot(models) == before


# Bugs caught: 0, False positives: 0
def test_preset_set_patches_only_given_fields(capsys, models):
    path = models / "Chain.multi.json"
    before = _read(path)

    code, out, _ = _run(capsys, models, "preset", "set", "Chain", "--max-height", "1080")
    assert code == 0 and RESTART in out
    assert _read(path) == {**before, "max_height": 1080}

    code, _, _ = _run(capsys, models, "preset", "set", "Chain", "--max-height", "default",
                      "--description", "")
    assert code == 0
    expected = dict(before)
    del expected["description"]
    assert _read(path) == expected

    assert "nothing to change" in _refused(capsys, models, "preset", "set", "Chain")


# Bugs caught: 0, False positives: 0
def test_editing_an_invalid_preset_is_refused_but_delete_works(capsys, models):
    _write(models / "Broken.multi.json", "{not json")

    reason = _refused(capsys, models, "preset", "set", "Broken", "--description", "x")
    assert "invalid preset file" in reason and "preset delete Broken" in reason

    code, out, _ = _run(capsys, models, "preset", "delete", "Broken")
    assert code == 0 and RESTART in out
    assert not (models / "Broken.multi.json").exists()


# Bugs caught: 0, False positives: 0
def test_preset_add_stage_inserts_at_position_and_refuses_missing_model(capsys, models):
    path = models / "Chain.multi.json"
    code, out, _ = _run(
        capsys, models, "preset", "add-stage", "Chain", "4x_Big", "--at", "2",
        "--max-width", "none", "--source", "https://example.invalid/big",
    )
    assert code == 0 and RESTART in out
    assert _read(path)["stages"][1] == {
        "model": "4x_Big.onnx", "max_width": None, "source": "https://example.invalid/big",
    }
    assert [s["model"] for s in _read(path)["stages"]] == ["1x_Clean.onnx", "4x_Big.onnx", "2x_Up.onnx"]

    before = _snapshot(models)
    assert "model file not found" in _refused(capsys, models, "preset", "add-stage", "Chain", "2x_Absent")
    assert "no stage 5" in _refused(capsys, models, "preset", "add-stage", "Chain", "2x_Up", "--at", "5")
    assert _snapshot(models) == before


# Bugs caught: 0, False positives: 0
def test_preset_edit_stage_changes_fields_and_refuses_chroma_on_non_1x(capsys, models):
    path = models / "Chain.multi.json"
    code, out, _ = _run(
        capsys, models, "preset", "edit-stage", "Chain", "2", "--model", "4x_Big.onnx",
        "--max-height", "default", "--notes", "big",
    )
    assert code == 0 and RESTART in out
    assert _read(path)["stages"][1] == {"model": "4x_Big.onnx", "notes": "big"}
    # Untouched stage keeps its keys.
    assert _read(path)["stages"][0] == {"model": "1x_Clean.onnx", "channels": "chroma", "notes": "n1"}

    before = _snapshot(models)
    reason = _refused(capsys, models, "preset", "edit-stage", "Chain", "2", "--channels", "chroma")
    assert "chroma needs a 1x model" in reason
    assert "nothing to change" in _refused(capsys, models, "preset", "edit-stage", "Chain", "2")
    assert _snapshot(models) == before


# Bugs caught: 0, False positives: 0
def test_preset_move_stage_reorders_and_refuses_bad_position(capsys, models):
    path = models / "Chain.multi.json"
    code, out, _ = _run(capsys, models, "preset", "move-stage", "Chain", "2", "--to", "1")
    assert code == 0 and RESTART in out
    assert [s["model"] for s in _read(path)["stages"]] == ["2x_Up.onnx", "1x_Clean.onnx"]

    assert "no stage 3" in _refused(capsys, models, "preset", "move-stage", "Chain", "1", "--to", "3")


# Bugs caught: 0, False positives: 0
def test_preset_remove_stage_refuses_the_last_stage(capsys, models):
    path = models / "Chain.multi.json"
    code, out, _ = _run(capsys, models, "preset", "remove-stage", "Chain", "1")
    assert code == 0 and RESTART in out
    assert [s["model"] for s in _read(path)["stages"]] == ["2x_Up.onnx"]

    before = _snapshot(models)
    reason = _refused(capsys, models, "preset", "remove-stage", "Chain", "1")
    assert "preset delete Chain" in reason
    assert _snapshot(models) == before


# Bugs caught: 0, False positives: 0
def test_preset_rename_moves_the_file_and_refuses_model_clash(capsys, models):
    code, out, _ = _run(capsys, models, "preset", "rename", "Chain", "Renamed")
    assert code == 0 and RESTART in out
    assert not (models / "Chain.multi.json").exists()
    assert _read(models / "Renamed.multi.json")["future_key"] == [1, 2]

    assert "clashes with the model 2x_Up" in _refused(capsys, models, "preset", "rename", "Renamed", "2x_up")


# Bugs caught: 0, False positives: 0
def test_preset_rename_warns_when_auto_uses_the_old_name(capsys, models):
    _write(models / "auto.json", {"ranges": [
        {"max_height": 480, "model": "Chain"}, {"max_height": None, "model": "passthrough"},
    ]})
    before = (models / "auto.json").read_bytes()
    code, out, _ = _run(capsys, models, "preset", "rename", "Chain", "Renamed")
    assert code == 0
    assert "warning: Auto disabled: the range up to 480 lines uses 'Chain'" in out
    assert (models / "auto.json").read_bytes() == before


# Bugs caught: 0, False positives: 0
def test_preset_duplicate_copies_and_refuses_existing_name(capsys, models):
    _write(models / "Other.multi.json", {"stages": [{"model": "2x_Up.onnx"}]})
    code, out, _ = _run(capsys, models, "preset", "duplicate", "Chain", "Copy")
    assert code == 0 and RESTART in out
    assert _read(models / "Copy.multi.json") == _read(models / "Chain.multi.json")

    assert "clashes with the preset Other" in _refused(capsys, models, "preset", "duplicate", "Chain", "other")


# Bugs caught: 0, False positives: 0
def test_preset_delete_removes_only_the_preset(capsys, models):
    code, out, _ = _run(capsys, models, "preset", "delete", "Chain")
    assert code == 0 and RESTART in out
    assert not (models / "Chain.multi.json").exists()
    assert (models / "1x_Clean.onnx").exists() and (models / "2x_Up.onnx").exists()

    assert "no preset named 'Chain'" in _refused(capsys, models, "preset", "delete", "Chain")


# Bugs caught: 0, False positives: 0
def test_commands_refuse_a_missing_models_folder(capsys, tmp_path):
    reason = _refused(capsys, tmp_path / "absent", "preset", "list")
    assert "models folder not found" in reason

    code = main(["auto", "clear", "--models-dir", ""])
    assert code == 1
    assert "--models-dir is empty" in capsys.readouterr().err


# --- auto --------------------------------------------------------------------


# Bugs caught: 0, False positives: 0
def test_auto_first_set_adds_passthrough_above(capsys, models):
    code, out, _ = _run(capsys, models, "auto", "set", "479", "2x_Up")

    assert code == 0 and RESTART in out
    assert _read(models / "auto.json") == {"ranges": [
        {"max_height": 479, "model": "2x_Up"},
        {"max_height": None, "model": "passthrough"},
    ]}


# Bugs caught: 0, False positives: 0
def test_auto_set_accepts_presets_and_file_names(capsys, models):
    assert _run(capsys, models, "auto", "set", "720", "Chain.multi.json")[0] == 0
    assert _run(capsys, models, "auto", "set", "above", "4x_Big.onnx")[0] == 0
    assert _read(models / "auto.json")["ranges"] == [
        {"max_height": 720, "model": "Chain"},
        {"max_height": None, "model": "4x_Big"},
    ]


# Bugs caught: 0, False positives: 0
def test_auto_unset_above_resets_to_passthrough(capsys, models):
    main(["auto", "set", "479", "2x_Up", "--models-dir", str(models)])
    main(["auto", "set", "above", "Chain", "--models-dir", str(models)])
    capsys.readouterr()

    code, out, _ = _run(capsys, models, "auto", "unset", "above")

    assert code == 0 and RESTART in out
    assert _read(models / "auto.json")["ranges"][-1] == {"max_height": None, "model": "passthrough"}
    assert "no range up to 720" in _refused(capsys, models, "auto", "unset", "720")


# Bugs caught: 0, False positives: 0
def test_auto_unset_of_the_last_range_deletes_the_file(capsys, models):
    main(["auto", "set", "above", "2x_Up", "--models-dir", str(models)])
    capsys.readouterr()

    code, out, _ = _run(capsys, models, "auto", "unset", "above")

    assert code == 0 and RESTART in out
    assert not (models / "auto.json").exists()


# Bugs caught: 0, False positives: 0
def test_auto_set_refuses_a_missing_model_without_touching_the_file(capsys, models):
    _write(models / "Gone.multi.json", {"stages": [{"model": "4x_Absent.onnx"}]})
    main(["auto", "set", "479", "2x_Up", "--models-dir", str(models)])
    capsys.readouterr()
    before = (models / "auto.json").read_bytes()

    assert "'Nope' was not found" in _refused(capsys, models, "auto", "set", "720", "Nope")
    reason = _refused(capsys, models, "auto", "set", "720", "Gone")
    assert "missing model: 4x_Absent.onnx" in reason
    _refused(capsys, models, "auto", "set", "720", "Auto")
    assert (models / "auto.json").read_bytes() == before

    (models / "auto.json").unlink()
    _refused(capsys, models, "auto", "set", "479", "Nope")
    assert not (models / "auto.json").exists()


# Bugs caught: 0, False positives: 0
def test_auto_show_reports_enabled_table(capsys, models):
    main(["auto", "set", "479", "Chain", "--models-dir", str(models)])
    capsys.readouterr()

    code, out, _ = _run(capsys, models, "auto", "show")

    assert code == 0
    assert "up to 479 lines" in out and "Chain" in out
    assert "above 479 lines" in out and "passthrough" in out
    assert "Auto is enabled" in out


# Bugs caught: 0, False positives: 0
def test_auto_show_uses_the_server_wording_for_missing_models(capsys, models):
    _write(models / "auto.json", {"ranges": [
        {"max_height": 1440, "model": "FH"}, {"max_height": None, "model": "passthrough"},
    ]})

    code, out, _ = _run(capsys, models, "auto", "show")

    assert code == 0
    assert "FH  (missing)" in out
    assert (
        f"Auto disabled: the range up to 1440 lines uses 'FH', which was not found in {models}"
        in out.splitlines()
    )
    assert "Auto is enabled" not in out


# Bugs caught: 0, False positives: 0
def test_auto_show_and_edits_on_an_invalid_file(capsys, models):
    _write(models / "auto.json", {"ranges": [{"max_height": 480, "model": "2x_Up"}]})
    before = (models / "auto.json").read_bytes()

    code, out, _ = _run(capsys, models, "auto", "show")
    assert code == 0 and INVALID_MESSAGE in out.splitlines()

    assert "auto clear" in _refused(capsys, models, "auto", "set", "720", "2x_Up")
    assert (models / "auto.json").read_bytes() == before


# Bugs caught: 0, False positives: 0
def test_auto_show_without_a_file(capsys, models):
    code, out, _ = _run(capsys, models, "auto", "show")
    assert code == 0 and "not configured" in out


# Bugs caught: 0, False positives: 0
def test_auto_clear_deletes_the_file(capsys, models):
    _write(models / "auto.json", "{broken")

    code, out, _ = _run(capsys, models, "auto", "clear")
    assert code == 0 and RESTART in out
    assert not (models / "auto.json").exists()

    code, out, _ = _run(capsys, models, "auto", "clear")
    assert code == 0 and RESTART not in out


# --- dispatch ----------------------------------------------------------------


# Bugs caught: 0, False positives: 0
def test_shorthand_still_dispatches_to_run(capsys, tmp_path):
    source = tmp_path / "in.mkv"
    with pytest.raises(SystemExit) as exc:
        main([str(source), str(source)])
    assert exc.value.code == 2
    assert "input and output must be different files" in capsys.readouterr().err


# Bugs caught: 0, False positives: 0
def test_manage_commands_import_neither_qt_nor_onnxruntime(models):
    code = (
        "import sys\n"
        "from upscale_cli.cli import main\n"
        f"assert main(['preset', 'list', '--models-dir', {str(models)!r}]) == 0\n"
        f"assert main(['auto', 'set', '479', '2x_Up', '--models-dir', {str(models)!r}]) == 0\n"
        "bad = [m for m in sys.modules if m.split('.')[0] in "
        "('PySide6', 'onnx', 'onnxruntime', 'relay_server')]\n"
        "assert not bad, bad\n"
    )
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True)


# Bugs caught: 0, False positives: 0
def test_auto_refuses_presets_the_server_would_skip(capsys, models):
    # load_model_spec rejects chroma on a non-1x model and unreadable stage
    # sidecars, so discover_models never advertises these presets.
    _write(models / "ChromaUp.multi.json", {"stages": [{"model": "2x_Up.onnx", "channels": "chroma"}]})
    _model(models, "2x_Odd", 2)
    _write(models / "2x_Odd.json", "{broken")
    _write(models / "OddSidecar.multi.json", {"stages": [{"model": "2x_Odd.onnx"}]})

    assert "chroma needs a 1x model" in _refused(capsys, models, "auto", "set", "479", "ChromaUp.multi.json")
    assert "cannot read the manifest" in _refused(capsys, models, "auto", "set", "479", "OddSidecar")
    assert not (models / "auto.json").exists()

    _write(models / "auto.json", {"ranges": [{"max_height": None, "model": "ChromaUp"}]})
    code, out, _ = _run(capsys, models, "auto", "show")
    assert code == 0 and "ChromaUp  (missing)" in out and "Auto is enabled" not in out
    # A model that is there is not called missing.
    _write(models / "auto.json", {"ranges": [{"max_height": None, "model": "2x_Odd"}]})
    code, out, _ = _run(capsys, models, "auto", "show")
    assert code == 0 and "2x_Odd  (settings file is wrong)" in out and "2x_Odd.json" in out


# Bugs caught: 0, False positives: 0
def test_auto_ranges_can_be_repaired_one_at_a_time(capsys, models):
    _write(models / "auto.json", {"ranges": [
        {"max_height": 480, "model": "Gone1"},
        {"max_height": 720, "model": "Gone2"},
        {"max_height": None, "model": "passthrough"},
    ]})

    code, out, _ = _run(capsys, models, "auto", "set", "480", "2x_Up")

    assert code == 0 and RESTART in out
    assert "warning: Auto disabled: the range up to 720 lines uses 'Gone2'" in out
    assert _read(models / "auto.json")["ranges"][0] == {"max_height": 480, "model": "2x_Up"}


# Bugs caught: 0, False positives: 0
def test_auto_set_without_a_change_leaves_the_file_alone(capsys, models):
    main(["auto", "set", "479", "2x_Up", "--models-dir", str(models)])
    capsys.readouterr()
    path = models / "auto.json"
    path.write_text(path.read_text(encoding="utf-8").replace("  ", "    "), encoding="utf-8")
    before = path.read_bytes()

    code, out, _ = _run(capsys, models, "auto", "set", "479", "2x_Up")

    assert code == 0 and RESTART not in out
    assert path.read_bytes() == before


# Bugs caught: 0, False positives: 0
def test_auto_accepts_models_whose_sidecar_has_no_scale(capsys, models):
    # A sidecar without scale_factor is valid: discover_models advertises the
    # model and non-chroma presets that use it.
    (models / "Plain.onnx").touch()
    _write(models / "Plain.json", {"max_height": 1080})
    _write(models / "PlainChain.multi.json", {"stages": [{"model": "Plain.onnx"}]})

    assert _run(capsys, models, "auto", "set", "479", "Plain")[0] == 0
    assert _run(capsys, models, "auto", "set", "720", "PlainChain")[0] == 0
    # A chroma stage still needs a known 1x model.
    _write(models / "PlainChroma.multi.json", {"stages": [{"model": "Plain.onnx", "channels": "chroma"}]})
    _refused(capsys, models, "auto", "set", "1080", "PlainChroma")
    code, out, _ = _run(capsys, models, "auto", "show")
    assert code == 0 and "Auto is enabled" in out


# Bugs caught: 0, False positives: 0
def test_auto_set_matches_file_suffixes_to_their_kind(capsys, models):
    # 2x_Up.multi.json clashes with 2x_Up.onnx, so it is an invalid preset:
    # naming the .multi.json must not pick the .onnx.
    _write(models / "2x_Up.multi.json", {"stages": [{"model": "1x_Clean.onnx"}]})

    assert "invalid preset file" in _refused(capsys, models, "auto", "set", "479", "2x_Up.multi.json")
    assert "'Chain.onnx' was not found" in _refused(capsys, models, "auto", "set", "479", "Chain.onnx")
    assert not (models / "auto.json").exists()

    _write(models / "4x_Big.json", "{broken")
    assert "sidecar manifest cannot be read" in _refused(capsys, models, "auto", "set", "479", "4x_Big")
    # A path is not a model name; it must not be blamed on the sidecar.
    reason = _refused(capsys, models, "auto", "set", "479", str(models / "2x_Up.onnx"))
    assert "was not found" in reason and "sidecar" not in reason
