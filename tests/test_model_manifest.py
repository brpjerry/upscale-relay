import json
import logging

import pytest

from relay_server.server import discover_models
from upscale_cli.manifest import ModelManifest, infer_scale_factor


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("AnimeJaNai.onnx", 2),
        ("2x_AnimeJaNai.onnx", 2),
        ("AnimeJaNai-3x.onnx", 3),
        ("realesrgan-x4plus.onnx", 4),
        ("MODEL_X6.onnx", 6),
        ("source-1080x1920.onnx", 2),
        ("conv3x3.onnx", 2),
    ],
)
def test_infer_scale_factor(filename, expected):
    assert infer_scale_factor(filename) == expected


def test_missing_manifest_is_generated(tmp_path):
    model_path = tmp_path / "upscaler-3x.onnx"
    model_path.touch()

    manifest = ModelManifest.load(model_path)

    assert manifest.scale_factor == 3
    assert manifest.channel_order == "rgb"
    assert manifest.value_range == (0.0, 1.0)
    assert manifest.max_height == 2159
    assert json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8")) == {
        "scale_factor": 3,
        "channel_order": "rgb",
        "value_range": [0.0, 1.0],
        "max_height": 2159,
    }


def test_existing_manifest_is_preserved(tmp_path):
    model_path = tmp_path / "model-4x.onnx"
    manifest_path = model_path.with_suffix(".json")
    model_path.touch()
    manifest_path.write_text(
        '{"scale_factor": 3, "channel_order": "bgr", "value_range": [-1, 1]}',
        encoding="utf-8",
    )

    manifest = ModelManifest.load(model_path)

    assert manifest.scale_factor == 3
    assert manifest.channel_order == "bgr"
    assert manifest.value_range == (-1, 1)
    assert json.loads(manifest_path.read_text(encoding="utf-8"))["scale_factor"] == 3


def test_discovery_generates_manifest_and_advertises_scale(tmp_path):
    model_path = tmp_path / "plain-model.onnx"
    model_path.touch()

    models = discover_models(str(tmp_path))

    assert models == {
        "plain-model": {"path": str(model_path), "scale_factor": 2},
    }
    assert model_path.with_suffix(".json").exists()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("value_range", 5),
        ("value_range", [1.0]),
        ("value_range", [0, 0.5, 1]),
        ("value_range", ["0", "1"]),
        ("value_range", [1, 1]),
        ("value_range", None),
        ("scale_factor", "2"),
        ("scale_factor", 0),
        ("channel_order", "gbr"),
        ("channel_order", ["rgb"]),
        ("max_height", "2159"),
    ],
)
def test_discovery_skips_a_model_with_a_bad_sidecar_and_says_why(tmp_path, caplog, field, value):
    for name in ("bad", "good"):
        (tmp_path / f"{name}.onnx").touch()
    sidecar = tmp_path / "bad.json"
    sidecar.write_text(json.dumps({"scale_factor": 2, field: value}), encoding="utf-8")
    # A preset built on the bad model goes with it; the scan still finishes.
    for name in ("bad", "good"):
        (tmp_path / f"{name}-chain.multi.json").write_text(
            json.dumps({"stages": [{"model": f"{name}.onnx"}]}), encoding="utf-8",
        )

    with pytest.raises(ValueError, match=rf"bad\.json.*{field}"):
        ModelManifest.load(tmp_path / "bad.onnx")
    with caplog.at_level(logging.WARNING, logger="relay.server"):
        models = discover_models(str(tmp_path))

    assert set(models) == {"good", "good-chain"}
    skipped = [record.getMessage() for record in caplog.records]
    assert len(skipped) == 2  # the model, then the preset that uses it
    assert all("bad.json" in message and field in message for message in skipped)


# Bugs caught: 0, False positives: 0
def test_discovery_names_a_sidecar_that_is_not_json(tmp_path, caplog):
    (tmp_path / "bad.onnx").touch()
    (tmp_path / "bad.json").write_text("{broken", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="relay.server"):
        assert discover_models(str(tmp_path)) == {}

    assert "bad.json" in caplog.text
