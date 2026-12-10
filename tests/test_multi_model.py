"""Tests for max_height bounds, .multi.json manifests, chroma-only stages,
ChainedUpscaler, and multi-stage SubprocessUpscaler."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from upscale_cli.infer_worker import SubprocessUpscaler, build_worker_command
from upscale_cli.manifest import (
    DEFAULT_MAX_HEIGHT,
    MissingStageModelsError,
    ModelManifest,
    MultiModelManifest,
    combined_scale_factor,
    exceeds_bounds,
    is_multi_manifest,
    load_model_spec,
    multi_model_name,
    resolve_stages,
)

_BT709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)


def _luma(rgb: np.ndarray) -> np.ndarray:
    return np.tensordot(rgb.astype(np.float64), _BT709, axes=([-1], [0]))


def _make_channel_scale_1x_onnx(path: Path, factors: tuple[float, float, float]) -> Path:
    """Create a 1x ONNX model that multiplies input channels by ``factors``."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("in", TensorProto.FLOAT, [1, 3, "h", "w"])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, "h", "w"])
    w = helper.make_tensor(
        "scale_rgb", TensorProto.FLOAT, [1, 3, 1, 1], list(factors),
    )
    node = helper.make_node("Mul", ["in", "scale_rgb"], ["out"])
    graph = helper.make_graph([node], "scale1x", [x], [y], initializer=[w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


def _make_nearest_2x_onnx(path: Path) -> Path:
    """Create a minimal 2x nearest-neighbor ONNX model with dynamic H/W."""
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("in", TensorProto.FLOAT, [1, 3, "h", "w"])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, "h2", "w2"])
    roi = helper.make_tensor("roi", TensorProto.FLOAT, [0], [])
    scales = helper.make_tensor("scales", TensorProto.FLOAT, [4], [1.0, 1.0, 2.0, 2.0])
    node = helper.make_node("Resize", ["in", "roi", "scales"], ["out"], mode="nearest")
    graph = helper.make_graph([node], "nearest2x", [x], [y], initializer=[roi, scales])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return path


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    ("w", "h", "mh", "mw", "expected"),
    [
        (1920, 1080, DEFAULT_MAX_HEIGHT, None, False),
        (2560, 1440, DEFAULT_MAX_HEIGHT, None, False),
        (3840, 2160, DEFAULT_MAX_HEIGHT, None, True),
        # 2.39:1 UHD scope crop: height < 2160, caught by 16:9 derived width (3838)
        (3840, 1600, DEFAULT_MAX_HEIGHT, None, True),
        (4096, 2160, DEFAULT_MAX_HEIGHT, None, True),
        # SD stage max_height=720 catches 1080p and 2.39:1 1080p scope (1920x804)
        (1024, 576, 720, None, False),
        (1280, 720, 720, None, False),
        (1920, 1080, 720, None, True),
        (1920, 804, 720, None, True),
        # Explicit None disables the bound
        (7680, 4320, None, None, False),
        # Explicit max_width overrides 16:9 derivation
        (3840, 1600, 2159, 4096, False),
    ],
)
def test_exceeds_bounds_handles_standard_and_scope_resolutions(w, h, mh, mw, expected):
    assert exceeds_bounds(w, h, mh, mw) is expected


# Bugs caught: 0, False positives: 0
def test_legacy_manifest_defaults_max_height_and_1x_has_no_default_cap(tmp_path):
    legacy = tmp_path / "legacy_2x.onnx"
    legacy.touch()
    legacy.with_suffix(".json").write_text('{"scale_factor": 2}', encoding="utf-8")
    assert ModelManifest.load(legacy).max_height == DEFAULT_MAX_HEIGHT

    # 1x restoration models do not enlarge frames, so they default to no cap
    # (both generated sidecars and legacy manifests without max_height).
    denoise = tmp_path / "1x_denoise.onnx"
    denoise.touch()
    assert ModelManifest.load(denoise).max_height is None
    assert len(resolve_stages(denoise, 3840, 2160)) == 1

    legacy_1x = tmp_path / "legacy_1x.onnx"
    legacy_1x.touch()
    legacy_1x.with_suffix(".json").write_text('{"scale_factor": 1}', encoding="utf-8")
    assert ModelManifest.load(legacy_1x).max_height is None

    unlimited = tmp_path / "unlimited_2x.onnx"
    unlimited.touch()
    unlimited.with_suffix(".json").write_text(
        '{"scale_factor": 2, "max_height": null}', encoding="utf-8",
    )
    assert ModelManifest.load(unlimited).max_height is None

    bad = tmp_path / "bad_2x.onnx"
    bad.touch()
    bad.with_suffix(".json").write_text('{"scale_factor": 2, "max_height": 0}', encoding="utf-8")
    with pytest.raises(ValueError, match="max_height"):
        ModelManifest.load(bad)


# Bugs caught: 0, False positives: 0
def test_multi_manifest_validation_missing_traversal_symlinks_and_chroma_scale(tmp_path):
    assert is_multi_manifest("Foo.multi.json")
    assert multi_model_name("path/to/SD_Anime.multi.json") == "SD_Anime"

    # Missing model reports filename + source URL
    missing_preset = tmp_path / "missing.multi.json"
    missing_preset.write_text(json.dumps({
        "stages": [{"model": "absent_2x.onnx", "source": "https://example.invalid/model"}],
    }), encoding="utf-8")
    with pytest.raises(MissingStageModelsError) as exc:
        load_model_spec(missing_preset)
    assert "absent_2x.onnx" in str(exc.value)
    assert "https://example.invalid/model" in str(exc.value)

    # Path traversal and drive-relative paths rejected
    for bad_ref, pattern in (
        ("../outside.onnx", "escapes"),
        ("/etc/outside.onnx", "relative"),
        ("C:drive_rel.onnx", "relative"),
    ):
        escape_preset = tmp_path / "escape.multi.json"
        escape_preset.write_text(json.dumps({
            "stages": [{"model": bad_ref}],
        }), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_model_spec(escape_preset)

    # Symlinked model inside models_dir pointing to a shared external folder works
    external = tmp_path / "shared_store"
    external.mkdir()
    real_model = external / "2x_shared.onnx"
    real_model.touch()
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    link = models_dir / "2x_shared.onnx"
    try:
        link.symlink_to(real_model)
    except OSError as err:
        pytest.skip(f"symlinks unavailable: {err}")
    symlink_preset = models_dir / "linked.multi.json"
    symlink_preset.write_text(json.dumps({
        "stages": [{"model": "2x_shared.onnx"}],
    }), encoding="utf-8")
    spec = load_model_spec(symlink_preset)
    assert spec.stages[0].model_path == link

    # Chroma mode rejected on 2x model
    m2x = tmp_path / "2x_dummy.onnx"
    m2x.touch()
    bad_chroma = tmp_path / "bad_chroma.multi.json"
    bad_chroma.write_text(json.dumps({
        "stages": [{"model": "2x_dummy.onnx", "channels": "chroma"}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="1x model"):
        load_model_spec(bad_chroma)


# Bugs caught: 0, False positives: 0
def test_resolve_stages_filters_sd_hd_and_4k_uniformly(tmp_path):
    s0 = tmp_path / "1x_clean.onnx"
    s1 = tmp_path / "2x_sd.onnx"
    s2 = tmp_path / "2x_hd.onnx"
    for p in (s0, s1, s2):
        p.touch()

    preset = tmp_path / "SD_Anime.multi.json"
    preset.write_text(json.dumps({
        "name": "SD Anime",
        "max_height": 2159,
        "stages": [
            {"model": "1x_clean.onnx", "max_height": 1080, "channels": "chroma"},
            {"model": "2x_sd.onnx", "max_height": 720},
            {"model": "2x_hd.onnx", "max_height": 1440},
        ],
    }), encoding="utf-8")

    # 576p SD -> all 3 stages (4x)
    sd = resolve_stages(preset, 1024, 576)
    assert [s.model_path.name for s in sd] == ["1x_clean.onnx", "2x_sd.onnx", "2x_hd.onnx"]
    assert sd[0].channels == "chroma"
    assert combined_scale_factor(sd) == 4

    # 1080p HD -> skips SD stage, runs 1x clean + 2x HD (2x)
    hd = resolve_stages(preset, 1920, 1080)
    assert [s.model_path.name for s in hd] == ["1x_clean.onnx", "2x_hd.onnx"]
    assert combined_scale_factor(hd) == 2

    # 4K and UHD scope -> 0 stages (passthrough)
    assert resolve_stages(preset, 3840, 2160) == []
    assert resolve_stages(preset, 3840, 1600) == []
    # Single .onnx uses the same path
    assert len(resolve_stages(s2, 1920, 1080)) == 1
    assert resolve_stages(s2, 3840, 2160) == []


# Bugs caught: 0, False positives: 0
def test_wrap_chroma_builds_valid_8bit_and_16bit_onnx_graphs(tmp_path):
    onnx = pytest.importorskip("onnx")
    from upscale_cli.wrap_uint8 import wrap_rgb48_io, wrap_uint8_io

    m1x = _make_channel_scale_1x_onnx(tmp_path / "1x_shift.onnx", (0.4, 0.8, 1.0))
    raw = onnx.load(str(m1x))
    w8 = wrap_uint8_io(raw, (0.0, 1.0), "rgb", channels="chroma")
    assert any(n.name == "u8wrap_chroma_luma" for n in w8.graph.node)
    w16 = wrap_rgb48_io(raw, (0.0, 1.0), "bgr", channels="chroma")
    assert any(n.name == "u16wrap_chroma_luma" for n in w16.graph.node)


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("channel_order", ["rgb", "bgr"])
def test_chroma_only_preserves_luma_and_matches_numpy_in_8bit_and_16bit(tmp_path, channel_order):
    pytest.importorskip("onnx")
    try:
        from upscale_cli.infer import OnnxUpscaler, apply_chroma_only
    except ImportError:
        pytest.skip("onnxruntime not installed")
    # Model shifts both luma and chroma heavily.
    m1x = _make_channel_scale_1x_onnx(tmp_path / f"1x_shift_{channel_order}.onnx", (0.4, 0.8, 1.0))
    m1x.with_suffix(".json").write_text(json.dumps({
        "scale_factor": 1,
        "channel_order": channel_order,
        "value_range": [0.0, 1.0],
    }), encoding="utf-8")

    rng = np.random.default_rng(7)
    # Stay away from 0/255 clip boundaries so exact Y preservation holds everywhere.
    img8 = rng.integers(50, 200, size=(24, 32, 3), dtype=np.uint8)

    up_rgb = OnnxUpscaler(str(m1x), ep="cpu", channels="rgb")
    up_chr = OnnxUpscaler(str(m1x), ep="cpu", channels="chroma")
    assert up_chr.uint8_io

    raw_out = up_rgb.infer_array(img8)
    chr_out = up_chr.infer_array(img8)
    np_ref = apply_chroma_only(img8, raw_out)

    # Full RGB model dropped luma dramatically; chroma-only keeps input luma within 1 LSB.
    assert np.mean(np.abs(_luma(raw_out) - _luma(img8))) > 15.0
    assert np.max(np.abs(_luma(chr_out) - _luma(img8))) <= 1.0
    # Chroma actually changed.
    assert np.mean(np.abs(chr_out.astype(float) - img8.astype(float))) > 15.0
    # Wrapped ONNX graph matches numpy reference within 1 LSB (including BGR).
    assert np.max(np.abs(chr_out.astype(int) - np_ref.astype(int))) <= 1

    # 16-bit (rgb48le) path preserves luma too (10-bit wrapper quantization = ~64 LSB in uint16).
    img16 = (img8.astype(np.uint16) * 257)
    up16_chr = OnnxUpscaler(str(m1x), ep="cpu", io_bits=16, channels="chroma")
    assert up16_chr.uint8_io
    out16 = up16_chr.infer_array(img16)
    assert out16.dtype == np.uint16
    assert np.max(np.abs(_luma(out16) - _luma(img16))) <= 128.0


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("io_bits", [8, 16])
def test_chained_upscaler_and_subprocess_worker_run_1x_chroma_2x_2x(tmp_path, io_bits):
    pytest.importorskip("onnx")
    try:
        from upscale_cli.infer import ChainedUpscaler
    except ImportError:
        pytest.skip("onnxruntime not installed")
    m0 = _make_channel_scale_1x_onnx(tmp_path / "1x_clean.onnx", (0.5, 0.9, 1.0))
    m1 = _make_nearest_2x_onnx(tmp_path / "2x_a.onnx")
    m2 = _make_nearest_2x_onnx(tmp_path / "2x_b.onnx")
    preset = tmp_path / "chain.multi.json"
    preset.write_text(json.dumps({
        "stages": [
            {"model": m0.name, "channels": "chroma"},
            {"model": m1.name},
            {"model": m2.name},
        ],
    }), encoding="utf-8")

    stages = resolve_stages(preset, 32, 24)
    assert len(stages) == 3

    rng = np.random.default_rng(11)
    img8 = rng.integers(50, 200, size=(24, 32, 3), dtype=np.uint8)
    img = (img8.astype(np.uint16) * 257) if io_bits == 16 else img8

    chain = ChainedUpscaler(stages, ep="cpu", io_bits=io_bits)
    assert chain.scale_factor == 4
    out_inproc = chain.infer_array(img)
    assert out_inproc.shape == (96, 128, 3)
    assert out_inproc.dtype == img.dtype

    worker = SubprocessUpscaler(
        str(preset), ep="cpu", max_input_hw=(24, 32), io_bits=io_bits, stages=stages,
    )
    try:
        assert worker.scale_factor == 4
        out_worker = worker.infer_array(img)
        assert out_worker.shape == (96, 128, 3)
        assert out_worker.dtype == img.dtype
        assert np.array_equal(out_worker, out_inproc)
    finally:
        worker.close()

    # Worker command uses --stages-json when stages_json is supplied, --model otherwise.
    cmd = build_worker_command(
        "m.onnx", "cpu", "none", "in", "out",
        stages_json='[{"model":"a.onnx","channels":"chroma"}]',
    )
    assert "--stages-json" in cmd and "--model" not in cmd


# Bugs caught: 0, False positives: 0
def test_repo_shipped_preset_parses_cleanly():
    presets_dir = Path(__file__).resolve().parents[1] / "presets"
    preset_paths = sorted(presets_dir.glob("*.multi.json"))
    loaded = {}
    for preset_path in preset_paths:
        multi = MultiModelManifest.load(preset_path)
        assert multi.max_height == 2159
        assert all(stage.source for stage in multi.stages)
        loaded[preset_path.name] = multi

    defringe = loaded["SD_Anime_Defringe_Grain.multi.json"]
    assert len(defringe.stages) == 3
    assert defringe.stages[0].channels == "chroma"

    clean = loaded["SD_Anime_Clean_Grain.multi.json"]
    assert len(clean.stages) == 2
    assert all(stage.channels == "rgb" for stage in clean.stages)


# Bugs caught: 0, False positives: 0
def test_cli_run_executes_multi_preset_and_skips_when_exceeding_max_height(tmp_path):
    pytest.importorskip("onnx")
    try:
        import upscale_cli.infer  # noqa: F401
    except ImportError:
        pytest.skip("onnxruntime not installed")
    import av

    from upscale_cli.cli import main
    from upscale_cli.sample import make_sample

    src = tmp_path / "in.mkv"
    make_sample(str(src), frames=3, width=64, height=48, fps=24)

    m1 = _make_nearest_2x_onnx(tmp_path / "2x_a.onnx")
    m2 = _make_nearest_2x_onnx(tmp_path / "2x_b.onnx")
    preset = tmp_path / "run4x.multi.json"
    preset.write_text(json.dumps({
        "max_height": 100,
        "stages": [{"model": m1.name}, {"model": m2.name}],
    }), encoding="utf-8")

    out_up = tmp_path / "out_up.mkv"
    assert main(["run", str(src), str(out_up), "--model", str(preset), "--ep", "cpu", "--hwaccel", "none", "--preset", "ultrafast"]) == 0
    with av.open(str(out_up)) as c:
        assert (c.streams.video[0].width, c.streams.video[0].height) == (256, 192)

    # Multi preset exceeding max_height -> skips all stages (passthrough dims).
    preset_skip = tmp_path / "skip.multi.json"
    preset_skip.write_text(json.dumps({
        "max_height": 32,
        "stages": [{"model": m1.name}, {"model": m2.name}],
    }), encoding="utf-8")
    out_skip = tmp_path / "out_skip.mkv"
    assert main(["run", str(src), str(out_skip), "--model", str(preset_skip), "--ep", "cpu", "--hwaccel", "none", "--preset", "ultrafast"]) == 0
    with av.open(str(out_skip)) as c:
        assert (c.streams.video[0].width, c.streams.video[0].height) == (64, 48)

    # Single .onnx model whose sidecar max_height is below source height also skips.
    m_capped = _make_nearest_2x_onnx(tmp_path / "2x_capped.onnx")
    m_capped.with_suffix(".json").write_text(
        json.dumps({"scale_factor": 2, "max_height": 32}), encoding="utf-8",
    )
    out_single_skip = tmp_path / "out_single_skip.mkv"
    assert main(["run", str(src), str(out_single_skip), "--model", str(m_capped), "--ep", "cpu", "--hwaccel", "none", "--preset", "ultrafast"]) == 0
    with av.open(str(out_single_skip)) as c:
        assert (c.streams.video[0].width, c.streams.video[0].height) == (64, 48)


# Bugs caught: 0, False positives: 1
@pytest.mark.parametrize("io_bits", [8, 16])
def test_infer_into_matches_infer_array_and_checks_buffer_size(tmp_path, io_bits):
    pytest.importorskip("onnx")
    try:
        from upscale_cli.infer import ChainedUpscaler, OnnxUpscaler
    except ImportError:
        pytest.skip("onnxruntime not installed")

    m1 = _make_channel_scale_1x_onnx(tmp_path / "1x_shift.onnx", (0.8, 0.9, 1.0))
    m2 = _make_nearest_2x_onnx(tmp_path / "2x_up.onnx")
    preset = tmp_path / "chain2x.multi.json"
    preset.write_text(json.dumps({
        "stages": [
            {"model": m1.name, "channels": "chroma"},
            {"model": m2.name},
        ],
    }), encoding="utf-8")

    rng = np.random.default_rng(19)
    img8 = rng.integers(30, 220, size=(16, 20, 3), dtype=np.uint8)
    img = (img8.astype(np.uint16) * 257) if io_bits == 16 else img8
    dtype = np.dtype("<u2") if io_bits == 16 else np.dtype(np.uint8)

    single = OnnxUpscaler(str(m2), ep="cpu", io_bits=io_bits)
    expected_single = single.infer_array(img)
    buf = bytearray(expected_single.nbytes)
    oh, ow = single.infer_into(img, memoryview(buf))
    assert (oh, ow) == expected_single.shape[:2]
    assert np.array_equal(np.frombuffer(buf, dtype=dtype).reshape(oh, ow, 3), expected_single)
    with pytest.raises(ValueError, match="exceeds"):
        single.infer_into(img, memoryview(bytearray(expected_single.nbytes - 1)))

    stages = resolve_stages(preset, 20, 16)
    chain = ChainedUpscaler(stages, ep="cpu", io_bits=io_bits)
    expected_chain = chain.infer_array(img)
    buf2 = bytearray(expected_chain.nbytes)
    oh2, ow2 = chain.infer_into(img, memoryview(buf2))
    assert (oh2, ow2) == expected_chain.shape[:2]
    assert np.array_equal(np.frombuffer(buf2, dtype=dtype).reshape(oh2, ow2, 3), expected_chain)
    with pytest.raises(ValueError, match="exceeds"):
        chain.infer_into(img, memoryview(bytearray(expected_chain.nbytes - 1)))


# Bugs caught: 0, False positives: 0
def test_subprocess_upscaler_real_worker_ring_buffer_non_page_aligned(tmp_path):
    pytest.importorskip("onnx")
    try:
        from upscale_cli.infer import OnnxUpscaler
    except ImportError:
        pytest.skip("onnxruntime not installed")

    # 20x16 -> 40x32x3 = 3840 bytes/slot; 3 slots = 11520 bytes (not 4096-aligned,
    # catching page-rounded SharedMemory size mismatches on Windows).
    model = _make_nearest_2x_onnx(tmp_path / "2x_ring.onnx")
    rng = np.random.default_rng(23)
    img_a = rng.integers(10, 120, size=(16, 20, 3), dtype=np.uint8)
    img_b = rng.integers(130, 240, size=(16, 20, 3), dtype=np.uint8)
    ref = OnnxUpscaler(str(model), ep="cpu", io_bits=8)
    exp_a = ref.infer_array(img_a)
    exp_b = ref.infer_array(img_b)

    worker = SubprocessUpscaler(
        str(model), ep="cpu", max_input_hw=(16, 20), io_bits=8, out_slots=3,
    )
    view_a = view_b = None
    rel_a = rel_b = None
    try:
        view_a, rel_a = worker.infer_leased(img_a)
        view_b, rel_b = worker.infer_leased(img_b)
        assert np.array_equal(view_a, exp_a)
        assert np.array_equal(view_b, exp_b)
    finally:
        del view_a, view_b
        if rel_a:
            rel_a()
        if rel_b:
            rel_b()
        worker.close()
