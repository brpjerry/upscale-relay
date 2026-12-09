"""Server discovery, unified max_height stage filtering, and streaming for .multi.json presets."""

from __future__ import annotations

import asyncio
import json
import logging
from fractions import Fraction
from pathlib import Path

import aiohttp
import pytest

from ports import free_port_pair
from relay_client_core import RelayClient, SessionConfig
from relay_server.pipeline import Pipeline, VideoConfig
from relay_server.server import RelayServer, discover_models


def _make_1x_onnx(path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("in", TensorProto.FLOAT, [1, 3, "h", "w"])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, "h", "w"])
    w = helper.make_tensor("scale_rgb", TensorProto.FLOAT, [1, 3, 1, 1], [0.8, 0.9, 1.0])
    node = helper.make_node("Mul", ["in", "scale_rgb"], ["out"])
    graph = helper.make_graph([node], "s1x", [x], [y], initializer=[w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    onnx.save(model, str(path))
    return path


def _make_2x_onnx(path: Path) -> Path:
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("in", TensorProto.FLOAT, [1, 3, "h", "w"])
    y = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, "h2", "w2"])
    roi = helper.make_tensor("roi", TensorProto.FLOAT, [0], [])
    scales = helper.make_tensor("scales", TensorProto.FLOAT, [4], [1.0, 1.0, 2.0, 2.0])
    node = helper.make_node("Resize", ["in", "roi", "scales"], ["out"], mode="nearest")
    graph = helper.make_graph([node], "s2x", [x], [y], initializer=[roi, scales])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    onnx.save(model, str(path))
    return path


# Bugs caught: 0, False positives: 0
def test_discover_models_loads_valid_multi_presets_and_logs_missing(tmp_path, caplog):
    m0 = tmp_path / "1x_clean.onnx"
    m1 = tmp_path / "2x_sd.onnx"
    m2 = tmp_path / "2x_hd.onnx"
    for p in (m0, m1, m2):
        p.touch()

    good = tmp_path / "SD_Anime.multi.json"
    good.write_text(json.dumps({
        "stages": [
            {"model": m0.name, "channels": "chroma"},
            {"model": m1.name},
            {"model": m2.name},
        ],
    }), encoding="utf-8")

    missing = tmp_path / "Incomplete.multi.json"
    missing.write_text(json.dumps({
        "stages": [{"model": "absent_2x.onnx", "source": "https://example.invalid/dl"}],
    }), encoding="utf-8")

    collision = tmp_path / "2x_hd.multi.json"
    collision.write_text(json.dumps({"stages": [{"model": m1.name}]}), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="relay.server"):
        models = discover_models(str(tmp_path))

    assert "SD_Anime" in models
    assert models["SD_Anime"] == {
        "path": str(good),
        "scale_factor": 4,
        "multi": True,
    }
    assert "Incomplete" not in models
    assert models["2x_hd"]["path"] == str(m2)  # .onnx wins over colliding preset
    assert "absent_2x.onnx" in caplog.text
    assert "https://example.invalid/dl" in caplog.text
    assert "collides" in caplog.text


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("dims", [(3840, 2160), (3840, 1600)])
def test_pipeline_auto_passthrough_when_single_model_exceeds_max_height(tmp_path, dims):
    # No ONNX Runtime needed when max_height skips the model completely.
    model = tmp_path / "2x_dummy.onnx"
    model.touch()
    w, h = dims
    cfg = VideoConfig(codec="h264", extradata=None, width=w, height=h, time_base=Fraction(1, 1000))
    p = Pipeline(
        cfg, str(model), "lossless-ffv1", (w, h),
        emit=lambda pkt: None, on_error=lambda msg: None, ep="cpu",
    )
    try:
        assert p.upscaler is None
        assert p.model_skipped_by_bounds is True
        assert p.active_stage_names == []
        assert (p.out_w, p.out_h) == (w, h)
    finally:
        p.close()


# Bugs caught: 0, False positives: 0
def test_pipeline_filters_multi_model_stages_by_resolution(tmp_path):
    try:
        import upscale_cli.infer  # noqa: F401
    except ImportError:
        pytest.skip("onnxruntime not installed")

    m0 = _make_1x_onnx(tmp_path / "1x_clean.onnx")
    m1 = _make_2x_onnx(tmp_path / "2x_sd.onnx")
    m2 = _make_2x_onnx(tmp_path / "2x_hd.onnx")
    preset = tmp_path / "Adaptive.multi.json"
    preset.write_text(json.dumps({
        "max_height": 200,
        "stages": [
            {"model": m0.name, "max_height": 150, "channels": "chroma"},
            {"model": m1.name, "max_height": 60},
            {"model": m2.name, "max_height": 200},
        ],
    }), encoding="utf-8")

    # 64x48 -> all 3 stages active (4x -> 256x192)
    cfg_sd = VideoConfig(codec="h264", extradata=None, width=64, height=48, time_base=Fraction(1, 1000))
    p_sd = Pipeline(
        cfg_sd, str(preset), "lossless-ffv1", (256, 192),
        emit=lambda pkt: None, on_error=lambda msg: None, ep="cpu",
    )
    try:
        assert p_sd.model_skipped_by_bounds is False
        assert p_sd.active_stage_names == ["1x_clean (chroma)", "2x_sd", "2x_hd"]
        assert (p_sd.out_w, p_sd.out_h) == (256, 192)
    finally:
        p_sd.close()

    # 128x96 -> skips 2x_sd (> 60), runs 1x_clean + 2x_hd (2x -> 256x192)
    cfg_hd = VideoConfig(codec="h264", extradata=None, width=128, height=96, time_base=Fraction(1, 1000))
    p_hd = Pipeline(
        cfg_hd, str(preset), "lossless-ffv1", (256, 192),
        emit=lambda pkt: None, on_error=lambda msg: None, ep="cpu",
    )
    try:
        assert p_hd.model_skipped_by_bounds is False
        assert p_hd.active_stage_names == ["1x_clean (chroma)", "2x_hd"]
        assert (p_hd.out_w, p_hd.out_h) == (256, 192)
    finally:
        p_hd.close()

    # 320x240 -> exceeds top-level max_height 200 -> passthrough
    cfg_hi = VideoConfig(codec="h264", extradata=None, width=320, height=240, time_base=Fraction(1, 1000))
    p_hi = Pipeline(
        cfg_hi, str(preset), "lossless-ffv1", (320, 240),
        emit=lambda pkt: None, on_error=lambda msg: None, ep="cpu",
    )
    try:
        assert p_hi.upscaler is None
        assert p_hi.model_skipped_by_bounds is True
        assert p_hi.active_stage_names == []
    finally:
        p_hi.close()


# Bugs caught: 0, False positives: 0
def test_server_advertises_and_streams_multi_preset(tmp_path):
    try:
        import upscale_cli.infer  # noqa: F401
    except ImportError:
        pytest.skip("onnxruntime not installed")
    from upscale_cli.sample import make_sample

    m0 = _make_1x_onnx(tmp_path / "1x_clean.onnx")
    m1 = _make_2x_onnx(tmp_path / "2x_sd.onnx")
    m2 = _make_2x_onnx(tmp_path / "2x_hd.onnx")
    preset = tmp_path / "AnimeChain.multi.json"
    preset.write_text(json.dumps({
        "max_height": 100,
        "stages": [
            {"model": m0.name, "channels": "chroma"},
            {"model": m1.name},
            {"model": m2.name},
        ],
    }), encoding="utf-8")

    clip = tmp_path / "clip.mkv"
    make_sample(str(clip), frames=6, width=64, height=48, fps=24)

    async def scenario():
        server = RelayServer(str(tmp_path), free_port_pair(), ep="cpu")
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            caps = await client.connect()
            by_name = {m["name"]: m for m in caps["models"]}
            assert by_name["AnimeChain"] == {
                "name": "AnimeChain", "scale_factor": 4, "multi": True,
            }
            opened = await client.open_session(SessionConfig(
                path=str(clip), model="AnimeChain", quality_tier="lossless-ffv1",
                display_w=256, display_h=192, resume=False,
            ))
            assert (opened.downlink_width, opened.downlink_height) == (256, 192)
            assert opened.model_skipped_by_bounds is False
            async with aiohttp.ClientSession() as http:
                async with http.get(f"http://127.0.0.1:{server.port}/status") as resp:
                    status = await resp.json()
            assert "AnimeChain" in status["models"]
            sess_pipe = status["sessions"][0]["pipeline"]
            assert sess_pipe["active_stages"] == ["1x_clean (chroma)", "2x_sd", "2x_hd"]
            assert sess_pipe["model_skipped_by_bounds"] is False
        finally:
            await client.close()
            await server.stop()

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 1
def test_server_session_reports_passthrough_when_all_stages_skipped(tmp_path):
    from upscale_cli.sample import make_sample

    # No ONNX Runtime needed when max_height skips every stage.
    m1 = tmp_path / "2x_capped.onnx"
    m1.touch()
    (tmp_path / "2x_capped.json").write_text(json.dumps({
        "scale_factor": 2,
        "max_height": 32,
    }), encoding="utf-8")

    clip = tmp_path / "clip.mkv"
    make_sample(str(clip), frames=4, width=64, height=48, fps=24)

    async def scenario():
        server = RelayServer(str(tmp_path), free_port_pair(), ep="cpu")
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            await client.connect()
            opened = await client.open_session(SessionConfig(
                path=str(clip), model="2x_capped", quality_tier="lossless-ffv1",
                display_w=64, display_h=48, resume=False,
            ))
            assert (opened.downlink_width, opened.downlink_height) == (64, 48)
            assert opened.model_skipped_by_bounds is True
            async with aiohttp.ClientSession() as http:
                async with http.get(f"http://127.0.0.1:{server.port}/status") as resp:
                    status = await resp.json()
            sess_pipe = status["sessions"][0]["pipeline"]
            assert sess_pipe["active_stages"] == []
            assert sess_pipe["model_skipped_by_bounds"] is True
            assert sess_pipe["provider"] is None
        finally:
            await client.close()
            await server.stop()

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 1
@pytest.mark.parametrize("raw,expected", [
    ({}, False),
    ({"model_skipped_by_bounds": False}, False),
    ({"model_skipped_by_bounds": True}, True),
    ({"model_skipped_by_bounds": "yes"}, False),
])
def test_session_info_parses_model_skipped_by_bounds(raw, expected):
    client = RelayClient.__new__(RelayClient)
    msg = {
        "session_id": "s1",
        "media_port": 8591,
        "uplink_token": None,
        "downlink_token": "tok",
        "downlink_codec": "hevc",
        "downlink_width": 3840,
        "downlink_height": 2160,
        **raw,
    }
    cfg = SessionConfig(path="clip.mkv", model="2x_demo", quality_tier="lossless-ffv1",
                        display_w=3840, display_h=2160)
    info = client._session_info(msg, cfg, {}, "2x_demo", (3840, 2160))
    assert info.model == "2x_demo"
    assert info.model_skipped_by_bounds is expected
