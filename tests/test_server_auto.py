"""The relay server's "Auto" virtual model: advertising, reserved name, sessions and /status."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pytest

from ports import free_port_pair
from relay_client_core import RelayClient, SessionConfig
from relay_client_core.client import ServerError
from relay_server.pipeline import AutoPreset, Pipeline, VideoConfig
from relay_server.server import RelayServer, discover_auto, discover_models
from upscale_cli.auto_config import INVALID_MESSAGE, load_auto_config
from upscale_cli.manifest import combined_scale_factor
import upscale_cli.infer_worker as worker_mod


def _model(models: Path, name: str, scale: int, **sidecar) -> None:
    # No ONNX graph needed: discovery and stage resolution read the sidecar.
    (models / f"{name}.onnx").touch()
    (models / f"{name}.json").write_text(
        json.dumps({"scale_factor": scale, **sidecar}), encoding="utf-8",
    )


def _preset(models: Path, name: str, stages: list[str]) -> None:
    (models / f"{name}.multi.json").write_text(
        json.dumps({"stages": [{"model": f"{s}.onnx"} for s in stages]}), encoding="utf-8",
    )


def _auto(models: Path, *ranges: tuple[int | None, str]) -> None:
    (models / "auto.json").write_text(json.dumps({
        "ranges": [{"max_height": bound, "model": model} for bound, model in ranges],
    }), encoding="utf-8")


@pytest.fixture
def models(tmp_path: Path) -> Path:
    """The owner's reference models (Auto design): A-F are 2x, H is 1x."""
    for name in "ABCDEF":
        _model(tmp_path, name, 2)
    _model(tmp_path, "H", 1)
    _preset(tmp_path, "SD_ABC", ["A", "B", "C"])
    _preset(tmp_path, "HD_DE", ["D", "E"])
    _preset(tmp_path, "FH", ["F", "H"])
    return tmp_path


def _reference_auto(models: Path) -> None:
    _auto(models, (479, "SD_ABC"), (720, "HD_DE"), (1440, "FH"), (None, "passthrough"))


async def _capabilities_and_status(models: Path) -> tuple[dict, dict]:
    server = RelayServer(str(models), free_port_pair(), ep="cpu")
    await server.start()
    client = RelayClient("127.0.0.1", server.port)
    try:
        caps = await client.connect()
        async with aiohttp.ClientSession() as http:
            async with http.get(f"http://127.0.0.1:{server.port}/status") as resp:
                status = await resp.json()
        return caps, status
    finally:
        await client.close()
        await server.stop()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("case", ["valid", "no_file", "missing_model", "malformed"])
def test_capabilities_advertise_auto_first_only_for_a_valid_config(models, caplog, case):
    if case == "valid":
        _reference_auto(models)
    elif case == "missing_model":
        _auto(models, (720, "Gone"), (None, "passthrough"))
    elif case == "malformed":
        (models / "auto.json").write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="relay.server"):
        caps, status = asyncio.run(_capabilities_and_status(models))

    names = [m["name"] for m in caps["models"]]
    auto_warnings = [
        r.getMessage() for r in caplog.records
        if r.levelno >= logging.WARNING and r.getMessage().startswith("Auto disabled")
    ]
    if case == "valid":
        # No scale_factor and no multi: Android shows bare "Auto". First: the
        # entry clients fall back to when they have no usable saved model.
        assert caps["models"][0] == {"name": "Auto", "auto": True}
        assert names.count("Auto") == 1
        assert status["models"][0] == "Auto"
        assert auto_warnings == []
    else:
        assert "Auto" not in names
        assert "Auto" not in status["models"]
    # Everything else is advertised as before.
    assert {"SD_ABC", "HD_DE", "FH", "A", "H", "passthrough"} <= set(names)
    assert names[-1] == "passthrough"
    if case == "no_file":
        assert auto_warnings == []
    elif case == "missing_model":
        assert auto_warnings == [
            f"Auto disabled: the range up to 720 lines uses 'Gone', which was not found in {models}",
        ]
    elif case == "malformed":
        assert auto_warnings == [INVALID_MESSAGE]


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("reserved", ["onnx", "multi"])
def test_auto_name_is_reserved_only_while_auto_is_valid(models, caplog, reserved):
    if reserved == "onnx":
        _model(models, "Auto", 2)
    else:
        _preset(models, "Auto", ["A"])

    # Without an Auto config an "Auto" model is an ordinary model, as before.
    info, config = discover_auto(str(models), discover_models(str(models)))
    assert config is None
    assert "Auto" in info

    _reference_auto(models)
    with caplog.at_level(logging.WARNING, logger="relay.server"):
        info, config = discover_auto(str(models), discover_models(str(models)))
    assert config == load_auto_config(models)
    assert "Auto" not in info
    assert "SD_ABC" in info
    assert "reserved" in caplog.text
    assert ("Auto.onnx" if reserved == "onnx" else "Auto.multi.json") in caplog.text


class _StageRecorder:
    """Stands in for the TensorRT worker facade; records the stages it was given."""

    active_provider = "TensorrtExecutionProvider"

    def __init__(self, model_path, **kwargs):
        self.model_path = model_path
        self.stages = list(kwargs["stages"])
        self.scale_factor = combined_scale_factor(self.stages)

    def close(self):
        pass


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    ("display", "source", "fit_mode", "sar", "range_max", "range_model", "expected", "out"),
    [
        ((1920, 1080), (640, 360), "fit", 1, 479, "SD_ABC", ["A", "B"], (1920, 1080)),
        ((2560, 1440), (1920, 1080), "fit", 1, 1440, "FH", ["F", "H"], (2560, 1440)),
        ((1280, 720), (1920, 1080), "fit", 1, 1440, "FH", ["H"], (1280, 720)),
        # The output is 2-pixel aligned: an odd display one pixel larger
        # than the source enlarges nothing, so the 2x stage is not run.
        ((1921, 1081), (1920, 1080), "fit", 1, 1440, "FH", ["H"], (1920, 1080)),
        # A scope source fills a 16:9 screen only in cover mode.
        ((1920, 1080), (1920, 800), "cover", 1, 1440, "FH", ["F", "H"], (1920, 1080)),
        ((1920, 1080), (1920, 800), "fit", 1, 1440, "FH", ["H"], (1920, 800)),
        # Anamorphic 16:9 DVD: after D it displays 1707 wide, past 1600 (at
        # square pixels, 1440 wide, E would still run).
        ((1600, 1080), (720, 480), "fit", Fraction(32, 27), 720, "HD_DE", ["D"], (1600, 900)),
        ((1600, 1080), (720, 480), "fit", 1, 720, "HD_DE", ["D", "E"], (1600, 1066)),
    ],
)
def test_auto_pipeline_runs_the_trimmed_chain_of_the_source_range(
    models, monkeypatch, display, source, fit_mode, sar, range_max, range_model, expected, out,
):
    # The production TensorRT path, with the worker replaced: no ONNX Runtime.
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider"],
    ))
    monkeypatch.setattr(worker_mod, "SubprocessUpscaler", _StageRecorder)
    _reference_auto(models)
    info, config = discover_auto(str(models), discover_models(str(models)))
    auto = AutoPreset(config, {name: i["path"] for name, i in info.items()})

    w, h = source
    p = Pipeline(
        VideoConfig("h264", None, w, h, Fraction(1, 1000), sample_aspect_ratio=Fraction(sar)),
        None, "lossless-ffv1", display, lambda _: None, lambda _: None,
        fit_mode=fit_mode, auto=auto,
    )
    try:
        assert p.auto == {"range_max_height": range_max, "model": range_model}
        assert p.active_stage_names == expected
        assert [s.model_path.stem for s in p.upscaler.stages] == expected
        assert p.upscaler.model_path == info[range_model]["path"]
        assert p.model_skipped_by_bounds is False
        assert (p.out_w, p.out_h) == out
    finally:
        p.close()


# Bugs caught: 0, False positives: 0
def test_non_auto_pipeline_has_no_auto_block(models):
    p = Pipeline(
        VideoConfig("h264", None, 64, 48, Fraction(1, 1000)),
        None, "lossless-ffv1", (64, 48), lambda _: None, lambda _: None,
    )
    try:
        assert p.auto is None
        assert p.active_stage_names == []
    finally:
        p.close()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize(
    ("ranges", "display", "auto_block", "skipped_by_bounds"),
    [
        # 64x48 counts as 48 lines: above 32, so the passthrough range.
        ([(32, "Capped"), (None, "passthrough")], (128, 96),
         {"range_max_height": None, "model": "passthrough"}, False),
        # The range's model is outside its own max_height: bounds emptied it.
        ([(479, "Capped"), (None, "passthrough")], (128, 96),
         {"range_max_height": 479, "model": "Capped"}, True),
        # A display no larger than the source needs no 2x stage: trimmed away.
        ([(479, "Wide"), (None, "passthrough")], (64, 48),
         {"range_max_height": 479, "model": "Wide"}, False),
    ],
)
def test_auto_session_without_stages_runs_passthrough_and_reports_auto(
    tmp_path, ranges, display, auto_block, skipped_by_bounds,
):
    from upscale_cli.sample import make_sample

    _model(tmp_path, "Capped", 2, max_height=32)
    _model(tmp_path, "Wide", 2)
    _auto(tmp_path, *ranges)
    clip = tmp_path / "clip.mkv"
    make_sample(str(clip), frames=4, width=64, height=48, fps=24)

    async def scenario():
        server = RelayServer(str(tmp_path), free_port_pair(), ep="cpu")
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            caps = await client.connect()
            assert caps["models"][0]["name"] == "Auto"
            opened = await client.open_session(SessionConfig(
                path=str(clip), model="Auto", quality_tier="lossless-ffv1",
                display_w=display[0], display_h=display[1], resume=False,
            ))
            assert opened.model_skipped_by_bounds is skipped_by_bounds
            async with aiohttp.ClientSession() as http:
                async with http.get(f"http://127.0.0.1:{server.port}/status") as resp:
                    status = await resp.json()
            assert status["models"][0] == "Auto"
            sess_pipe = status["sessions"][0]["pipeline"]
            assert sess_pipe["auto"] == auto_block
            assert sess_pipe["active_stages"] == []
            assert sess_pipe["model_skipped_by_bounds"] is skipped_by_bounds
            assert sess_pipe["provider"] is None
        finally:
            await client.close()
            await server.stop()

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_auto_session_rejected_as_unknown_model_when_not_advertised(tmp_path):
    from upscale_cli.sample import make_sample

    _model(tmp_path, "Wide", 2)
    clip = tmp_path / "clip.mkv"
    make_sample(str(clip), frames=4, width=64, height=48, fps=24)

    async def scenario():
        server = RelayServer(str(tmp_path), free_port_pair(), ep="cpu")
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            caps = await client.connect()
            assert "Auto" not in [m["name"] for m in caps["models"]]
            with pytest.raises(ServerError) as err:
                await client.open_session(SessionConfig(
                    path=str(clip), model="Auto", quality_tier="lossless-ffv1",
                    display_w=64, display_h=48, resume=False,
                ))
            assert err.value.code == "unknown_model"
        finally:
            await client.close()
            await server.stop()

    asyncio.run(scenario())


# Bugs caught: 0, False positives: 0
def test_non_auto_session_status_has_no_auto_block(tmp_path):
    from upscale_cli.sample import make_sample

    _model(tmp_path, "Wide", 2)
    _auto(tmp_path, (479, "Wide"), (None, "passthrough"))
    clip = tmp_path / "clip.mkv"
    make_sample(str(clip), frames=4, width=64, height=48, fps=24)

    async def scenario():
        server = RelayServer(str(tmp_path), free_port_pair(), ep="cpu")
        await server.start()
        client = RelayClient("127.0.0.1", server.port)
        try:
            await client.connect()
            await client.open_session(SessionConfig(
                path=str(clip), model="passthrough", quality_tier="lossless-ffv1",
                display_w=64, display_h=48, resume=False,
            ))
            async with aiohttp.ClientSession() as http:
                async with http.get(f"http://127.0.0.1:{server.port}/status") as resp:
                    status = await resp.json()
            assert "auto" not in status["sessions"][0]["pipeline"]
        finally:
            await client.close()
            await server.stop()

    asyncio.run(scenario())
