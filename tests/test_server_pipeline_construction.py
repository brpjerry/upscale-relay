from fractions import Fraction
import json
import sys
from types import SimpleNamespace

import pytest

from relay_server.pipeline import Pipeline, VideoConfig
import relay_server.pipeline as pipeline_mod
import upscale_cli.infer_worker as worker_mod


@pytest.fixture(autouse=True)
def _isolated_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)


class _Owner:
    scale_factor = 2
    active_provider = "TensorrtExecutionProvider"

    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


@pytest.mark.parametrize("failure", ["provider", "encoder", "aux", "mux", "decoder"])
def test_constructor_releases_every_allocated_owner(monkeypatch, failure):
    allocated = []

    def fail():
        raise RuntimeError(failure)

    def upscaler(*_args, **_kwargs):
        owner = _Owner()
        allocated.append(owner)
        return owner

    def select_encoder(*_args, **_kwargs):
        if failure == "encoder":
            fail()
        return "ffv1", "yuv420p", {}

    def open_aux(*_args, **_kwargs):
        if failure == "aux":
            fail()
        owner = _Owner()
        allocated.append(owner)
        return owner

    def open_mux(pipeline):
        owner = _Owner()
        allocated.append(owner)
        pipeline._mux = owner
        if failure == "mux":
            fail()

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider"],
    ))
    monkeypatch.setattr(worker_mod, "SubprocessUpscaler", upscaler)
    monkeypatch.setattr(pipeline_mod, "select_encoder", select_encoder)
    monkeypatch.setattr(pipeline_mod.av, "open", open_aux)
    monkeypatch.setattr(Pipeline, "_open_mux", open_mux)
    monkeypatch.setattr(Pipeline, "_open_decoder", lambda _self: fail())
    if failure == "provider":
        monkeypatch.setattr(pipeline_mod, "_require_gpu_session", lambda *_args: fail())

    with pytest.raises(RuntimeError, match=failure):
        Pipeline(
            VideoConfig("h264", None, 32, 32, Fraction(1, 1000)),
            "model.onnx", "lossless-ffv1", (64, 64), lambda _: None, lambda _: None,
            aux_source_path="source.mkv",
        )
    # The encoder is chosen before anything native is allocated (its 8-bit
    # fallback decides the model's I/O).
    assert allocated if failure != "encoder" else not allocated
    assert all(owner.closed == 1 for owner in allocated)


def test_invalid_geometry_is_rejected_before_loading_model(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(ValueError, match="positive"):
        Pipeline(
            VideoConfig("h264", None, 32, 32, Fraction(1, 1000)),
            "model.onnx", "lossless-ffv1", (0, 64), lambda _: None, lambda _: None,
        )


def test_thread_start_failure_releases_constructor_owned_mux(monkeypatch):
    import threading

    mux, auxiliary = _Owner(), _Owner()
    monkeypatch.setattr(pipeline_mod, "select_encoder", lambda *_a, **_k: ("ffv1", "yuv420p", {}))
    monkeypatch.setattr(pipeline_mod.av, "open", lambda *_a, **_k: auxiliary)
    monkeypatch.setattr(Pipeline, "_open_mux", lambda self: setattr(self, "_mux", mux))
    monkeypatch.setattr(Pipeline, "_open_decoder", lambda _self: object())
    original_start = threading.Thread.start

    def start(thread):
        if thread.name == "pl-finish":
            raise RuntimeError("cannot start finish")
        return original_start(thread)

    monkeypatch.setattr(threading.Thread, "start", start)
    with pytest.raises(RuntimeError, match="cannot start finish"):
        Pipeline(
            VideoConfig("h264", None, 32, 32, Fraction(1, 1000)), None,
            "lossless-ffv1", (64, 64), lambda _: None, lambda _: None,
            aux_source_path="source.mkv",
        )
    assert mux.closed == 1
    assert auxiliary.closed == 1
    assert not any(t.name.startswith("pl-") for t in threading.enumerate())


def test_failed_construction_cleanup_preserves_owner_and_failed_barrier(monkeypatch):
    from relay_server.pipeline import PipelineConstructionError

    class Unreleased(_Owner):
        def close(self):
            self.closed += 1
            raise RuntimeError("worker still alive")

    owner = Unreleased()
    owner.scale_factor = None
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider"],
    ))
    monkeypatch.setattr(worker_mod, "SubprocessUpscaler", lambda *_a, **_k: owner)
    with pytest.raises(PipelineConstructionError, match="worker still alive") as caught:
        Pipeline(
            VideoConfig("h264", None, 32, 32, Fraction(1, 1000)), "model.onnx",
            "lossless-ffv1", (64, 64), lambda _: None, lambda _: None,
        )
    pipeline = caught.value.pipeline
    assert pipeline.upscaler is owner
    with pytest.raises(PipelineConstructionError):
        pipeline.close()
    assert owner.closed == 1


def test_failed_constructor_rollback_latches_server_restart(monkeypatch):
    import asyncio
    from relay_server.pipeline import PipelineConstructionError
    from relay_server.server import RelayServer
    from relay_server.session import Session
    import relay_server.session as session_mod

    async def scenario():
        class Ws:
            closed = False

            async def send_str(self, _value):
                pass

            async def close(self, **_kwargs):
                self.closed = True

        class Owner:
            construction_failed = True
            playing = False

            def close(self):
                raise failure

        owner = Owner()
        failure = PipelineConstructionError("rollback timed out", owner)

        def construct(*_args, **_kwargs):
            raise failure

        monkeypatch.setattr(session_mod, "Pipeline", construct)
        ws = Ws()
        server = RelayServer("missing-models", 0)
        session = Session(ws, {})
        server.sessions[session.id] = session
        await session.handle_open({"video": {
            "codec": "h264", "width": 32, "height": 32, "time_base": [1, 1000],
        }})
        assert not await server._close_control_session(session, ws, acknowledge=True)
        assert server.native_teardown_error["restart_required"] is True
        assert ws.closed

    asyncio.run(scenario())


def test_tensorrt_pipeline_checks_the_provider_of_every_worker_generation(monkeypatch):
    seen = {}

    def upscaler(*_args, **kwargs):
        seen.update(kwargs)
        return _Owner()

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider"],
    ))
    monkeypatch.setattr(worker_mod, "SubprocessUpscaler", upscaler)
    pipeline = Pipeline(
        VideoConfig("h264", None, 32, 32, Fraction(1, 1000)), "model.onnx",
        "lossless-ffv1", (64, 64), lambda _: None, lambda _: None, ep="auto",
    )
    try:
        accept = seen["accept_provider"]
        accept("TensorrtExecutionProvider")
        with pytest.raises(RuntimeError, match="needs GPU inference"):
            accept("CPUExecutionProvider")
    finally:
        pipeline.close()


# Bugs caught: 0, False positives: 0
def test_tensorrt_pipeline_passes_filtered_multi_stages_to_subprocess_upscaler(monkeypatch, tmp_path):
    seen = {}

    class _StageOwner(_Owner):
        def __init__(self, stages):
            super().__init__()
            self.scale_factor = 1
            for stage in stages:
                self.scale_factor *= stage.manifest.scale_factor

    def upscaler(*_args, **kwargs):
        seen.update(kwargs)
        return _StageOwner(kwargs["stages"])

    m0 = tmp_path / "1x_clean.onnx"
    m1 = tmp_path / "2x_sd.onnx"
    m2 = tmp_path / "2x_hd.onnx"
    for p in (m0, m1, m2):
        p.touch()
    preset = tmp_path / "Adaptive.multi.json"
    preset.write_text(json.dumps({
        "max_height": 200,
        "stages": [
            {"model": m0.name, "max_height": 150, "channels": "chroma"},
            {"model": m1.name, "max_height": 60},
            {"model": m2.name, "max_height": 200},
        ],
    }), encoding="utf-8")

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider"],
    ))
    monkeypatch.setattr(worker_mod, "SubprocessUpscaler", upscaler)
    pipeline = Pipeline(
        VideoConfig("h264", None, 128, 96, Fraction(1, 1000)), str(preset),
        "lossless-ffv1", (256, 192), lambda _: None, lambda _: None, ep="auto",
    )
    try:
        stages = seen["stages"]
        assert [s.model_path.name for s in stages] == ["1x_clean.onnx", "2x_hd.onnx"]
        assert [s.channels for s in stages] == ["chroma", "rgb"]
        assert seen["max_input_hw"] == (96, 128)
        assert pipeline.upscaler.scale_factor == 2
        assert pipeline.active_stage_names == ["1x_clean (chroma)", "2x_hd"]
        assert (pipeline.out_w, pipeline.out_h) == (256, 192)
    finally:
        pipeline.close()


# Bugs caught: 0, False positives: 0
@pytest.mark.parametrize("rgb_format,dtype", [("rgb24", "uint8"), ("rgb48le", "<u2")])
def test_pipeline_rgb_to_video_frame_matches_from_ndarray_and_reuses_scratch(rgb_format, dtype):
    import av
    import numpy as np

    pipeline = Pipeline.__new__(Pipeline)
    pipeline._rgb_format = rgb_format
    pipeline._finish_rgb_frame = None
    pipeline.out_w = 34
    pipeline.out_h = 18
    pipeline._enc_pix_fmt = "yuv420p"

    # Non-64-aligned width exercises padded plane.line_size > row_bytes.
    rng = np.random.default_rng(7)
    hi = 65536 if rgb_format == "rgb48le" else 256
    arr1 = rng.integers(0, hi, size=(18, 34, 3), dtype=dtype)
    arr2 = rng.integers(0, hi, size=(18, 34, 3), dtype=dtype)

    f1 = pipeline._rgb_to_video_frame(arr1)
    ref1 = av.VideoFrame.from_ndarray(arr1, format=rgb_format)
    assert np.array_equal(f1.to_ndarray(format=rgb_format), ref1.to_ndarray(format=rgb_format))

    f2 = pipeline._rgb_to_video_frame(arr2)
    assert f2 is f1  # reused when to_output will reformat to _enc_pix_fmt
    assert np.array_equal(f2.to_ndarray(format=rgb_format), arr2)

    # Non-contiguous cover-mode crop slice copies in one pass with exact pixels.
    crop = arr1[2:14, 3:29]
    assert not crop.flags.c_contiguous
    f_crop = pipeline._rgb_to_video_frame(crop)
    assert np.array_equal(f_crop.to_ndarray(format=rgb_format), np.ascontiguousarray(crop))

    # When no reformat happens, each call returns a distinct VideoFrame.
    pipeline._enc_pix_fmt = rgb_format
    f3 = pipeline._rgb_to_video_frame(arr1)
    f4 = pipeline._rgb_to_video_frame(arr2)
    assert f3 is not f4
    assert np.array_equal(f3.to_ndarray(format=rgb_format), arr1)
    assert np.array_equal(f4.to_ndarray(format=rgb_format), arr2)


# Bugs caught: 0, False positives: 0
def test_pipeline_releases_leased_frames_on_close_and_records_rgb_stage(monkeypatch, tmp_path):
    import threading
    import av
    import numpy as np

    class _LeasingUpscaler(_Owner):
        def __init__(self):
            super().__init__()
            self.lock = threading.Lock()
            self.active_leases = 0
            self.total_leases = 0
            self.cancelled = False
            self.leases_at_close = None

        def infer_leased(self, rgb):
            with self.lock:
                self.active_leases += 1
                self.total_leases += 1
            out = np.repeat(np.repeat(rgb, 2, axis=0), 2, axis=1)
            released = False

            def release():
                nonlocal released
                if not released:
                    released = True
                    with self.lock:
                        self.active_leases -= 1

            return out, release

        def cancel_leases(self):
            self.cancelled = True

        def close(self):
            with self.lock:
                self.leases_at_close = self.active_leases
            super().close()

    owner = _LeasingUpscaler()
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        get_available_providers=lambda: ["TensorrtExecutionProvider"],
    ))
    monkeypatch.setattr(worker_mod, "SubprocessUpscaler", lambda *_a, **_k: owner)

    pipeline = Pipeline(
        VideoConfig("h264", None, 32, 32, Fraction(1, 1000)), "model.onnx",
        "lossless-ffv1", (64, 64), lambda _: None, lambda _: None, ep="auto",
    )
    try:
        # Drive _put_decoded directly with a real VideoFrame so decode-thread
        # RGB conversion and stage_ms["rgb"] are exercised.
        src = av.VideoFrame(32, 32, "yuv420p")
        src.pts = 0
        src.time_base = Fraction(1, 1000)
        pipeline._put_decoded(src, epoch=0)

        # Also plant a stale-epoch leased frame directly in _q_up and a live
        # leased frame to verify close() drains and releases every lease before
        # upscaler.close() runs.
        _, rel_stale = owner.infer_leased(np.zeros((32, 32, 3), dtype=np.uint8))
        pipeline._q_up.put(pipeline_mod._Frame(epoch=-1, pts=1, rgb=np.zeros((64, 64, 3), dtype=np.uint8), release_rgb=rel_stale))
        # Wait briefly for the normal frame to pass through _infer_work.
        deadline = __import__("time").perf_counter() + 5.0
        while owner.total_leases < 2 and __import__("time").perf_counter() < deadline:
            __import__("time").sleep(0.01)
        assert "rgb" in pipeline.stats.stage_report()
    finally:
        pipeline.close()

    assert owner.cancelled is True
    assert owner.leases_at_close == 0
    assert owner.active_leases == 0
