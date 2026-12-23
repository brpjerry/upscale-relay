from multiprocessing import shared_memory
import queue
import sys
import threading
from types import SimpleNamespace

import pytest

from upscale_cli import infer_worker


@pytest.mark.parametrize("failure", ["second_allocation", "startup"])
def test_failed_constructor_releases_every_shared_memory_allocation(tmp_path, monkeypatch, failure):
    original = shared_memory.SharedMemory
    names = []

    def allocate(**kwargs):
        if failure == "second_allocation" and names:
            raise OSError("allocation failed")
        block = original(**kwargs)
        names.append(block.name)
        return block

    def fail_start(_self):
        raise OSError("startup failed")

    monkeypatch.setattr(infer_worker, "_MAX_IN_BYTES", 48)
    monkeypatch.setattr(infer_worker, "_MAX_OUT_BYTES", 768)
    monkeypatch.setattr(shared_memory, "SharedMemory", allocate)
    monkeypatch.setattr(infer_worker.SubprocessUpscaler, "_start_worker", fail_start)
    try:
        with pytest.raises(OSError, match="failed"):
            infer_worker.SubprocessUpscaler(str(tmp_path / "model2x.onnx"))
        assert len(names) == (1 if failure == "second_allocation" else 2)
        for name in names:
            with pytest.raises(FileNotFoundError):
                original(name=name)
    finally:
        # Keep the test's failure path from leaving OS resources behind.
        for name in names:
            try:
                block = original(name=name)
            except FileNotFoundError:
                continue
            block.close()
            block.unlink()


def test_delayed_reply_stays_in_its_worker_generation(monkeypatch):
    eof = threading.Event()

    class Pipe:
        def readline(self):
            return b"READY 2 CPUExecutionProvider\n"

        def read(self, size):
            assert eof.wait(2)
            return b""

    worker = infer_worker.SubprocessUpscaler.__new__(infer_worker.SubprocessUpscaler)
    worker.tile_size = None
    worker.model_path = "unused"
    worker.ep = "cpu"
    worker._shm_in = worker._shm_out = SimpleNamespace(name="unused")
    worker._cancelled = threading.Event()
    monkeypatch.setattr(infer_worker.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(stdout=Pipe()))
    worker._start_worker()
    old_queue = worker._reply_q
    worker._reply_q = queue.Queue()
    eof.set()
    worker._reader.join(timeout=2)
    assert not worker._reader.is_alive()
    assert old_queue.get_nowait() is None
    assert worker._reply_q.empty()


def test_worker_restart_reaps_old_process_and_closes_its_pipes(tmp_path, monkeypatch):
    monkeypatch.setattr(infer_worker, "_MAX_IN_BYTES", 48)
    monkeypatch.setattr(infer_worker, "_MAX_OUT_BYTES", 768)
    script = "import time; print('READY 2 CPUExecutionProvider', flush=True); time.sleep(60)"
    monkeypatch.setattr(infer_worker, "build_worker_command", lambda *args: [sys.executable, "-c", script])
    worker = infer_worker.SubprocessUpscaler(str(tmp_path / "model2x.onnx"), ep="cpu")
    try:
        old_process, old_reader = worker._proc, worker._reader
        worker._kill()
        assert old_process.poll() is not None
        assert not old_reader.is_alive()
        assert old_process.stdin.closed and old_process.stdout.closed
        worker._start_worker()
        assert worker.active_provider == "CPUExecutionProvider"
        assert worker._reply_q.empty()
    finally:
        worker._kill()
        worker.close()
        worker.close()  # cleanup is safe after failed or repeated teardown


_PROVIDER_SWAP_WORKER = r'''
import struct, sys
from multiprocessing import shared_memory
generation, shm_out_name = sys.argv[1:]
provider = "TensorrtExecutionProvider" if generation == "1" else "CPUExecutionProvider"
print("READY 2 " + provider, flush=True)
while True:
    header = sys.stdin.buffer.read(8)
    if len(header) < 8:
        break
    h, w = struct.unpack("<II", header)
    if not h:
        break
    if generation == "1":
        sys.exit(7)  # the contained TensorRT crash
    block = shared_memory.SharedMemory(name=shm_out_name)
    block.buf[:h * w * 12] = bytes([127]) * (h * w * 12)
    block.close()
    sys.stdout.buffer.write(struct.pack("<II", h * 2, w * 2))
    sys.stdout.buffer.flush()
'''


def _provider_swap_workers(monkeypatch):
    monkeypatch.setattr(infer_worker, "_MAX_IN_BYTES", 48)
    monkeypatch.setattr(infer_worker, "_MAX_OUT_BYTES", 768)
    generations = []

    def command(_model, _ep, _tile, _shm_in, shm_out):
        generations.append(len(generations) + 1)
        return [sys.executable, "-c", _PROVIDER_SWAP_WORKER, str(generations[-1]), shm_out]

    monkeypatch.setattr(infer_worker, "build_worker_command", command)
    return generations


def test_recovered_worker_that_lost_the_gpu_is_rejected(tmp_path, monkeypatch):
    import functools
    import numpy as np

    generations = _provider_swap_workers(monkeypatch)
    worker = infer_worker.SubprocessUpscaler(
        str(tmp_path / "model2x.onnx"), ep="tensorrt",
        accept_provider=functools.partial(infer_worker.require_gpu_provider, ep="tensorrt"),
    )
    try:
        assert worker.active_provider == "TensorrtExecutionProvider"
        with pytest.raises(RuntimeError, match="needs GPU inference"):
            worker.infer_array(np.zeros((4, 4, 3), dtype=np.uint8))
        assert generations == [1, 2]
        assert worker._proc is None  # the CPU replacement was reaped, not kept
    finally:
        worker.close()


# Bugs caught: 0, False positives: 0
def test_a_worker_that_gets_ready_as_it_is_cancelled_is_not_kept(tmp_path, monkeypatch):
    # Its session is closing: the caller must not go on with it.
    _provider_swap_workers(monkeypatch)
    cancel, workers = threading.Event(), []
    start = infer_worker.SubprocessUpscaler._start_worker

    def ready_then_cancelled(self):
        start(self)
        workers.append(self._proc)
        cancel.set()

    monkeypatch.setattr(infer_worker.SubprocessUpscaler, "_start_worker", ready_then_cancelled)
    with pytest.raises(RuntimeError, match="closed"):
        infer_worker.SubprocessUpscaler(str(tmp_path / "model2x.onnx"), cancel=cancel)
    assert workers[0].poll() is not None


def test_recovery_keeps_deliberate_cpu_inference(tmp_path, monkeypatch):
    import functools
    import numpy as np

    generations = _provider_swap_workers(monkeypatch)
    worker = infer_worker.SubprocessUpscaler(
        str(tmp_path / "model2x.onnx"), ep="cpu",
        accept_provider=functools.partial(infer_worker.require_gpu_provider, ep="cpu"),
    )
    try:
        out = worker.infer_array(np.zeros((4, 4, 3), dtype=np.uint8))
        assert out.shape == (8, 8, 3) and int(out.min()) == 127
        assert generations == [1, 2]
        assert worker.active_provider == "CPUExecutionProvider"
    finally:
        worker.close()


_IDLE_DEATH_WORKER = r'''
import struct, sys
from upscale_cli.infer_worker import attach_shared_memory
generation, shm_out_name, die_after = sys.argv[1], sys.argv[2], int(sys.argv[3])
print("READY 2 CPUExecutionProvider", flush=True)
served = 0
while served < die_after:
    header = sys.stdin.buffer.read(8)
    if len(header) < 8:
        break
    h, w = struct.unpack("<II", header)
    if not h:
        break
    block = attach_shared_memory(shm_out_name)
    block.buf[:h * w * 12] = bytes([127]) * (h * w * 12)
    block.close()
    sys.stdout.buffer.write(struct.pack("<II", h * 2, w * 2))
    sys.stdout.buffer.flush()
    served += 1
sys.exit(9)  # dies while idle, not mid-frame
'''


def _idle_death_workers(monkeypatch, serve_counts):
    monkeypatch.setattr(infer_worker, "_MAX_IN_BYTES", 48)
    monkeypatch.setattr(infer_worker, "_MAX_OUT_BYTES", 768)
    generations = []

    def command(_model, _ep, _tile, _shm_in, shm_out):
        generations.append(len(generations) + 1)
        serve = serve_counts[len(generations) - 1]
        return [sys.executable, "-c", _IDLE_DEATH_WORKER, str(generations[-1]), shm_out, str(serve)]

    monkeypatch.setattr(infer_worker, "build_worker_command", command)
    return generations


def _wait_for_exit(worker):
    worker._proc.wait(timeout=10)


# Bugs caught: 1, False positives: 0
def test_worker_that_died_between_frames_is_replaced(tmp_path, monkeypatch):
    # A worker that is already gone when the next frame is written leaves
    # that frame's header in the stdin buffer; closing the pipe flushed it
    # again and the BrokenPipeError escaped the restart (seen on Linux by
    # SIGKILLing a TensorRT worker between frames).
    import numpy as np

    generations = _idle_death_workers(monkeypatch, [0, 100])
    worker = infer_worker.SubprocessUpscaler(str(tmp_path / "model2x.onnx"), ep="cpu")
    try:
        dead = worker._proc
        _wait_for_exit(worker)
        out = worker.infer_array(np.zeros((4, 4, 3), dtype=np.uint8))
        assert out.shape == (8, 8, 3) and int(out.min()) == 127
        assert generations == [1, 2]
        assert dead.stdin.closed and dead.stdout.closed
    finally:
        worker.close()


# Bugs caught: 1, False positives: 0
def test_close_after_the_worker_already_exited(tmp_path, monkeypatch):
    # Teardown must still confirm release when the worker is already gone:
    # an escaping BrokenPipeError marked the server "restart required".
    import numpy as np

    _idle_death_workers(monkeypatch, [1])
    worker = infer_worker.SubprocessUpscaler(str(tmp_path / "model2x.onnx"), ep="cpu")
    proc = worker._proc
    worker.infer_array(np.zeros((4, 4, 3), dtype=np.uint8))
    proc.wait(timeout=10)
    worker.close()
    assert worker._proc is None
    assert proc.stdin.closed and proc.stdout.closed


_RING_SLOT_WORKER = r'''
import struct, sys
from multiprocessing import shared_memory

shm_in_name, shm_out_name = sys.argv[1], sys.argv[2]
out_slots = int(sys.argv[sys.argv.index("--out-slots") + 1])
slot_bytes = int(sys.argv[sys.argv.index("--slot-bytes") + 1])
shm_in = shared_memory.SharedMemory(name=shm_in_name)
shm_out = shared_memory.SharedMemory(name=shm_out_name)
print("READY 2 CPUExecutionProvider", flush=True)
try:
    while True:
        hdr = sys.stdin.buffer.read(12)
        if len(hdr) < 12:
            break
        h, w, slot = struct.unpack("<III", hdr)
        if not h:
            break
        fill = shm_in.buf[0]
        nbytes = (h * 2) * (w * 2) * 3
        off = slot * slot_bytes
        shm_out.buf[off : off + nbytes] = bytes([fill]) * nbytes
        sys.stdout.buffer.write(struct.pack("<II", h * 2, w * 2))
        sys.stdout.buffer.flush()
finally:
    shm_in.close()
    shm_out.close()
'''


# Bugs caught: 1, False positives: 0
def test_subprocess_upscaler_ring_buffer_leases_distinct_slots_and_closes_cleanly(tmp_path, monkeypatch):
    import threading
    import numpy as np

    def command(_model, _ep, _tile, shm_in, shm_out):
        return [sys.executable, "-c", _RING_SLOT_WORKER, shm_in, shm_out]

    monkeypatch.setattr(infer_worker, "build_worker_command", command)
    worker = infer_worker.SubprocessUpscaler(
        str(tmp_path / "model2x.onnx"), ep="cpu", max_input_hw=(4, 4), out_slots=2,
    )
    try:
        a_in = np.full((4, 4, 3), 11, dtype=np.uint8)
        b_in = np.full((4, 4, 3), 22, dtype=np.uint8)
        c_in = np.full((4, 4, 3), 33, dtype=np.uint8)

        view_a, rel_a = worker.infer_leased(a_in)
        view_b, rel_b = worker.infer_leased(b_in)
        # Both leases coexist in separate ring slots without clobbering each other.
        assert int(view_a.min()) == 11 and int(view_a.max()) == 11
        assert int(view_b.min()) == 22 and int(view_b.max()) == 22

        # A third concurrent lease blocks until a slot is released or cancelled.
        err = []
        started = threading.Event()

        def waiter():
            started.set()
            try:
                view_c, rel_c = worker.infer_leased(c_in)
                assert int(view_c.min()) == 33 and int(view_c.max()) == 33
                del view_c
                rel_c()
            except BaseException as exc:
                err.append(exc)

        t = threading.Thread(target=waiter)
        t.start()
        assert started.wait(timeout=2)
        del view_a
        rel_a()
        rel_a()  # idempotent double-release must not duplicate slot tokens
        t.join(timeout=5)
        assert not t.is_alive()
        assert not err

        # Release remaining views so shm_out closes without BufferError.
        del view_b
        rel_b()
    finally:
        worker.close()


# Bugs caught: 0, False positives: 0
def test_subprocess_upscaler_cancel_leases_unblocks_waiting_caller(tmp_path, monkeypatch):
    import threading
    import numpy as np

    def command(_model, _ep, _tile, shm_in, shm_out):
        return [sys.executable, "-c", _RING_SLOT_WORKER, shm_in, shm_out]

    monkeypatch.setattr(infer_worker, "build_worker_command", command)
    worker = infer_worker.SubprocessUpscaler(
        str(tmp_path / "model2x.onnx"), ep="cpu", max_input_hw=(4, 4), out_slots=2,
    )
    view_a = view_b = None
    rel_a = rel_b = None
    try:
        inp = np.full((4, 4, 3), 7, dtype=np.uint8)
        view_a, rel_a = worker.infer_leased(inp)
        view_b, rel_b = worker.infer_leased(inp)

        caught = []
        t = threading.Thread(target=lambda: _capture_error(lambda: worker.infer_leased(inp), caught))
        t.start()
        worker.cancel_leases()
        t.join(timeout=5)
        assert not t.is_alive()
        assert len(caught) == 1 and isinstance(caught[0], RuntimeError)
    finally:
        del view_a, view_b
        if rel_a:
            rel_a()
        if rel_b:
            rel_b()
        worker.close()


# Answers a frame only once the file named by its last argument exists, after
# creating "<file>.busy" to say that it has one.
_HELD_WORKER = r'''
import pathlib, struct, sys, time
from upscale_cli.infer_worker import attach_shared_memory

shm_in = attach_shared_memory(sys.argv[1])
shm_out = attach_shared_memory(sys.argv[2])
answer = pathlib.Path(sys.argv[3])
print("READY 2 CPUExecutionProvider", flush=True)
while True:
    h, w = struct.unpack("<II", sys.stdin.buffer.read(8))
    if not h:
        break
    pathlib.Path(f"{answer}.busy").touch()
    while not answer.exists():
        time.sleep(0.01)
    nbytes = (h * 2) * (w * 2) * 3
    shm_out.buf[:nbytes] = bytes([shm_in.buf[0]]) * nbytes
    sys.stdout.buffer.write(struct.pack("<II", h * 2, w * 2))
    sys.stdout.buffer.flush()
shm_in.close()
shm_out.close()
'''


# Bugs caught: 0, False positives: 0
def test_close_lets_a_healthy_worker_finish_its_frame_and_stop_cleanly(tmp_path, monkeypatch):
    # Only a worker that stays silent is killed: one that answers after the
    # close was asked for keeps its frame, gets no other, and exits by itself.
    import time
    import numpy as np

    answer, busy = tmp_path / "answer", tmp_path / "answer.busy"

    def command(_model, _ep, _tile, shm_in, shm_out):
        return [sys.executable, "-c", _HELD_WORKER, shm_in, shm_out, str(answer)]

    monkeypatch.setattr(infer_worker, "build_worker_command", command)
    # The grace is not what is measured here; a loaded machine may be slow.
    monkeypatch.setattr(infer_worker.SubprocessUpscaler, "CLOSE_GRACE", 30.0)
    worker = infer_worker.SubprocessUpscaler(str(tmp_path / "model2x.onnx"), ep="cpu")
    proc = worker._proc
    frame = np.full((4, 4, 3), 7, dtype=np.uint8)
    frames, errors = [], []
    caller = threading.Thread(target=lambda: _capture_error(
        lambda: frames.append(worker.infer_array(frame)), errors))
    try:
        caller.start()
        deadline = time.monotonic() + 30
        while not busy.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert busy.exists()

        worker.cancel_leases()
        caller.join(timeout=0.5)
        assert caller.is_alive()  # still waiting for the frame under way
        answer.touch()
        caller.join(timeout=30)
        assert not caller.is_alive() and not errors
        assert frames[0].shape == (8, 8, 3) and int(frames[0].min()) == 7

        with pytest.raises(RuntimeError, match="closed"):
            worker.infer_array(frame)
    finally:
        answer.touch()
        worker.close()
    assert proc.returncode == 0


def _capture_error(fn, out: list):
    try:
        fn()
    except BaseException as exc:
        out.append(exc)
