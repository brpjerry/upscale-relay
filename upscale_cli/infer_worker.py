"""Process-isolated inference.

The ORT TensorRT EP on this stack (Windows / Blackwell / TRT 10.9-10.13)
corrupts the process heap under sustained streaming — reproducibly crashing
*other* components (usually the libav decoder) seconds in, even single-
threaded. Isolating the session in a worker process contains the blast
radius: frames cross over shared memory, and a worker crash is a recoverable
error instead of a dead server.

Worker protocol (over stdin/stdout pipes, payloads in SharedMemory):
  parent -> worker: 8 bytes <u32 h><u32 w>   frame is in shm_in, rgb24 HWC
  worker -> parent: 8 bytes <u32 h2><u32 w2> result in shm_out, rgb24 HWC
  (rgb48le, uint16 HWC, both ways for a worker started with --io-bits 16)
  h == 0 means shutdown. Worker prints "READY <scale>" on stdout at startup
  (after the session + probe are up, i.e. after any engine build).
"""

from __future__ import annotations

import json
import os
import queue
import struct
import subprocess
import sys
import threading
import time
from contextlib import suppress
from multiprocessing import shared_memory
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

_HDR = struct.Struct("<II")
_SLOT_REQ_HDR = struct.Struct("<III")
FROZEN_WORKER_ARG = "--upscale-infer-worker"
_NVIDIA_PROVIDERS = {
    "TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider",
}

# Providers that actually execute on the GPU.  CPUExecutionProvider appearing
# in a session is normal and required — ORT runs ops the GPU provider does not
# implement there — so what matters is which provider comes *first*, i.e. won
# the bulk of the graph.
#
# This lives here rather than beside the EP tables in upscale_cli.infer because
# that module imports onnxruntime at import time; the server must be able to
# ask this question without dragging ORT in, and so must CI, which has no GPU
# stack installed at all.
_GPU_PROVIDERS = frozenset({
    "TensorrtExecutionProvider", "CUDAExecutionProvider", "DmlExecutionProvider",
})


def attach_shared_memory(name: str) -> shared_memory.SharedMemory:
    """Attach to a block the parent created, which only the parent unlinks.

    On POSIX a plain attach registers the block with this process's resource
    tracker, which unlinks it when the worker exits.  A replacement worker
    attaches to the same names, so after a crash it found them gone, and every
    worker exit logged the parent's blocks as leaked.  Windows has no tracker.
    """
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    block = shared_memory.SharedMemory(name=name)
    if os.name == "posix":
        from multiprocessing import resource_tracker

        resource_tracker.unregister(block._name, "shared_memory")
    return block


def is_gpu_provider(name: str | None) -> bool:
    """True when `name` executes on the GPU.

    ort.get_available_providers() reports what the build registers, not what
    can actually load: a TensorRT provider whose CUDA libraries are missing is
    still listed, and the session then quietly falls back to CPU.  Callers that
    need real GPU execution must check the provider a session ended up with.
    """
    return name in _GPU_PROVIDERS


def require_gpu_provider(provider: str | None, ep: str) -> None:
    """Refuse inference that landed on the CPU unless ``--ep cpu`` asked for it.

    Relaying is a realtime job, and CPU inference is roughly two orders of
    magnitude short of it — a session that falls back does not degrade, it
    stops being usable.  The check is on the provider a session actually got,
    because the availability list still reports a TensorRT provider whose
    native libraries failed to load; the fallback is otherwise silent, and
    reads as an unexplained slowdown.  A restarted worker is a new session and
    must pass the same check.
    """
    if ep == "cpu" or is_gpu_provider(provider):
        return
    raise RuntimeError(
        f"inference fell back to {provider or 'an unknown provider'} with --ep "
        f"{ep}; the relay needs GPU inference. Check that the NVIDIA runtime "
        "installed cleanly (its libraries can be registered but still fail to "
        "load), or pass --ep cpu to accept CPU speeds deliberately."
    )

# Default input capacity = TRT profile max; output capacity covers scale 4x.
# A facade told about a larger source sizes its buffers for that source
# instead: the worker tiles anything beyond the profile itself.
_MAX_IN = (1440, 2560)
_MAX_IN_BYTES = _MAX_IN[0] * _MAX_IN[1] * 3
_MAX_OUT_BYTES = _MAX_IN_BYTES * 16  # 4x scale in both dims


def worker_main(argv: list[str] | None = None) -> int:
    import argparse

    if argv == ["--check"]:
        return 0
    if argv == ["--onnx-check"]:
        import onnx

        if not getattr(onnx, "__version__", None):
            return 2
        return 0
    if argv == ["--provider-check"]:
        return provider_check()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--stages-json")
    parser.add_argument("--ep", default="tensorrt")
    parser.add_argument("--tile", default="none")
    parser.add_argument("--shm-in", required=True)
    parser.add_argument("--shm-out", required=True)
    parser.add_argument("--io-bits", type=int, choices=(8, 16), default=8)
    parser.add_argument("--out-slots", type=int, default=1)
    parser.add_argument("--slot-bytes", type=int, default=0)
    args = parser.parse_args(argv)
    if args.out_slots < 1:
        parser.error("--out-slots must be >= 1")
    if args.slot_bytes < 0:
        parser.error("--slot-bytes must be >= 0")
    if not args.model and not args.stages_json:
        parser.error("either --model or --stages-json is required")

    from upscale_cli.infer import ChainedUpscaler, OnnxUpscaler
    from upscale_cli.manifest import ModelManifest, ResolvedStage, is_multi_manifest, load_model_spec

    tile = None if args.tile in ("none", "None") else (
        "auto" if args.tile == "auto" else int(args.tile))
    if args.stages_json:
        raw_stages = json.loads(args.stages_json)
        resolved = [
            ResolvedStage(
                model_path=Path(entry["model"]),
                manifest=ModelManifest.load(entry["model"]),
                channels=entry.get("channels", "rgb"),
            )
            for entry in raw_stages
        ]
        if len(resolved) == 1:
            up = OnnxUpscaler(
                str(resolved[0].model_path), ep=args.ep, tile_size=tile,
                io_bits=args.io_bits, channels=resolved[0].channels,
            )
        else:
            up = ChainedUpscaler(resolved, ep=args.ep, tile_size=tile, io_bits=args.io_bits)
    elif is_multi_manifest(args.model):
        spec = load_model_spec(args.model)
        if len(spec.stages) == 1:
            up = OnnxUpscaler(
                str(spec.stages[0].model_path), ep=args.ep, tile_size=tile,
                io_bits=args.io_bits, channels=spec.stages[0].channels,
            )
        else:
            up = ChainedUpscaler(spec.stages, ep=args.ep, tile_size=tile, io_bits=args.io_bits)
    else:
        up = OnnxUpscaler(args.model, ep=args.ep, tile_size=tile, io_bits=args.io_bits)
    sample = np.dtype("<u2") if args.io_bits == 16 else np.dtype(np.uint8)

    shm_in = attach_shared_memory(args.shm_in)
    shm_out = attach_shared_memory(args.shm_out)
    # PyInstaller's --windowed bootloader may leave the Python stream objects
    # as None even though Popen attached OS pipe handles. Open the inherited
    # descriptors directly in that case so the GUI binary can host a worker.
    stdin = sys.stdin.buffer if sys.stdin is not None else os.fdopen(0, "rb", buffering=0)
    stdout = sys.stdout.buffer if sys.stdout is not None else os.fdopen(1, "wb", buffering=0)
    # The provider the session actually got travels with READY: the parent
    # cannot see it otherwise, and it is the only reliable evidence that this
    # worker is running on the GPU rather than having fallen back to CPU.
    stdout.write(
        f"READY {up.scale_factor or 0} {up.active_provider}\n".encode("ascii")
    )
    stdout.flush()

    req_hdr = _SLOT_REQ_HDR if args.out_slots > 1 else _HDR
    if args.slot_bytes:
        slot_bytes = args.slot_bytes
    elif args.out_slots == 1:
        slot_bytes = len(shm_out.buf)
    else:
        raise ValueError("--slot-bytes is required when --out-slots > 1")
    if slot_bytes * args.out_slots > len(shm_out.buf):
        raise ValueError(
            f"out_slots={args.out_slots} * slot_bytes={slot_bytes} exceeds "
            f"shm_out size {len(shm_out.buf)}"
        )
    try:
        while True:
            hdr = stdin.read(req_hdr.size)
            if len(hdr) < req_hdr.size:
                return 0
            if args.out_slots > 1:
                h, w, slot = _SLOT_REQ_HDR.unpack(hdr)
            else:
                h, w = _HDR.unpack(hdr)
                slot = 0
            if h == 0:
                return 0
            if slot >= args.out_slots:
                raise ValueError(f"invalid output slot {slot} for out_slots={args.out_slots}")
            rgb = np.ndarray((h, w, 3), dtype=sample, buffer=shm_in.buf)
            slot_buf = shm_out.buf[slot * slot_bytes : (slot + 1) * slot_bytes]
            try:
                oh, ow = up.infer_into(rgb, slot_buf)
            finally:
                del slot_buf
                del rgb
            stdout.write(_HDR.pack(oh, ow))
            stdout.flush()
    finally:
        shm_in.close()
        shm_out.close()


def parse_ready_provider(line: bytes) -> str | None:
    """Execution provider named in a worker's READY line, None if absent.

    The provider the worker's session actually got cannot be observed from the
    parent process any other way.
    """
    parts = line.decode("ascii", "replace").split()
    return parts[2] if len(parts) > 2 else None


def provider_check() -> int:
    """Verify the frozen NVIDIA runtime imports and registers every fallback."""
    from upscale_cli.infer import ort
    from relay_server.runtime_bootstrap import verify_native_runtime

    available = set(ort.get_available_providers())
    missing = _NVIDIA_PROVIDERS - available
    if missing:
        print(
            f"missing packaged providers: {sorted(missing)}; available: {sorted(available)}",
            file=sys.stderr,
        )
        return 2
    verify_native_runtime()
    return 0


class WorkerNotStopped(RuntimeError):
    """A worker that never became usable could not be stopped either: it may
    still hold GPU memory."""


class SubprocessUpscaler:
    """OnnxUpscaler-compatible facade running inference out-of-process.

    Restarts the worker once on crash/timeout; a second consecutive failure
    raises (surfaced as a session error, never a dead server).
    """

    FIRST_FRAME_TIMEOUT = 300.0  # cold TensorRT engine build
    FRAME_TIMEOUT = 60.0
    # What a frame already in the worker gets once a close was asked for. A
    # healthy worker answers well within it and is then stopped cleanly.
    CLOSE_GRACE = 2.0
    _accept_provider: Callable[[str | None], None] | None = None
    _max_in = _MAX_IN
    io_bits = 8
    _sample = np.dtype(np.uint8)
    _stages: tuple = ()
    _out_slots = 1
    _slot_bytes = 0

    def __init__(self, model_path: str | None = None, ep: str = "tensorrt",
                 tile_size: int | str | None = None, *,
                 max_input_hw: tuple[int, int] | None = None,
                 accept_provider: Callable[[str | None], None] | None = None,
                 io_bits: int = 8,
                 stages: Sequence | None = None,
                 out_slots: int = 1,
                 cancel: threading.Event | None = None):
        """``max_input_hw`` is the largest frame the caller will send, when it
        can exceed the default 2560x1440 capacity.  ``accept_provider`` sees
        the provider of every worker generation, the initial one and each
        crash replacement, and raises to refuse it.  ``io_bits`` 16 exchanges
        rgb48le (uint16) frames, as ``OnnxUpscaler`` does.  ``stages`` passes
        pre-resolved ``ResolvedStage`` entries for single or multi-model runs.
        ``out_slots`` > 1 turns ``shm_out`` into a ring buffer so callers using
        ``infer_leased`` avoid copying each upscaled frame out of shared memory.
        ``cancel`` is for whoever cannot call ``cancel_leases`` yet, because
        this constructor waits for the worker to start: setting it kills the
        worker, and the constructor raises."""
        from upscale_cli.manifest import combined_scale_factor, load_model_spec

        if io_bits not in (8, 16):
            raise ValueError("io_bits must be 8 or 16")
        if out_slots < 1:
            raise ValueError("out_slots must be >= 1")
        if stages is not None:
            if not stages:
                raise ValueError("stages must be non-empty")
            self._stages = tuple(stages)
            self.model_path = model_path or str(self._stages[0].model_path)
            self.manifest = self._stages[0].manifest if len(self._stages) == 1 else None
        else:
            if not model_path:
                raise ValueError("either model_path or stages is required")
            self.model_path = model_path
            spec = load_model_spec(model_path)
            self._stages = spec.stages
            self.manifest = spec.stages[0].manifest if not spec.is_multi else None
        for stage in self._stages:
            if stage.manifest.scale_factor is None:
                raise ValueError(f"model {stage.model_path} needs a manifest with scale_factor")
        self.ep = ep
        self.tile_size = tile_size
        self.io_bits = io_bits
        self._out_slots = out_slots
        self._sample = np.dtype("<u2") if io_bits == 16 else np.dtype(np.uint8)
        self._accept_provider = accept_provider
        self.scale_factor = combined_scale_factor(self._stages)
        if out_slots > 1 and max_input_hw is not None:
            self._max_in = (int(max_input_hw[0]), int(max_input_hw[1]))
            in_bytes = self._max_in[0] * self._max_in[1] * 3
            slot_bytes = in_bytes * self.scale_factor * self.scale_factor
        else:
            self._max_in = _MAX_IN
            in_bytes = _MAX_IN_BYTES
            if max_input_hw is not None and (
                max_input_hw[0] > _MAX_IN[0] or max_input_hw[1] > _MAX_IN[1]
            ):
                self._max_in = (max(_MAX_IN[0], max_input_hw[0]), max(_MAX_IN[1], max_input_hw[1]))
                in_bytes = self._max_in[0] * self._max_in[1] * 3
            if max_input_hw is not None:
                slot_bytes = max(
                    _MAX_OUT_BYTES,
                    max_input_hw[0] * max_input_hw[1] * 3 * self.scale_factor * self.scale_factor,
                )
            else:
                slot_bytes = max(_MAX_OUT_BYTES, in_bytes * self.scale_factor * self.scale_factor)
        in_bytes *= self._sample.itemsize
        slot_bytes *= self._sample.itemsize
        self._slot_bytes = slot_bytes
        out_bytes = slot_bytes * out_slots
        self._lock = threading.Lock()
        self._cancelled = cancel if cancel is not None else threading.Event()
        self._free_slots: queue.Queue[int] = queue.Queue()
        for slot in range(out_slots):
            self._free_slots.put_nowait(slot)
        self._shm_in: shared_memory.SharedMemory | None = None
        self._shm_out: shared_memory.SharedMemory | None = None
        self._proc: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._first_frame_done = False
        self.active_provider: str | None = None
        try:
            self._shm_in = shared_memory.SharedMemory(create=True, size=in_bytes)
            self._shm_out = shared_memory.SharedMemory(create=True, size=out_bytes)
            self._start_worker()
            self._raise_if_cancelled()  # it may have got ready just then
        except BaseException as error:
            try:
                self._kill()
            except Exception as kill_error:
                raise WorkerNotStopped(
                    f"inference worker could not be stopped: {kill_error}") from error
            finally:
                with suppress(Exception):
                    self._release_shared_memory()
            raise
        self._cancelled = threading.Event()  # from here on cancel_leases()

    def _release_shared_memory(self) -> None:
        error = None
        for attribute in ("_shm_in", "_shm_out"):
            block = getattr(self, attribute)
            setattr(self, attribute, None)
            if block is None:
                continue
            try:
                try:
                    block.close()
                finally:
                    with suppress(FileNotFoundError):
                        block.unlink()
            except Exception as exc:
                error = error or exc
        if error is not None:
            raise error

    def _start_worker(self) -> None:
        tile = "none" if self.tile_size is None else str(self.tile_size)
        use_stages = bool(
            self._stages and (len(self._stages) > 1 or self._stages[0].channels != "rgb")
        )
        if use_stages:
            stages_json = json.dumps([
                {"model": str(s.model_path), "channels": s.channels}
                for s in self._stages
            ])
            command = build_worker_command(
                str(self._stages[0].model_path), self.ep, tile,
                self._shm_in.name, self._shm_out.name,
                stages_json=stages_json,
            )
        else:
            model_arg = str(self._stages[0].model_path) if self._stages else self.model_path
            command = build_worker_command(
                model_arg, self.ep, tile, self._shm_in.name, self._shm_out.name,
            )
        if self.io_bits != 8:
            command += ["--io-bits", str(self.io_bits)]
        if self._out_slots > 1:
            command += ["--out-slots", str(self._out_slots), "--slot-bytes", str(self._slot_bytes)]
        self._raise_if_cancelled()
        self._proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=sys.stderr,
        )
        # ONE persistent reader thread per worker: a thread-per-frame read
        # pattern churned ~30 threads/s at streaming rate.
        self._reply_q = reply_q = queue.Queue()
        proc = self._proc

        def _reader():
            stdout = proc.stdout
            line = stdout.readline()  # READY line
            reply_q.put(line if line else None)
            while True:
                hdr = stdout.read(_HDR.size)
                if not hdr or len(hdr) < _HDR.size:
                    reply_q.put(None)  # worker died / EOF
                    return
                reply_q.put(hdr)

        self._reader = threading.Thread(target=_reader, daemon=True,
                                        name="infer-worker-reader")
        self._reader.start()

        # Wait for READY (includes any TensorRT engine build).
        line = self._next_reply(self.FIRST_FRAME_TIMEOUT, close_grace=0.0)
        if not line or not line.startswith(b"READY"):
            self._kill()
            self._raise_if_cancelled()
            raise RuntimeError(f"inference worker failed to start: {line!r}")
        self.active_provider = parse_ready_provider(line)
        if self._accept_provider is not None:
            try:
                self._accept_provider(self.active_provider)
            except BaseException:
                self._kill()
                raise

    def _next_reply(self, timeout: float, *, close_grace: float) -> bytes | None:
        """What the worker sends next, from the persistent reader; None when it
        died or stayed silent. ``cancel_leases`` cuts the wait to
        ``close_grace``: a close must not wait out a hung or starting worker."""
        deadline = time.monotonic() + timeout
        cancelled = False
        while True:
            if not cancelled and self._cancelled.is_set():
                cancelled = True
                deadline = min(deadline, time.monotonic() + close_grace)
            remaining = deadline - time.monotonic()
            try:
                return self._reply_q.get(timeout=min(0.1, max(0.0, remaining)))
            except queue.Empty:
                if remaining <= 0:
                    return None

    def _raise_if_cancelled(self) -> None:
        if self._cancelled.is_set():
            raise RuntimeError("inference worker closed")

    def _read_exact(self, n: int, timeout: float) -> bytes | None:
        """Next framed reply from the persistent reader (n is fixed = header)."""
        reply = self._next_reply(timeout, close_grace=self.CLOSE_GRACE)
        if reply is None or len(reply) < n:
            return None
        return reply

    def _kill(self) -> None:
        if self._proc is not None:
            killed_at = None
            if self._proc.poll() is None:
                killed_at = time.time()
                self._proc.kill()
            try:
                self._reap_worker()
            finally:
                if killed_at is not None:
                    self._remove_cut_off_engines(killed_at)

    def _remove_cut_off_engines(self, killed_at: float) -> None:
        """ORT writes a TensorRT engine straight to its cache file and does not
        replace one it cannot read: cut off by the kill, it would fail at every
        later start. Removing one that was just finished costs a new build."""
        for folder in {Path(stage.model_path).parent for stage in self._stages}:
            for engine in (folder / ".trt_cache").glob("*.engine"):
                with suppress(OSError):
                    if engine.stat().st_mtime > killed_at - 2.0:
                        engine.unlink()

    def _reap_worker(self) -> None:
        """Finish the old generation before pipes or shared buffers are reused."""
        proc = self._proc
        if proc is None:
            return
        proc.wait(timeout=5)
        if self._reader is not None:
            self._reader.join(timeout=5)
            if self._reader.is_alive():
                raise RuntimeError("inference worker reader did not stop")
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                # A header written to a worker that had already died is still
                # in stdin's buffer: close() fails flushing it to the broken
                # pipe, but closes the descriptor regardless.
                with suppress(OSError):
                    pipe.close()
        self._proc = None
        self._reader = None

    def _pack_request(self, h: int, w: int, slot: int = 0) -> bytes:
        if self._out_slots > 1:
            return _SLOT_REQ_HDR.pack(h, w, slot)
        return _HDR.pack(h, w)

    def _roundtrip(self, rgb: np.ndarray, timeout: float, *,
                   slot: int = 0, copy: bool = True) -> np.ndarray | None:
        # Once a close was asked for, an idle worker is left for close() to
        # stop cleanly; another frame would only have to be waited out.
        self._raise_if_cancelled()
        h, w = rgb.shape[:2]
        dst = np.ndarray((h, w, 3), dtype=self._sample, buffer=self._shm_in.buf)
        np.copyto(dst, rgb)  # handles non-contiguous input, no bytes object
        try:
            self._proc.stdin.write(self._pack_request(h, w, slot))
            self._proc.stdin.flush()
        except OSError:
            return None
        reply = self._read_exact(_HDR.size, timeout)
        if reply is None:
            return None
        oh, ow = _HDR.unpack(reply)
        offset = slot * self._slot_bytes
        nbytes = oh * ow * 3 * self._sample.itemsize
        view = np.ndarray((oh, ow, 3), dtype=self._sample,
                          buffer=self._shm_out.buf[offset : offset + nbytes])
        return view.copy() if copy else view

    def _infer_slot(self, rgb: np.ndarray, *, slot: int, copy: bool) -> np.ndarray:
        h, w = rgb.shape[:2]
        if h > self._max_in[0] or w > self._max_in[1]:
            raise ValueError(
                f"frame {w}x{h} exceeds worker input cap {self._max_in[1]}x{self._max_in[0]}"
            )
        with self._lock:
            timeout = self.FRAME_TIMEOUT if self._first_frame_done else self.FIRST_FRAME_TIMEOUT
            out = self._roundtrip(rgb, timeout, slot=slot, copy=copy)
            if out is None:
                # Worker died (the contained TRT crash): restart once, retry.
                # Not for a close, which only wants the worker gone.
                self._kill()
                self._raise_if_cancelled()
                print("inference worker died; restarting", file=sys.stderr, flush=True)
                self._start_worker()
                out = self._roundtrip(rgb, self.FIRST_FRAME_TIMEOUT, slot=slot, copy=copy)
                if out is None:
                    self._kill()
                    self._raise_if_cancelled()
                    raise RuntimeError("inference worker crashed twice on one frame")
            self._first_frame_done = True
            return out

    # -- OnnxUpscaler-compatible surface --------------------------------------

    def _infer_with_fallback(self, rgb: np.ndarray) -> np.ndarray:
        if self._out_slots > 1:
            slot = self._acquire_slot()
            try:
                return self._infer_slot(rgb, slot=slot, copy=True)
            finally:
                self._free_slots.put_nowait(slot)
        return self._infer_slot(rgb, slot=0, copy=True)

    infer_array = _infer_with_fallback

    def _acquire_slot(self) -> int:
        while not self._cancelled.is_set():
            try:
                return self._free_slots.get(timeout=0.1)
            except queue.Empty:
                continue
        raise RuntimeError("inference worker closed")

    def infer_leased(self, rgb: np.ndarray) -> tuple[np.ndarray, Callable[[], None]]:
        """Run inference and return a zero-copy view of ``shm_out`` plus an
        idempotent release callback. Callers must drop every reference to the
        returned array and call the release callback before ``close()``."""
        if self._out_slots <= 1:
            return self._infer_with_fallback(rgb), (lambda: None)
        slot = self._acquire_slot()
        try:
            view = self._infer_slot(rgb, slot=slot, copy=False)
        except BaseException:
            self._free_slots.put_nowait(slot)
            raise
        released = False

        def release() -> None:
            nonlocal released
            if not released:
                released = True
                self._free_slots.put_nowait(slot)

        return view, release

    def cancel_leases(self) -> None:
        """Unblock the inference caller during shutdown, whether it waits for
        a free output ring slot, a reply or a starting worker. That caller
        kills a worker that does not answer in time and raises; no further
        frame is sent."""
        self._cancelled.set()

    def close(self) -> None:
        self._cancelled.set()
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.stdin.write(self._pack_request(0, 0, 0))
                    self._proc.stdin.flush()
                    self._reap_worker()
                except Exception:
                    self._kill()
            self._release_shared_memory()


def build_worker_command(model: str, ep: str, tile: str,
                         shm_in: str, shm_out: str, *,
                         stages_json: str | None = None) -> list[str]:
    model_args = ["--stages-json", stages_json] if stages_json is not None else ["--model", model]
    args = [
        *model_args, "--ep", ep, "--tile", tile,
        "--shm-in", shm_in, "--shm-out", shm_out,
    ]
    if getattr(sys, "frozen", False):
        return [sys.executable, FROZEN_WORKER_ARG, *args]
    return [sys.executable, "-m", "upscale_cli.infer_worker", *args]


def maybe_run_frozen_worker(argv: list[str] | None = None) -> int | None:
    """Dispatch a worker embedded in a frozen server executable."""
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] != FROZEN_WORKER_ARG:
        return None
    return worker_main(args[1:])


if __name__ == "__main__":
    raise SystemExit(worker_main())
