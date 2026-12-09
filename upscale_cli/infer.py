"""ONNX super-resolution inference stage.

A model is an .onnx file with a JSON manifest beside it
(model.onnx -> model.json):

    {
        "scale_factor": 2,
        "channel_order": "rgb",     // or "bgr"
        "value_range": [0.0, 1.0]   // input normalization target
    }

Models are expected to take NCHW float input with dynamic spatial dims and
produce NCHW float output scaled by scale_factor. If the manifest is missing,
one is generated with RGB [0, 1] defaults. Scale markers such as 3x or x4 are
read from the filename; filenames without one default to 2x.
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path
from typing import Iterable, Sequence

import av
import numpy as np

from .color import VideoColor
from .manifest import ModelManifest, ResolvedStage, VALID_CHANNELS, combined_scale_factor

_BT709_LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def apply_chroma_only(src_rgb: np.ndarray, model_rgb: np.ndarray) -> np.ndarray:
    """Keep ``src_rgb``'s BT.709 luma Y and take Cb/Cr from ``model_rgb``.

    Both inputs are HWC RGB arrays of matching shape and integer dtype
    (``uint8`` or ``uint16``). Since Y enters R, G, and B with coefficient +1
    in YCbCr->RGB, ``out_rgb = model_rgb + (Y(src_rgb) - Y(model_rgb))``.
    """
    if src_rgb.shape != model_rgb.shape:
        raise ValueError(
            f"chroma-only stage requires matching input/output shapes, got "
            f"{src_rgb.shape} vs {model_rgb.shape}"
        )
    top = 65535.0 if src_rgb.dtype == np.uint16 else 255.0
    src_f = src_rgb.astype(np.float32)
    mod_f = model_rgb.astype(np.float32)
    dy = np.tensordot(src_f - mod_f, _BT709_LUMA, axes=([-1], [0]))[..., None]
    merged = mod_f + dy
    np.rint(merged, out=merged)
    np.clip(merged, 0.0, top, out=merged)
    return merged.astype(src_rgb.dtype)


def _add_nvidia_dll_dirs() -> None:
    """cuDNN 9 lazy-loads engine sub-DLLs by bare name; when CUDA/cuDNN come
    from nvidia pip wheels their bin dirs must be on PATH before onnxruntime
    loads. No-op when the wheels aren't installed (e.g. DirectML env).

    The wheels disagree on layout — cuDNN keeps its libraries directly in
    nvidia/cudnn/bin, while the CUDA 13 components nest theirs in
    nvidia/cu13/bin/x86_64 — so select directories that actually hold a DLL
    rather than directories named "bin".

    Windows only: elsewhere the loader never searches PATH and there is no
    os.add_dll_directory, which a Linux tensorrt_libs install used to hit
    before any provider was chosen, even for CPU."""
    import os

    if os.name != "nt":
        return
    site = Path(np.__file__).resolve().parents[1]
    dirs = []
    nvidia = site / "nvidia"
    if nvidia.is_dir():
        dirs += [str(p) for p in sorted({d.parent for d in nvidia.rglob("*.dll")})]
    dirs += [str(p) for p in site.glob("tensorrt_libs") if p.is_dir()]
    if dirs:
        os.environ["PATH"] = os.pathsep.join([*dirs, os.environ["PATH"]])
        for d in dirs:
            os.add_dll_directory(d)


def _use_active_runtime() -> None:
    """Linux: take ONNX Runtime from a managed runtime.

    ``relay_server.runtime_bootstrap.activate_runtime`` names it in
    ``UPSCALE_RELAY_ACTIVE_RUNTIME``, which the inference worker and the
    setup's validation process inherit.  Its onnxruntime must win over a
    system one, so it goes first on sys.path (moved there if a .pth file
    already listed it later).  TensorRT is preloaded only when a TensorRT
    session is set up (``_trt_options``).
    """
    import os

    if not sys.platform.startswith("linux"):
        return
    active = os.environ.get("UPSCALE_RELAY_ACTIVE_RUNTIME")
    if not active:
        return
    if active in sys.path:
        sys.path.remove(active)
    sys.path.insert(0, active)


@functools.cache
def _preload_tensorrt(active: str) -> None:
    """Load the runtime's TensorRT by path, before a TensorRT session.

    ORT's TensorRT provider has no RUNPATH, so it finds libnvinfer.so.10 only
    already loaded or on the ``LD_LIBRARY_PATH`` this process started with.
    Deferred to here so a CPU or CUDA session never depends on TensorRT
    loading.
    """
    import ctypes

    libs = Path(active) / "tensorrt_libs"
    for name in ("libnvinfer.so.10", "libnvinfer_plugin.so.10", "libnvonnxparser.so.10"):
        if (libs / name).is_file():
            ctypes.CDLL(str(libs / name), mode=ctypes.RTLD_GLOBAL)


_add_nvidia_dll_dirs()
_use_active_runtime()

import onnxruntime as ort  # noqa: E402

# EP preference: TensorRT -> CUDA -> DirectML -> CPU (per docs/PLAN.md).
_EP_ORDER = [
    ("tensorrt", "TensorrtExecutionProvider"),
    ("cuda", "CUDAExecutionProvider"),
    ("dml", "DmlExecutionProvider"),
    ("cpu", "CPUExecutionProvider"),
]
_EP_BY_ALIAS = dict(_EP_ORDER)


def _trt_options(cache: Path | None = None) -> dict:
    """``cache`` is the engine and timing cache directory: ``.trt_cache``
    beside the model (``models/.trt_cache`` for a model in ./models)."""
    import os
    import tempfile

    active = os.environ.get("UPSCALE_RELAY_ACTIVE_RUNTIME")
    if active and sys.platform.startswith("linux"):
        _preload_tensorrt(active)
    cache = Path("models") / ".trt_cache" if cache is None else cache
    # Models on a read-only share still run, building their engine at every
    # session start instead of failing to create the cache.
    # A real write: os.access misses Windows ACLs and a missing search bit.
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=cache):
            pass
        writable = True
    except OSError:
        writable = False
    if not writable:
        print(f"TensorRT engine cache disabled: {cache} is not writable", file=sys.stderr)
    options = {
        "trt_fp16_enable": True,
        "trt_engine_cache_enable": writable,
        "trt_timing_cache_enable": writable,
        # No auxiliary CUDA streams: with them enabled, output DMA can land
        # after run() returns and scribble freed host memory — observed as
        # native crashes in *other* threads (the libav decoder was the usual
        # victim) seconds into streaming.
        "trt_auxiliary_streams": "0",
    }
    if writable:
        options["trt_engine_cache_path"] = str(cache)
        options["trt_timing_cache_path"] = str(cache)
    return options


def _with_trt_profile(providers: list, input_name: str, sample_dims: str = "") -> list:
    """Attach an explicit dynamic-shape profile to the TensorRT provider:
    min 64x64 (tile/probe floor), opt 1080p, max 1440p input. One engine
    covers all shapes, so ORT's crash-prone rebuild-at-new-shape path never
    runs. Max is capped at 1440p to bound the engine's activation memory
    (TRT allocates for max); larger sources go through the tiling path.
    ``sample_dims`` is the trailing byte dimension of the 16-bit wrapper."""
    out = []
    for p in providers:
        if isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider":
            opts = dict(p[1])
            opts.update({
                "trt_profile_min_shapes": f"{input_name}:1x64x64x3{sample_dims}",
                "trt_profile_opt_shapes": f"{input_name}:1x1080x1920x3{sample_dims}",
                "trt_profile_max_shapes": f"{input_name}:1x1440x2560x3{sample_dims}",
            })
            out.append((p[0], opts))
        else:
            out.append(p)
    return out


def resolve_providers(ep: str = "auto", trt_cache: Path | None = None) -> list:
    """Provider list for InferenceSession; TensorRT entries carry options
    (fp16 engines + on-disk engine cache — first build per shape takes ~20 s,
    cached builds load in seconds)."""

    def entry(name: str):
        return (name, _trt_options(trt_cache)) if name == "TensorrtExecutionProvider" else name

    available = set(ort.get_available_providers())
    if ep != "auto":
        name = _EP_BY_ALIAS.get(ep)
        if name is None:
            raise ValueError(f"unknown EP '{ep}' (choose from {[a for a, _ in _EP_ORDER]})")
        if name not in available:
            raise RuntimeError(f"EP '{ep}' ({name}) not available; installed: {sorted(available)}")
        # Keep CPU as the final fallback for unsupported ops.
        return [entry(name)] + (["CPUExecutionProvider"] if name != "CPUExecutionProvider" else [])
    return [entry(name) for _, name in _EP_ORDER if name in available]


def _is_cuda_ep(provider: str | None) -> bool:
    return provider in ("TensorrtExecutionProvider", "CUDAExecutionProvider")


def _free_vram_mb() -> int | None:
    """Best-effort free-VRAM query (NVIDIA only); None if unknown."""
    import subprocess

    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0:
            return int(out.stdout.strip().splitlines()[0])
    except Exception:
        pass
    return None


class OnnxUpscaler:
    """FrameStage: upscale frames through an ONNX model.

    tile_size: None = whole frame, int = fixed tile, "auto" = pick from free
    VRAM and fall back on out-of-memory errors. Tiles overlap by `overlap`
    pixels; each tile's outer overlap/2 margin is discarded on interior edges,
    so tiled output is identical to untiled as long as the model's receptive
    field is smaller than overlap/2.
    """

    _TILE_LADDER = [1024, 512, 256, 128]

    def __init__(self, model_path: str, ep: str = "auto",
                 tile_size: int | str | None = None, overlap: int = 16,
                 io_bits: int = 8, channels: str = "rgb"):
        """``io_bits`` 16 takes and returns rgb48le arrays (uint16 HWC) for
        deep-colour sessions instead of rgb24. ``channels`` ``"chroma"``
        keeps input BT.709 luma and takes Cb/Cr from the model (1x only)."""
        if overlap < 0 or overlap % 2:
            raise ValueError("tile overlap must be a non-negative even number of pixels")
        if io_bits not in (8, 16):
            raise ValueError("io_bits must be 8 or 16")
        if channels not in VALID_CHANNELS:
            raise ValueError(f"channels must be one of {VALID_CHANNELS}, got {channels!r}")
        self.overlap = overlap
        if isinstance(tile_size, int):
            self._check_tile(tile_size)
        self.tile_size = tile_size
        self.io_bits = io_bits
        self.channels = channels
        self._reformatter = av.video.reformatter.VideoReformatter()
        self.model_path = model_path
        self.manifest = ModelManifest.load(model_path)
        if channels == "chroma" and self.manifest.scale_factor not in (None, 1):
            raise ValueError(
                f"channels='chroma' requires a 1x model (got scale_factor={self.manifest.scale_factor!r})"
            )
        # Beside the model, so launchers with different working directories
        # (the service, the tray, a shell) share one cache.
        providers = resolve_providers(ep, Path(model_path).parent / ".trt_cache")

        # Prefer a graph wrapped with GPU-side pre/post (uint8 NHWC IO) — the
        # CPU float passes it replaces were the pipeline's largest cost.
        self.uint8_io = False
        try:
            import onnx

            from .wrap_uint8 import wrap_rgb48_io, wrap_uint8_io

            wrap = wrap_rgb48_io if io_bits == 16 else wrap_uint8_io
            wrapped = wrap(
                onnx.load(model_path), self.manifest.value_range,
                self.manifest.channel_order, channels=channels,
            )
            # Explicit TRT optimization profile: one engine covers every input
            # size. Without it, a new shape mid-stream triggers ORT's engine
            # rebuild path — observed to die with a native access violation
            # when the first real frame's shape wasn't in the cache.
            wrapped_providers = (
                _with_trt_profile(providers, "u16wrap_in", "x2") if io_bits == 16
                else _with_trt_profile(providers, "u8wrap_in")
            )
            self.session = ort.InferenceSession(
                wrapped.SerializeToString(), providers=wrapped_providers
            )
            # Inputs beyond the TRT profile max must go through tiling, or
            # ORT falls back to the rebuild-at-new-shape path.
            self._profile_max_hw = (
                (1440, 2560)
                if any(isinstance(p, tuple) and p[0] == "TensorrtExecutionProvider"
                       for p in wrapped_providers)
                else None
            )
            # Some graphs load but fail at run time on a given EP — probe now
            # (at the profile's min shape) so we can fall back to numpy.
            probe = np.zeros((1, 64, 64, 3, 2) if io_bits == 16 else (1, 64, 64, 3), dtype=np.uint8)
            self.session.run(None, {self.session.get_inputs()[0].name: probe})
            self.uint8_io = True
        except Exception as err:
            print(f"model: uint8 wrap unavailable ({err}); using numpy pre/post", file=sys.stderr)
            self.session = ort.InferenceSession(model_path, providers=providers)
        self.active_provider = self.session.get_providers()[0]

        inp = self.session.get_inputs()[0]
        out = self.session.get_outputs()[0]
        self.input_name = inp.name
        self.output_name = out.name
        self.fp16 = inp.type == "tensor(float16)"
        self._dtype = np.float16 if self.fp16 else np.float32
        self.scale_factor = self.manifest.scale_factor  # may be None until first frame
        self._iobinding = None

        io = f"{'rgb48' if io_bits == 16 else 'uint8'}-wrapped" if self.uint8_io else (
            "fp16" if self.fp16 else "fp32")
        print(
            f"model: {Path(model_path).name} | provider: {self.active_provider} | io: {io}",
            file=sys.stderr,
        )

    # -- array-level API (reused by the tiling stage later) -----------------

    def infer_array(self, rgb: np.ndarray) -> np.ndarray:
        """uint8 HWC RGB in -> uint8 HWC RGB out (scaled); uint16 (rgb48le)
        both ways with ``io_bits`` 16.

        Perf note: transposes happen on uint8 arrays and all float math runs
        in-place on contiguous buffers — element-wise ops on strided fp32
        views were the single slowest stage of the whole pipeline. With a
        uint8-wrapped graph none of that runs at all: the session does it all
        on the execution provider.
        """
        if self.uint8_io and self.io_bits == 16:
            h, w = rgb.shape[:2]
            pairs = np.ascontiguousarray(rgb, dtype="<u2").view(np.uint8).reshape(1, h, w, 3, 2)
            y = self.session.run([self.output_name], {self.input_name: pairs})[0]
            oh, ow = y.shape[1:3]
            return np.ascontiguousarray(y[0]).view("<u2").reshape(oh, ow, 3)
        if self.uint8_io:
            y = self.session.run(
                [self.output_name], {self.input_name: np.ascontiguousarray(rgb)[None]}
            )[0]
            return y[0]  # uint8 HWC straight from the graph

        top = 65535.0 if self.io_bits == 16 else 255.0
        lo, hi = self.manifest.value_range
        chw = rgb.transpose(2, 0, 1)  # HWC -> CHW view
        if self.manifest.channel_order == "bgr":
            chw = chw[::-1]
        if self.io_bits == 16 and self.fp16:
            # 65535 overflows float16: scale in float32 on the way in.
            x = (np.ascontiguousarray(chw).astype(np.float32) * ((hi - lo) / top)).astype(self._dtype)
        else:
            x = np.ascontiguousarray(chw).astype(self._dtype)  # uint8 copy, then SIMD convert
            x *= np.asarray((hi - lo) / top, dtype=self._dtype)
        if lo:
            x += np.asarray(lo, dtype=self._dtype)

        y = self.session.run([self.output_name], {self.input_name: x[None]})[0]

        z = np.ascontiguousarray(y[0]).astype(np.float32, copy=False)
        z *= top / (hi - lo)
        if lo:
            z -= lo * top / (hi - lo)
        np.rint(z, out=z)
        np.clip(z, 0, top, out=z)
        out = z.astype(np.uint16 if self.io_bits == 16 else np.uint8)  # CHW
        if self.manifest.channel_order == "bgr":
            out = out[::-1]
        out_hwc = np.ascontiguousarray(out.transpose(1, 2, 0))  # -> HWC
        if self.channels == "chroma":
            return apply_chroma_only(rgb, out_hwc)
        return out_hwc

    def _check_tile(self, tile: int) -> None:
        """Tiles step forward by ``tile - overlap``; anything smaller cannot
        cover a frame (a negative step produced an unwritten output)."""
        if tile <= self.overlap:
            raise ValueError(
                f"tile size {tile} must be larger than the tile overlap {self.overlap}"
            )

    def _tile_starts(self, dim: int, tile: int) -> list[int]:
        if dim <= tile:
            return [0]
        step = tile - self.overlap
        starts = list(range(0, dim - tile, step))
        starts.append(dim - tile)  # final tile flush with the edge
        return starts

    def infer_array_tiled(self, rgb: np.ndarray, tile: int) -> np.ndarray:
        self._check_tile(tile)
        h, w = rgb.shape[:2]
        if h <= tile and w <= tile:
            return self.infer_array(rgb)
        m = self.overlap // 2
        out: np.ndarray | None = None
        s = self.scale_factor
        for y0 in self._tile_starts(h, tile):
            for x0 in self._tile_starts(w, tile):
                th, tw = min(tile, h - y0), min(tile, w - x0)
                tile_out = self.infer_array(rgb[y0 : y0 + th, x0 : x0 + tw])
                if s is None:
                    s = round(tile_out.shape[0] / th)
                    self.scale_factor = s
                if out is None:
                    out = np.empty((h * s, w * s, 3), dtype=tile_out.dtype)
                # Discard overlap margins on interior edges.
                top = m if y0 > 0 else 0
                left = m if x0 > 0 else 0
                bottom = th - (m if y0 + th < h else 0)
                right = tw - (m if x0 + tw < w else 0)
                out[(y0 + top) * s : (y0 + bottom) * s, (x0 + left) * s : (x0 + right) * s] = \
                    tile_out[top * s : bottom * s, left * s : right * s]
        return out

    def _pick_auto_tile(self, h: int, w: int) -> int | None:
        """Initial tile size for 'auto' mode; None means try the whole frame."""
        free_mb = _free_vram_mb()
        if free_mb is None:
            return None  # unknown; optimistic, OOM ladder catches it
        scale = self.scale_factor or 4  # assume worst common case pre-inference
        # Rough activation footprint: (in + out) pixels * 3ch * 4B * fudge for
        # intermediate layers.
        fudge = 24
        bytes_per_px = 3 * 4 * (1 + scale * scale) * fudge
        budget = free_mb * 1024 * 1024 * 0.8
        if h * w * bytes_per_px <= budget:
            return None
        for tile in self._TILE_LADDER:
            if tile * tile * bytes_per_px <= budget:
                return tile
        return self._TILE_LADDER[-1]

    def _infer_with_fallback(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        max_hw = getattr(self, "_profile_max_hw", None)
        if max_hw is not None and (h > max_hw[0] or w > max_hw[1]):
            # Beyond the TRT optimization profile: tile instead of letting
            # ORT rebuild the engine mid-stream.
            return self.infer_array_tiled(rgb, 1024)
        if isinstance(self.tile_size, int):
            return self.infer_array_tiled(rgb, self.tile_size)
        if self.tile_size is None:
            return self.infer_array(rgb)
        # auto: pick a starting point, walk down the ladder on OOM
        attempts: list[int | None] = [self._pick_auto_tile(h, w)]
        attempts += [t for t in self._TILE_LADDER if attempts[0] is None or t < attempts[0]]
        last_err: Exception | None = None
        for tile in attempts:
            try:
                result = self.infer_array(rgb) if tile is None else self.infer_array_tiled(rgb, tile)
                if tile is not None and self.tile_size == "auto":
                    print(f"model: auto tile size {tile}", file=sys.stderr)
                self.tile_size = tile if tile is not None else None  # lock in for later frames
                return result
            except Exception as err:  # ORT raises RuntimeException on OOM
                if "memory" not in str(err).lower() and "alloc" not in str(err).lower():
                    raise
                last_err = err
        raise RuntimeError(f"out of memory even at tile size {self._TILE_LADDER[-1]}") from last_err

    def _can_iobind_gpu(self, h: int, w: int) -> bool:
        if not self.uint8_io or not _is_cuda_ep(self.active_provider) or self.scale_factor is None:
            return False
        if self.tile_size is not None:
            return False
        max_hw = getattr(self, "_profile_max_hw", None)
        if max_hw is not None and (h > max_hw[0] or w > max_hw[1]):
            return False
        return True

    def _wrap_input_array(self, rgb: np.ndarray) -> np.ndarray:
        if self.io_bits == 16:
            h, w = rgb.shape[:2]
            return np.ascontiguousarray(rgb, dtype="<u2").view(np.uint8).reshape(1, h, w, 3, 2)
        return np.ascontiguousarray(rgb)[None]

    def infer_into(self, rgb: np.ndarray, out_buf: memoryview | bytearray) -> tuple[int, int]:
        """Run inference and write HWC RGB output directly into ``out_buf``.

        On CUDA/TensorRT with wrapped uint8/rgb48 graphs and whole-frame
        execution, binds ORT's output straight onto ``out_buf`` to eliminate
        the intermediate host allocation and copy. Falls back to the standard
        path for tiled, unwrapped, or non-CUDA execution.
        """
        h, w = rgb.shape[:2]
        sample = np.dtype("<u2") if self.io_bits == 16 else np.dtype(np.uint8)
        if self._can_iobind_gpu(h, w):
            s = self.scale_factor
            oh, ow = h * s, w * s
            need = oh * ow * 3 * sample.itemsize
            if need > len(out_buf):
                raise ValueError(
                    f"upscaled frame {ow}x{oh} ({need} bytes) exceeds "
                    f"output buffer ({len(out_buf)} bytes)"
                )
            out_shape = (1, oh, ow, 3, 2) if self.io_bits == 16 else (1, oh, ow, 3)
            out_view = np.ndarray(out_shape, dtype=np.uint8, buffer=out_buf)
            inp = self._wrap_input_array(rgb)
            if self._iobinding is None:
                self._iobinding = self.session.io_binding()
            binding = self._iobinding
            binding.bind_cpu_input(self.input_name, inp)
            binding.bind_ortvalue_output(
                self.output_name, ort.OrtValue.ortvalue_from_numpy(out_view),
            )
            try:
                self.session.run_with_iobinding(binding)
                binding.synchronize_outputs()
            finally:
                binding.clear_binding_inputs()
                binding.clear_binding_outputs()
            return oh, ow

        out = self._infer_with_fallback(rgb)
        oh, ow = out.shape[:2]
        if out.nbytes > len(out_buf):
            raise ValueError(
                f"upscaled frame {ow}x{oh} ({out.nbytes} bytes) exceeds "
                f"output buffer ({len(out_buf)} bytes)"
            )
        dst = np.ndarray((oh, ow, 3), dtype=sample, buffer=out_buf)
        np.copyto(dst, out)
        return oh, ow

    # -- FrameStage API ------------------------------------------------------

    def process(self, frame: av.VideoFrame) -> Iterable[av.VideoFrame]:
        # Frames from FrameSource carry their resolved colour tags.
        rgb_format = "rgb48le" if self.io_bits == 16 else "rgb24"
        rgb = VideoColor.resolve(frame, frame.width, frame.height).to_rgb(
            self._reformatter, frame, rgb_format,
        ).to_ndarray(format=rgb_format)
        up = self._infer_with_fallback(rgb)
        if self.scale_factor is None:
            self.scale_factor = round(up.shape[0] / rgb.shape[0])
            print(f"model: inferred scale factor x{self.scale_factor}", file=sys.stderr)

        out = av.VideoFrame.from_ndarray(up, format=rgb_format)
        out.pts = frame.pts
        out.time_base = frame.time_base
        yield out

    def flush(self) -> Iterable[av.VideoFrame]:
        return ()


class ChainedUpscaler:
    """Runs multiple ``OnnxUpscaler`` stages sequentially on each frame.

    Exposes the same ``FrameStage`` and array-level surface as ``OnnxUpscaler``
    so both ``upscale-cli`` and ``infer_worker`` treat single and chained
    models identically.
    """

    def __init__(self, stages: Sequence[ResolvedStage], ep: str = "auto",
                 tile_size: int | str | None = None, overlap: int = 16,
                 io_bits: int = 8):
        if not stages:
            raise ValueError("ChainedUpscaler requires at least one stage")
        self.stages = tuple(stages)
        self.io_bits = io_bits
        self._reformatter = av.video.reformatter.VideoReformatter()
        self.upscalers = [
            OnnxUpscaler(
                str(stage.model_path), ep=ep, tile_size=tile_size,
                overlap=overlap, io_bits=io_bits, channels=stage.channels,
            )
            for stage in self.stages
        ]
        self.scale_factor = combined_scale_factor(self.stages)
        # If any stage fell back to CPU, surface CPUExecutionProvider so GPU
        # guards (require_gpu_provider) refuse a partially CPU-bound chain.
        providers = [u.active_provider for u in self.upscalers]
        if "CPUExecutionProvider" in providers:
            self.active_provider = "CPUExecutionProvider"
        else:
            self.active_provider = providers[0]
        self._gpu_chain_hw: tuple[int, int] | None = None
        self._gpu_chain_bufs: list = []
        self._gpu_chain_bindings: list = []

    def _can_gpu_chain(self, h: int, w: int) -> bool:
        if len(self.upscalers) < 2:
            return False
        cur_h, cur_w = h, w
        for up in self.upscalers:
            if not up._can_iobind_gpu(cur_h, cur_w):
                return False
            cur_h *= up.scale_factor
            cur_w *= up.scale_factor
        return True

    def _ensure_gpu_chain(self, h: int, w: int) -> tuple[list, int, int]:
        if self._gpu_chain_hw != (h, w):
            bufs = []
            bindings = [up.session.io_binding() for up in self.upscalers]
            cur_h, cur_w = h, w
            for idx in range(len(self.upscalers) - 1):
                up = self.upscalers[idx]
                cur_h *= up.scale_factor
                cur_w *= up.scale_factor
                shape = (1, cur_h, cur_w, 3, 2) if self.io_bits == 16 else (1, cur_h, cur_w, 3)
                gpu_buf = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.uint8, "cuda", 0)
                bufs.append(gpu_buf)
                bindings[idx].bind_ortvalue_output(up.output_name, gpu_buf)
                bindings[idx + 1].bind_ortvalue_input(self.upscalers[idx + 1].input_name, gpu_buf)
            self._gpu_chain_hw = (h, w)
            self._gpu_chain_bufs = bufs
            self._gpu_chain_bindings = bindings
        oh = h * self.scale_factor
        ow = w * self.scale_factor
        return self._gpu_chain_bindings, oh, ow

    def _run_gpu_chain_into(self, rgb: np.ndarray, out_buf: memoryview | bytearray) -> tuple[int, int]:
        h, w = rgb.shape[:2]
        sample = np.dtype("<u2") if self.io_bits == 16 else np.dtype(np.uint8)
        bindings, oh, ow = self._ensure_gpu_chain(h, w)
        need = oh * ow * 3 * sample.itemsize
        if need > len(out_buf):
            raise ValueError(
                f"upscaled frame {ow}x{oh} ({need} bytes) exceeds "
                f"output buffer ({len(out_buf)} bytes)"
            )
        out_shape = (1, oh, ow, 3, 2) if self.io_bits == 16 else (1, oh, ow, 3)
        out_view = np.ndarray(out_shape, dtype=np.uint8, buffer=out_buf)
        inp = self.upscalers[0]._wrap_input_array(rgb)
        bindings[0].bind_cpu_input(self.upscalers[0].input_name, inp)
        bindings[-1].bind_ortvalue_output(
            self.upscalers[-1].output_name, ort.OrtValue.ortvalue_from_numpy(out_view),
        )
        try:
            for up, binding in zip(self.upscalers, bindings):
                up.session.run_with_iobinding(binding)
            bindings[-1].synchronize_outputs()
        finally:
            bindings[0].clear_binding_inputs()
            bindings[-1].clear_binding_outputs()
        return oh, ow

    def infer_into(self, rgb: np.ndarray, out_buf: memoryview | bytearray) -> tuple[int, int]:
        h, w = rgb.shape[:2]
        if self._can_gpu_chain(h, w):
            return self._run_gpu_chain_into(rgb, out_buf)
        sample = np.dtype("<u2") if self.io_bits == 16 else np.dtype(np.uint8)
        out = self._infer_with_fallback(rgb)
        oh, ow = out.shape[:2]
        if out.nbytes > len(out_buf):
            raise ValueError(
                f"upscaled frame {ow}x{oh} ({out.nbytes} bytes) exceeds "
                f"output buffer ({len(out_buf)} bytes)"
            )
        dst = np.ndarray((oh, ow, 3), dtype=sample, buffer=out_buf)
        np.copyto(dst, out)
        return oh, ow

    def _infer_with_fallback(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        if self._can_gpu_chain(h, w):
            sample = np.dtype("<u2") if self.io_bits == 16 else np.dtype(np.uint8)
            oh, ow = h * self.scale_factor, w * self.scale_factor
            out = np.empty((oh, ow, 3), dtype=sample)
            self._run_gpu_chain_into(rgb, memoryview(out).cast("B"))
            return out
        cur = rgb
        for up in self.upscalers:
            cur = up._infer_with_fallback(cur)
        return cur

    infer_array = _infer_with_fallback

    def process(self, frame: av.VideoFrame) -> Iterable[av.VideoFrame]:
        rgb_format = "rgb48le" if self.io_bits == 16 else "rgb24"
        rgb = VideoColor.resolve(frame, frame.width, frame.height).to_rgb(
            self._reformatter, frame, rgb_format,
        ).to_ndarray(format=rgb_format)
        up = self._infer_with_fallback(rgb)
        out = av.VideoFrame.from_ndarray(up, format=rgb_format)
        out.pts = frame.pts
        out.time_base = frame.time_base
        yield out

    def flush(self) -> Iterable[av.VideoFrame]:
        return ()
