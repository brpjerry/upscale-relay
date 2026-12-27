"""upscale-cli entry point.

Subcommands:
  run     process a video through the pipeline (default if omitted)
  info    print stream metadata
  sample  generate a synthetic test clip
  bench   benchmark models in a directory
  preset  list, show, create and edit `.multi.json` presets in a models folder
          (list | show | create | set | add-stage | edit-stage | move-stage |
          remove-stage | rename | duplicate | delete)
  auto    show and edit the Auto table, `<models-dir>/auto.json`
          (show | set N|above MODEL | unset N|above | clear)

`upscale-cli in.mkv out.mkv` is shorthand for `upscale-cli run in.mkv out.mkv`.

`preset` and `auto` commands take `--models-dir` (default: the packaged
server's `~/.local/share/upscale-relay/models` on Linux, `./models`
elsewhere). They refuse any change the server would reject (exit 1 with a
one-line reason), print "restart the server to apply" after writing, and never
restart the server. Stage numbers are 1-based; limits take
`default|none|N`. See `upscale_cli/manage_cli.py`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import manage_cli
from .info import print_info, verify_passthrough, verify_pts
from .sample import make_hdr_sample, make_sample
from .stages import FrameSink, FrameSource, run_pipeline

_SUBCOMMANDS = {"run", "info", "sample", "bench", "preset", "auto"}


def _same_file(input_path: str, output_path: str) -> bool:
    source, target = Path(input_path), Path(output_path)
    if source.resolve() == target.resolve():
        return True
    try:
        return source.samefile(target)
    except FileNotFoundError:
        return False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="upscale-cli")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="process a video through the pipeline")
    run.add_argument("input")
    run.add_argument("output")
    run.add_argument("--hwaccel", default="auto", choices=["auto", "cuda", "d3d11va", "none"])
    run.add_argument("--model", help="path to .onnx model or .multi.json chain preset")
    run.add_argument("--ep", default="auto", choices=["auto", "tensorrt", "cuda", "dml", "cpu"],
                     help="onnxruntime execution provider")
    run.add_argument("--tile-size", default="auto",
                     help="inference tile size: 'auto', 'none' (whole frame), or pixels (e.g. 512)")
    run.add_argument("--tile-overlap", type=int, default=16, help="tile overlap in pixels (even)")
    run.add_argument("--fit", help="fit output inside WxH (e.g. 3840x2160), aspect preserved")
    run.add_argument("--fit-align", type=int, default=2, help="round fitted dims to multiple (2 or 16)")
    run.add_argument("--quality", choices=[
        "lossless-ffv1", "lossless-hevc", "hevc-qp2", "hevc-qp4",
        "hevc-qp6", "hevc-qp10", "hevc-qp14", "hevc-qp18", "hevc-qp26",
    ],
                     help="encoder tier; omit for default x264 (--crf/--preset)")
    run.add_argument("--crf", default="12", help="x264 CRF (default 12, near-transparent)")
    run.add_argument("--preset", default="medium", help="x264 preset")
    run.add_argument("--no-verify", action="store_true", help="skip output verification")

    info = sub.add_parser("info", help="print stream metadata")
    info.add_argument("input")

    sample = sub.add_parser("sample", help="generate a synthetic test clip")
    sample.add_argument("output")
    sample.add_argument("--frames", type=int, default=240)
    sample.add_argument("--size", default="640x360", help="WxH")
    sample.add_argument("--fps", type=int, default=30)
    sample.add_argument("--hdr", action="store_true",
                        help="10-bit HDR10 (PQ) HEVC with grey patches up to 1000 nits")

    bench = sub.add_parser("bench", help="benchmark models in a directory")
    bench.add_argument("--models-dir", default="models")
    bench.add_argument("--out", default="docs/BENCH.md")
    bench.add_argument("--frames", type=int, default=48)
    bench.add_argument("--ep", default="auto", choices=["auto", "tensorrt", "cuda", "dml", "cpu"])
    bench.add_argument("--fit", help="apply fit stage in e2e/encode measurements (WxH)")

    manage_cli.add_parsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Default subcommand: `upscale-cli in out` / `upscale-cli --info file`.
    if argv and argv[0] == "--info":
        argv = ["info"] + argv[1:]
    elif argv and argv[0] not in _SUBCOMMANDS and not argv[0].startswith("-"):
        argv = ["run"] + argv

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command in ("preset", "auto"):
        return manage_cli.run(args)
    if sys.platform.startswith("linux") and args.command in ("run", "bench"):
        # The relay server's managed ONNX Runtime/TensorRT, when installed
        # (relay-server --install-nvidia-runtime), before onnxruntime imports.
        try:
            from relay_server.runtime_bootstrap import activate_runtime
        except ImportError:
            pass
        else:
            activate_runtime()

    if args.command == "info":
        print_info(args.input)
        return 0

    if args.command == "sample":
        width, _, height = args.size.partition("x")
        make = make_hdr_sample if args.hdr else make_sample
        make(args.output, frames=args.frames, width=int(width), height=int(height), fps=args.fps)
        return 0

    if args.command == "bench":
        from .bench import run_bench

        fit = None
        if args.fit:
            fw, _, fh = args.fit.partition("x")
            fit = (int(fw), int(fh))
        run_bench(args.models_dir, args.out, frames=args.frames, ep=args.ep, fit=fit)
        return 0

    # run
    if _same_file(args.input, args.output):
        parser.error("input and output must be different files")
    tile: int | str | None = None
    if args.model:
        try:
            if args.tile_size == "auto":
                tile = "auto"
            elif args.tile_size in ("none", "0"):
                tile = None
            else:
                tile = int(args.tile_size)
        except ValueError as err:
            parser.error(str(err))

    if args.quality:
        from .encode import select_encoder

        codec, pix_fmt, enc_options = select_encoder(args.quality)
    else:
        codec, pix_fmt, enc_options = "libx264", "yuv420p", {"crf": args.crf, "preset": args.preset}

    with FrameSource(args.input, hwaccel=args.hwaccel) as source:
        if source.hwaccel_active:
            print(f"decode: {source.hwaccel_active} (hardware)", file=sys.stderr)
        else:
            print("decode: software", file=sys.stderr)
        stages = []
        if args.model:
            from .infer import ChainedUpscaler, OnnxUpscaler
            from .manifest import resolve_stages

            src_w = source.stream.width or source.stream.codec_context.width
            src_h = source.stream.height or source.stream.codec_context.height
            try:
                active = resolve_stages(args.model, src_w, src_h)
                if not active:
                    print(
                        f"model: {Path(args.model).name} skipped "
                        f"(source {src_w}x{src_h} exceeds max_height)",
                        file=sys.stderr,
                    )
                elif len(active) == 1:
                    stages.append(OnnxUpscaler(
                        str(active[0].model_path), ep=args.ep, tile_size=tile,
                        overlap=args.tile_overlap, channels=active[0].channels,
                    ))
                else:
                    stages.append(ChainedUpscaler(
                        active, ep=args.ep, tile_size=tile, overlap=args.tile_overlap,
                    ))
            except (ValueError, FileNotFoundError) as err:
                parser.error(str(err))
        if args.fit:
            from .fit import FitStage

            fit_w, _, fit_h = args.fit.partition("x")
            stages.append(FitStage(int(fit_w), int(fit_h), align=args.fit_align))
        with FrameSink(
            args.output,
            time_base=source.time_base,
            rate=source.average_rate,
            codec=codec,
            pix_fmt=pix_fmt,
            options=enc_options,
            color=source.color,
        ) as sink:
            decoded = run_pipeline(source, sink, stages=stages)
            pts_written = sink.pts_written

    if not args.no_verify:
        ok = verify_passthrough(args.input, args.output, decoded)
        ok = verify_pts(args.output, pts_written) and ok
        if not ok:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
