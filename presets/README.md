# Multi-model presets (`.multi.json`)

This repository does not ship `.onnx` weights. Each `.multi.json` file here
defines a reusable multi-stage restoration + upscaling chain and records where
to download the referenced `.onnx` models in each stage's `source` field.

## Using a preset

1. Obtain each `.onnx` file listed in the preset's `stages` (using the URL in
   each stage's `source` field) and place it in your models directory (for
   example `~/.local/share/upscale-relay/models`) using the **exact** filename
   referenced in the preset. Where a stage's `source` provides PyTorch `.pth`
   weights (for example OpenModelDB's `1x-BleedOut-Compact`), convert it to
   ONNX (opset 17, dynamic `H`/`W`, FP32 or FP16; TRT builds FP16 engines from
   either) and name the exported file to match the stage's `model` field.
2. Copy the `.multi.json` file into that same directory.
3. Select `SD_Anime_Defringe_Grain` (the file name without `.multi.json`) from
   the server, or run offline with
   `upscale-cli run input.mkv output.mkv --model /path/to/SD_Anime_Defringe_Grain.multi.json --fit 3840x2160`.

To have the server choose a preset per source resolution, reference it from
the Auto table (`auto.json` in the models directory; see
`docs/SERVER_LINUX.md`), which clients select as "Auto".

## Resolution guards (`max_height`)

Each stage (and the preset as a whole) supports an inclusive `max_height`
ceiling (with a 16:9-derived `max_width` so 2.39:1 scope crops like
`3840x1600` are guarded too). Stages whose input resolution exceeds
`max_height` are skipped automatically:

* On a 576p/720p SD anime source, `SD_Anime_Defringe_Grain.multi.json` runs
  all three stages (`1x chroma -> 2x SD -> 2x HD`, 4x total).
* On a 1080p source, the 2x SD stage (`max_height: 720`) skips automatically so
  the chain runs `1x chroma -> 2x HD` (2x total -> 4K).
* On a 4K source (`>= 2160p` or `>= 3840w`), all stages skip (passthrough).

## Included presets

* [`SD_Anime_Clean_Grain.multi.json`](SD_Anime_Clean_Grain.multi.json) —
  2-stage grain-preserving SD-to-HD-to-4K chain (`2x SD -> 2x HD`, no chroma
  defringing stage) for clean or pre-restored SD anime sources (`~11.2 ms`
  8-bit GPU chain, ~89 fps on RTX 5090 TensorRT FP16 at 1024x576; skips the SD
  stage automatically on 1080p inputs).
* [`SD_Anime_Defringe_Grain.multi.json`](SD_Anime_Defringe_Grain.multi.json) —
  Removes chroma fringing on SD/576p anime with `1x-BleedOut-Compact` (chroma-only)
  while keeping original background grain/paper texture, then upscales to 4K
  (`~14.3 ms` 8-bit / `~15.7 ms` 10-bit GPU chain, ~63–70 fps on RTX 5090
  TensorRT FP16 at 1024x576).
