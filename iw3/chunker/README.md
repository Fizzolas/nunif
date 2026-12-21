# iw3-chunker

`iw3-chunker` runs `iw3` in two passes (depth `--export`, then YAML import for stereo/inpainting/encoding) across scene-aligned chunks so low-VRAM GPUs (e.g. 8 GB) avoid loading both models at once without needing 500+ GB of temp disk space for a full movie export.

It reads your saved `iw3-gui.cfg` (or named presets from `presets/`) directly, so you configure everything in the normal `iw3` GUI.

## Where Things Live

- **Package**: `iw3/chunker/` (run with `python -m iw3.chunker`)
- **Windows launchers**: `windows_package/iw3-chunker.bat` (GUI) and `windows_package/iw3-chunker-cli.bat` (CLI)
- **Default temp folder**: `iw3/chunker/temp/_work_<video>` (gitignored, deleted automatically when done unless `--keep-temp` is passed)

## Requirements

- Standard `iw3` dependencies
- `ffmpeg` available on `PATH` (or passed with `--ffmpeg`)

## Usage

### GUI

```bash
python -m iw3.chunker
```

On Windows, run `iw3-chunker.bat`.

### CLI

Show the parsed settings from your current `iw3-gui.cfg` (or add `--preset <name>`):

```bash
python -m iw3.chunker --show-settings
```

Preview chunk boundaries, disk estimates, and generated commands without rendering:

```bash
python -m iw3.chunker -i movie.mkv -o out_dir --max-chunk-gb 40 --dry-run
```

Run the chunked conversion:

```bash
python -m iw3.chunker -i movie.mkv -o out_dir --max-chunk-gb 40
```

Useful optional flags:
- `--preset <name>`: use a saved preset instead of `iw3-gui.cfg`
- `--chunk-minutes <n>`: target fixed chunk length in minutes instead of `--max-chunk-gb`
- `--padding-sec <n>`: overlap padding on each chunk boundary (default `2.0`)
- `--temp-dir <dir>`: custom working directory for exported PNGs, intermediate chunks, and `resume.json`
- `--keep-temp`: keep exported PNGs and per-chunk videos after stitching
- `--force-fresh`: delete any previous temp work directory and start over

## How It Works

1. Runs TransNetV2 scene detection once across the movie (reusing `iw3`'s scene cache).
2. Splits the movie into chunks snapped to scene cuts with ~2 seconds of overlap padding on each end.
3. For each chunk:
   - Runs Pass 1 (`iw3 --export`) with depth settings only.
   - Trims overlap padding PNGs and temp audio before encoding so boundaries are frame-exact.
   - Runs Pass 2 (`iw3` YAML import) with stereo, inpaint, and encoder settings only.
   - Deletes that chunk's exported PNG folder and updates `resume.json` so interrupted runs resume at the next unfinished chunk.
4. Stitches the finished chunks losslessly with `ffmpeg -f concat -c:v copy -c:a copy`, copying the original audio streams from the source movie.
