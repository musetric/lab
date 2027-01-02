# Musetric Lab

## Context

- This is a Python project managed with `uv`: Python comes from `requires-python` and uv from `required-version` in `pyproject.toml`.
- Prefer existing `uv run` scripts and tools; use free-form commands only when no script exists.
- `uv run` and `uv sync` first bring `.venv` to the pins and rebuild it when the pinned Python changes, which removes the packages of whatever runs from it. A one-off script runs with `uv run --no-project --with <package>` or `uvx` instead, which leave `.venv` alone, as headquarters [asks of a shared environment](https://github.com/musetric/headquarters/blob/main/practices/resources.md#share-with-others).
- The repository checks of `@musetric/checks` (English letters, notices, links, comments, the dependencies of `package.json`) come from npm: `npm ci` installs them and `scripts/check.py` runs them; a file where another language is part of its meaning goes to `checks.english.except` of `package.json`.
- The rules of the organization apply here and are not repeated: the [code](https://github.com/musetric/headquarters/blob/main/practices/code.md) of every repository, [what may be said about audio](https://github.com/musetric/headquarters/blob/main/practices/public-texts.md#material) and the other [practices](https://github.com/musetric/headquarters/blob/main/AGENTS.md#map). The rules below are this repository's own.

## Repository Map

- `musetric_toolkit/data`: the independent `musetric-data` workspace package for dataset catalogs and file integrity. See its [readme](musetric_toolkit/data/readme.md) for the CPU-only commands.

- `musetric_toolkit/denoise_audio`: [noise, hum and headphone sound](musetric_toolkit/denoise_audio/readme.md) out of one recording or a list (`musetric-denoise`, `musetric-denoise-list`).
- `musetric_toolkit/stem_sources`: source preparation and acoustic measurements. Project settings, records and audio live outside the code repository.
- `musetric_toolkit/stem_review`: [isolated stem review](musetric_toolkit/stem_review/readme.md), render checks and noise mixing.
- `musetric_toolkit/stem_training`: [model training](musetric_toolkit/stem_training/readme.md) for the separation experiments.
- `musetric_toolkit/separate_audio`: audio source separation (the one-pass student, MDX-Net for the distillation recipe, FFmpeg).
- `musetric_toolkit/transcribe_audio`: the app's transcription step in torch: the same windows, repairs, filters and line cuts around Whisper.
- `musetric_toolkit/rhythm_audio`: tempo, beat, and rhythm analysis.
- `musetric_toolkit/rhythm_bench`: the beats the metronome would click, their counts of musetric/musetric#1108 and listening renders (`musetric-rhythm-bench`).
- `musetric_toolkit/distill`: the recipe that distilled the vocals student from Duality and its split into lead and backing from KARA 2: corpus, labels, fits, training, release and its evaluation (`musetric-distill`).
- `musetric_toolkit/key_audio`: musical key detection.
- `musetric_toolkit/chords_audio`: chord detection and recognition.
- `musetric_toolkit/pitch_audio`: the reference pitch track the Musetric pitch bench scores against (RMVPE, CREPE, SwiftF0 and FCPE combined).
- `musetric_toolkit/pitch_zoo`: pitch models, ground truth and the metrics of the bench that check that reference (`musetric-pitch-zoo`).
- `musetric_toolkit/apple_devices`: tools that drive a Mac and a USB iPhone for checks and measurements: UI automation, Web Inspector, sound devices, late wakes.
- `musetric_toolkit/common`: shared utilities (logging, paths, env, model files).
- `scripts/`: dev tooling (lint checks); `scripts/onnx/`: the ONNX export of each model, one directory with its readme per model.

## Ground Rules

**Syntax and imports**

- Follow the existing ruff, black, and isort config. Do not fight it.
- Use `snake_case` for modules, functions, variables, and directories, and `PascalCase` for classes.
- Use absolute, explicit imports (e.g. `from musetric_toolkit.common.logger import ...`): no relative imports (ruff bans them) and no `import *`.

**Type Hints**

- Add type hints to function signatures.
- Use `from __future__ import annotations` when needed for forward references.
- Prefer built-in generics (`list`, `dict`) over `typing.List`, `typing.Dict`.

**CLI Entry Points**

- Each audio module exposes a `main_cli.py` with a `main_cli()` function registered via `[project.scripts]` in `pyproject.toml`.
- Use `argparse`, and accept `--log-level` as `debug|info|warn|error` (default: `info`).

## Runtime Boundaries

- All source code lives under `musetric_toolkit/`.
- The vendored code that the black, isort and ruff excludes of `pyproject.toml` list, such as `musetric_toolkit/chords_audio/chordmini/`, is not reformatted.

## Before Finishing

If code was changed, run the relevant checks before finishing; `uv run python scripts/check.py --fix` auto-fixes linting issues.
