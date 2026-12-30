# Stem sources

Use these modules to prepare and inspect stems from a collection of local
recordings. Run them in the Lab Python environment. Each command reads its
own project files. A project contains the catalogs, decisions and recipes
for one collection. Keep the project and its audio outside the package.

## Project layout

Set the environment before starting Python. The following example uses a
project with a separate audio directory.

```sh
export MUSETRIC_STEM_PROJECT="$PWD/project"
export MUSETRIC_STEM_AUDIO="$PWD/recordings"
```

- `MUSETRIC_STEM_PROJECT` points to the root containing `rounds/` and
  `tools/`. It defaults to the current directory. Each round keeps its
  source records, role assignments and recipes in its own directory.
- `MUSETRIC_STEM_AUDIO` is the base for relative audio paths. It defaults
  to the project's `audio/` directory. Some commands also store decoded
  files or measurements there. Choose a writable directory for those runs.
- Project catalogs live in `tools/<group>/<module>.settings.json`. The
  catalogs are JSON objects and their keys depend on the module. Copy the
  matching settings along with a project. Missing entries may leave
  project-specific selections empty. The training manifest belongs in
  `tools/train/songs.json` and author records in `tools/fetch/authors.json`.

To configure executables and shared audio assets, set
`MUSETRIC_STEM_FFMPEG`, `MUSETRIC_STEM_FFPROBE` and
`MUSETRIC_STEM_ASSETS`. With an explicit project root, the optional
`tools/locations.settings.json` supplies absolute paths under the keys
`ffmpeg`, `ffprobe` and `assets`. Environment values take precedence.
Defaults use FFmpeg on the system path, FFprobe beside it and the project's
`assets/` directory. Commands that require `--ffmpeg` or `--assets` take
these paths as arguments.

## Local checks

Run a survey over filenames from standard input. The result is one JSON
object per file with levels in dB, the fraction of quiet frames and an
estimate of the steepest decay. A missing floor means there were too few
active frames to estimate it.

```sh
python -m musetric_toolkit.stem_sources.clean.survey < files.txt
python -m musetric_toolkit.stem_sources.clean.irs --help
python -m musetric_toolkit.stem_sources.rounds.rebuild --help
```

The room check fits the impulse response on the first half of each
dry vocal and room pair and evaluates it on the second half. A negative
explained fraction means that the prediction error exceeds the energy of
the measured second half.

For an existing ccMixter project, use the matching
`tools/rounds/ccmixter.settings.json`. Its `songs` array names each item,
its parts and source references. Offsets are in samples and gains in dB.
A reference contains `file` and optionally `entry` for an archive member.
The catalog also supplies listening notes, balance references and the
track groups used for comparison. To rebuild measurement tables from
saved records, run the following in their directory.

```sh
python -m musetric_toolkit.stem_sources.rounds.ccmixter tables \
  --recipe recipe.json --sources sources.json \
  --measured measured.json --out tables.md
```

The `fetch` modules can contact providers and write source files. Local
checks on prepared recordings do not require a download. Verify source
permissions and any contributor exclusions before using a recording.
