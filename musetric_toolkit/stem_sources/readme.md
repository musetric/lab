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
- Lists that belong to one collection live in
  `tools/<group>/<module>.settings.json`, see
  [settings files](#settings-files). The training manifest belongs in
  `tools/train/songs.json` and author records in `tools/fetch/authors.json`.

To configure executables and shared audio assets, set
`MUSETRIC_STEM_FFMPEG`, `MUSETRIC_STEM_FFPROBE` and
`MUSETRIC_STEM_ASSETS`. With an explicit project root, the optional
`tools/locations.settings.json` supplies absolute paths under the keys
`ffmpeg`, `ffprobe` and `assets`. Environment values take precedence.
Defaults use FFmpeg on the system path, FFprobe beside it and the project's
`assets/` directory. Commands that require `--ffmpeg` or `--assets` take
these paths as arguments.

## Settings files

Twelve modules read a list that only the project can give. Each file is a
JSON object. A command that needs one stops when it is missing and says
where it belongs. `--help` works without any. A song below is its id in
the project, and a range such as `ours_1` to `ours_6` means one key for
each number. `clean/bank` stands for `tools/clean/bank.settings.json`, and
so do the others.

| File | Keys |
| --- | --- |
| `clean/bank` | `dry_by_ear_1` to `_12` and `quiet_by_measure_13` to `_31` and `_61`: a song each whose voice is clean, by ear or by measurement. 9 to 12 and 29 to 31 are kept for testing. `more_voices_32` to `_34`: a song each. `held_noises_39` to `_61`: a song each whose noise is never taught. `motor_sounds`, `steady_by_ear`, `reverb_kept`, `only_to_hear`, `new_to_the_networks`, `under_the_singing`: lists of songs. `not_surely_noise`: `{"song": "reason"}`. `also_skipped`: `{"song": [[from, to]]}`, seconds of a clean voice that are left out beside `skip` of the song |
| `clean/check_cleaner` | `whispers`: a list of clips. `named_breaths_2` to `_7`: a song each |
| `clean/check_noise_floor` | `_voice_noisy_over_16_khz__1`: a song |
| `clean/guaranteed` | `ours_1` to `_6`, `more_of_ours_7`, `_8`, `_10`: a song each. `more_of_ours_9`: a file. `low_ends_11` to `_16`: song and file in turn. `ours_17`: the song of a piano. `more_of_ours_18`, `_19`: the files of songs 7 and 10. `soprano_20`, `_21`: the song and the file of the voice that all others are measured against |
| `clean/train_cleaner` | `testing_bands`: a list of songs. `without_band_2`: a song |
| `eyes/pause_clock` | `known_1`, `known_2`: a song each with regular strokes in the lead |
| `eyes/pause_noise` | `band_holds_the_singer`, `cleaner_tests`: lists of songs |
| `rounds/albumdb` | `record_url_1`: an address. `notes`: `{"song": ["line"]}` |
| `rounds/ccmixter` | `songs`: a list of `{"item", "title", "parts": [{"name", "label", "role", "sources": [reference]}]}`. `file_notes`, `entry_notes`: pairs of a reference and a note. `balance`: `{"song": ["name", [reference]]}`. `mix_holds`, `tracks_held`, `page_notes`, `fields`: objects of notes. `skip_featured_artist`, `harmony_test`: a song. `harmony_take`: a part |
| `rounds/steady_noises` | `halves_by_hand`: `{"person": "learning"}` or `"testing"`, the people whose side is not drawn. `without_a_singer`: the person to whom a rest without a singer belongs. `rounds/struck_noises` reads it too |
| `rounds/tally` | `classes`: `{"class": [songs]}`. `heard_again`: `{"song": "folder"}`. `overlap_3` to `_23`: a song each |
| `sources/planted` | `voices_1` to `_12`: a song each. In pairs they name a voice and the band planted into it. `noises`: a list of six noises of the bank |

`fetch/gate` reads `tools/fetch/sites.json`, a list with one object for
each provider. `site` is its name, `hosts` its hosts, `read` the date its
terms were read or `null`, `terms` a list of their addresses, `pause` the
seconds between two requests. `programs` and `training` say what the terms
hold on each. `"forbidden"` in either shuts the site. Two keys may be left
out: `closed`, a reason to stay away, and `paths`, the only paths to ask.

`eyes/pause_kinds` learns from `tools/eyes/pause_names.json`, pieces of
pauses that somebody named by eye:
`{"by": "name", "pieces": [{"song", "track", "from", "to", "kind"}]}`.
In a dataset the interval events whose `evidence_types` hold
`blind_pause_review` are these names. Their `recording`, `track`,
`start_s`, `end_s` and first label are the five fields.

## Cleaning a recording

The cuts of noise and headphone sound, their commands and their inputs
are in [denoise_audio](../denoise_audio/readme.md). To cut a whole list:

```sh
musetric-denoise-list voices.jsonl cuts --root recordings
```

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
