# Multitracks

These commands read a local copy of
[Musetric Multitracks](https://huggingface.co/datasets/musetric/multitracks-dev),
with its metadata and its audio. They replay the published recipes and prepare
the folder that `stem_sources`, `denoise_audio` and `stem_training` work in.

## Make a processed voice

The dataset holds source recordings, stems prepared from them, annotations and
parameters. It holds no sound that we cleaned. Some stems also hold sound that
was computed, and `metadata/computed_stems.jsonl` lists them. Every denoised
voice is made here from its row in `metadata/processing.jsonl`:

```bash
python -m musetric_toolkit.multitracks.main_cli processed multitracks-dev t0099 cut-t0099 --flac24
```

The command takes the cut that `joint_assessment.trial_id` names and writes
`cleaned.flac`, `taken.flac`, `headphones.flac` where the accompaniment was
taken out of the voice first, and `receipt.json`. The layers add up to the
recording, sample by sample. `joint_assessment.decision` says what the cut is
good for: a refused voice stays as recorded.

- `trial DATASET TRIAL_ID OUTPUT` makes any other cut of `noise_replays`.
- Ten leads are cut from their raw takes, which the entries of
  `raw_rebuild.inputs` name. A revision of the dataset without these takes needs
  the ZIP of the author, which `raw_rebuild.source_page` links, as
  `--archive stems_raw.zip`.
- `leakage DATASET TRACK_ID` tells which seconds are free of the headphones.
- `--device cuda` is the device of the archived cuts, and much faster.

`receipt.json` compares each layer with the hash of the archived one. Another
device, thread count or library rounds the estimate differently: the sound is
the same and the bits may not be. `render_checks` and `checks_json` hold the
differences measured so far, in steps of 24 bits. A larger one means other code
or another input. With `--require-exact` any difference is an error.

A headphone layer is described by its model in `headphone_models`. `song`,
`rests` and `manual` belong to `prepare_spill`, and `band_notes`, `voice_band`
and `loop_return` to `early_layers`. A profile that a row names always gives the
same result: a new edition of the cut gets a new name.

## Ask a cut

```bash
python -m musetric_toolkit.stem_sources.clean.ask_cut recording.flac cut-t0099/taken.flac --plant
```

It asks whether the noise under the singing was learned from open rests or from
rests that somebody had shut, and answers open, shut or look. `--plant` lays
three faults into the cut and asks again: each has to move the reading it
belongs to.

## A project for training

The dataset holds recordings, labels and parameters. The project adds what
follows from them. The commands below need no other file.

```sh
export MUSETRIC_STEM_PROJECT="$PWD/project"
export MUSETRIC_STEM_AUDIO="$PWD/project/audio"
musetric-multitracks project multitracks-dev project
musetric-multitracks pauses project
musetric-multitracks cuts multitracks-dev project --device cuda
python -m musetric_toolkit.stem_training.pin_songs
musetric-stem-training --data project/tools/train verify
```

- `project` writes the lists under `tools` and copies the audio they name. The
  form of each list stands in [lists.md](../stem_training/lists.md). It takes a
  new folder and stops when the dataset lacks a table, a field or a file, or
  when `metadata/usage.jsonl` lets one person both teach and test the noise
  network. `not_learned.json` gives a reason for every track that does not
  teach: one that is reserved for testing, one without a side, one with a fault.
  The sides of `noise_network` hold for the noise lesson alone. A track that
  tests the noise network may be in `songs.json`, unless a row of
  `stem_separation` keeps it out. `undecided` keeps a track out of both.
  A person may teach the large network in one recording and be tested in another.
  The command names these people, and `project.json` lists their recordings. Such
  a test is not one of a new singer.
  `authors.json` follows `metadata/author_pages.jsonl`. An author whose pages
  nobody has read is `held`, and nothing learns from the held ones.
  `owners_words.json` and `heard_clean.json` are empty. They are for what a
  person says after listening.
  How loud the room of each voice is, from `metadata/rooms.jsonl`, lies in two
  files `own-noise.json` under `audio/first-training/critique/truth`, where the
  noise lesson looks for it.
  `computed_stems.json` names the parts that also hold sound which was computed,
  such as a fitted filter or a share of a reverb. They teach like the others.
  `--link` makes hard links in place of copies. Never change such a file, it
  is the file of the dataset.
- `pauses` finds the pauses of every voice and writes
  `audio/eyes/pauses/map.jsonl`, from which the headphone filter learns.
- `cuts` replays the noise cuts that the dataset counts as clean or that
  passed both of its checks. It writes them with `words.jsonl` and
  `looked-at.jsonl` to `audio/first-training/cleaner/songs-1`. A second run
  goes on where the first one stopped. `--voices` picks some of them.

  The checks were made on the archived sound, and a replay can differ from it:
  `archive_match` in `cut.json` tells. `render_checks` in the dataset holds the
  differences measured so far. A cut that strayed by more than 256 steps of 24
  bits, which is one step of a 16-bit file, is refused. Look again at a replay
  from a device that `render_checks` does not name for that cut.
- `pin_songs` adds the seconds in which each voice sounds.

The dataset also names noises and rooms that others have recorded, without
their audio. A large run needs them when its recipe asks for reverb or for
single noises, and the noise lesson needs steady noises to learn from and to be
tested with. Download the files from the pages in
`metadata/outside_noises.jsonl`, `metadata/outside_rooms.jsonl` and
`metadata/outside_steady_noises.jsonl` into one folder. A `.zip` can stay packed.
Unpack a `.7z`, for example with 7-Zip. In a `.parquet`, `file` names a column
and the `speaker_id` of a row: write the bytes of the sound in that cell to a
`.wav` file. Then add them to the project:

```sh
musetric-multitracks outside multitracks-dev project downloads
```

It looks for each file by its name, compares its `sha256`, and copies it to
`audio/outside`. A sound that is not found by its name is looked for by its
hash, so an unpacked one can have any name. A row with `take_channels` has no
hash of the whole file: keep the name of the original there. The command cuts the
passage out of it and compares `samples_sha256`. The rooms are prepared as the
dataset tells, and each must match its `samples_sha256` too. The lists are
`recorded_noises.json` and `recorded_rooms.json`. The steady noises go into
`rounds/steady_noises.json`,
beside those of the dataset, which all teach. `licensed_recordings.json` names
the licence of each recording whose author has no row in `authors.json`. What is
not in the folder is left out and named in `outside_missing.json`. Run it again
after another download, and before the list of the noise lesson.

To list what the noise lesson learns from and is tested with:

```sh
python -m musetric_toolkit.stem_training.clean_sides lesson.json \
  --heard project/tools/train/heard_clean.json \
  --single-seconds project/tools/train/seconds-1.tsv
```

It names each recording that waits for somebody to listen, and leaves it out.

To take the leak of the headphones out of one voice:

```sh
python -m musetric_toolkit.stem_sources.sources.take_headphones \
  --songs project/tools/train/songs.json --root project/audio \
  --map project/audio/eyes/pauses/map.jsonl \
  --voices r0128.dry_lead --out less-headphones
```

### Settings that a person fills in

`stem_sources` knows twelve [settings files](../stem_sources/readme.md#settings-files).
None of the commands above needs one. `project` writes two, from the sides in
`metadata/usage.jsonl`:

- `rounds/steady_noises`: `halves_by_hand` names the side of every performer.
  `without_a_singer` is left out, for every voice of the dataset has a singer
  or an artist to name. Add it when a rest without a singer comes from elsewhere.
- `eyes/pause_noise`: the accompaniments in which the singer is heard, and every
  recording with a voice that does not stand on the learning side.

In `tools/train` it also writes `held_seconds.settings.json`. `over the quarter`
says of a voice whether it `stays` or `goes` when more than a quarter of its
singing is held. The answers come from the decisions `keep_rest`. For any other
voice the noise lesson stops and names it, and a person who has listened to it
answers.

The dataset has no answer for the other ten settings files. Whoever runs their
command writes the file:

- `clean/bank`, `clean/check_cleaner`, `clean/check_noise_floor`,
  `clean/guaranteed` and `clean/train_cleaner` hold the choices of one
  experiment. Each numbered key is one song that somebody picked for it.
- `eyes/pause_clock` and `sources/planted` name the examples of a check.
- `rounds/albumdb`, `rounds/ccmixter` and `rounds/tally` belong to rounds of
  listening that were built from downloads. The dataset holds what came out of
  them, the aligned stems.
