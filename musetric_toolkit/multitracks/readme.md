# Multitracks

These commands read a local copy of
[Musetric Multitracks](https://huggingface.co/datasets/musetric/multitracks-dev),
with its metadata and its audio, and replay the published recipes.

## Make a processed voice

The dataset holds source recordings, annotations and parameters. It holds no
sound that we processed. Every denoised voice is made here from its row in
`metadata/processing.jsonl`:

```bash
python -m musetric_toolkit.multitracks.main_cli processed multitracks-dev t0099 cut-t0099 --flac24
```

The command takes the cut that `joint_assessment.trial_id` names and writes
`cleaned.flac`, `taken.flac`, `headphones.flac` where the accompaniment was
taken out of the voice first, and `receipt.json`. The layers add up to the
recording, sample by sample. `joint_assessment.decision` says what the cut is
good for: a refused voice stays as recorded.

- `trial DATASET TRIAL_ID OUTPUT` makes any other cut of `noise_replays`.
- Ten leads are cut from their raw takes. Pass the ZIP of the author, which
  `raw_rebuild.source_page` links, as `--archive stems_raw.zip`.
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
