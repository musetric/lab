# Stem training

Train a song-level U-Net or RoFormer from random weights on prepared audio.
Use a separate directory for each run. The song trainer and checkpoint
separator require CUDA. Verifying the manifest works on CPU.

```sh
musetric-stem-training --data corpus verify
musetric-stem-training --data corpus train runs/first --plain
musetric-stem-training --data corpus train runs/second --plain --shape '{"kind":"roformer"}'
musetric-stem-training --data corpus separate runs/first/weights-0010000.pt sample=mix.flac --out separated
```

Use the actual checkpoint filename. The same commands work through
`python -m musetric_toolkit.stem_training`. Pass `--help` after a command
to inspect its options, including `train-loudness` for the noise model.

## Input

The lists, their forms and the command that needs each are on
[a page of their own](lists.md). `verify` and `train --plain` need
`songs.json`, `authors.json`, `second_guard.json` and `outlook.json`.
Every option that changes the songs brings a list of its own.

- The public Multitracks dataset gives a whole project:
  `musetric-multitracks project DATASET PROJECT` writes the lists in these
  forms and copies the audio they name.
- Audio is mono or stereo at 44100 Hz, up to seven minutes, all stems of a
  song synchronized. The roles are `dry_lead`, `fx`, `double_harmony`,
  `backing` and `instrumental`. Use `voices` when only the voices together
  are known.
- Set `MUSETRIC_STEM_AUDIO` when audio lies outside the folder of the
  lists, and `MUSETRIC_STEM_WORKSPACE` to the folder from which the lists
  name their noises and rooms, `assets/...`.
- Nobody unknown is learned from. A person is let in by an entry in
  `authors.json`. A single noise or test take is let in by its open licence
  in `licensed_recordings.json`, which `licensed.py` writes after somebody
  has read the licences. Whoever forbids it stays out in both cases.
- Nobody stands on both sides: a person who tests is not learned from, under
  any name or alias.

## The order of work

1. `verify` the project.
2. Cut the noise of the voices with
   [denoise_audio](../denoise_audio/readme.md), and have two people look at
   every cut. `looked_at.py` keeps their words.
3. Make the list of clean recordings, count the dose and start the noise
   lesson. It learns how loud the noise of a recording is, cell by cell.

   ```sh
   python -m musetric_toolkit.stem_training.clean_sides clean.json --noises noises.json
   musetric-stem-training --data corpus train-loudness runs/noise --steps 1750 --clean clean.json --noises noises.json
   python -m musetric_toolkit.stem_training.asked runs/noise
   python -m musetric_toolkit.stem_training.check_loudness runs/noise/weights-0001750.pt \
     --clean clean.json --noises noises.json --out read.jsonl
   ```

   The first start on the card only writes the plan of the run. It is
   refused until `asked` has counted how often noise is asked for while
   somebody sings. Then the same command starts it.
4. Take out what the cut has to leave under the singing.
   `behind_the_cut` lays a known noise, cuts it, asks the network and
   reads how near the voice came. Its steps are `lay`, `cut`, `tell`, `one`
   and `read`, in this order.
5. Make the list of clean songs with `clean_songs`, and let
   [young networks look at its labels](diagnostics/readme.md#look-at-the-labels-before-a-long-run).
6. Start the large run, and read it with `check`, `curve_points`, `compare`
   and `mark`.

A long run is started so that it goes on without the terminal, and a file
named `STOP` in its folder ends it after the step it is at. The same start
goes on from there.

```sh
python -m musetric_toolkit.stem_training.start_run runs/large -- --plain --steps 60000
python -m musetric_toolkit.stem_training.queue_runs runs
```

`queue_runs` runs the lines of `queue.jsonl` in a folder one after another,
each from the code of its own commit. `HOLD` makes it wait, `END` ends it.
Every module says with `--help` what it does and what it writes.

Keep the plan, the lists and the decoded cache of a run together. A plan
says in `held_authors` by which rule people marked `held` were let in. A
plan without that word is from the time when runs of up to 10,000 steps
might learn from them, and is replayed by that rule. New plans never do.

## Rules that cost time to find

- **A list carries a lesson only so long.** No second of a recording is
  heard more than 100 times. With `"dealt": true` in its recipe the lesson
  deals its examples before the first step and refuses a list that is too
  short. Usually the noises run out first, so a longer lesson needs more of
  them before more voices.
- **Look at the labels before every long run.** Networks of 7,000 steps from
  random weights, each without a part of the songs, judge the songs they
  have not learned. Of voices laid 15 dB under a band they found 89%, at 20 dB
  70%, at 25 dB 34%, and of effects laid on a dry lead 91%. After
  some 50,000 steps a network has learned a wrong label by heart and no
  longer objects.
- **A look names places, it changes no label.** Most of what it names is an
  instrument that moves like a voice.
- **Weights are judged after a fall.** Between two marks the numbers swing
  more than they grow. Train 3,000 steps with a falling rate from a copy of
  the kept weights and read those, twice with two seeds.
- **Two equal runs differ.** A difference of 0.2 dB between single runs says
  nothing. Compare pairs with two seeds and one change at a time.
- **When a run is stopped.** At once if its error is no number, or if the
  middle of the gradient sizes from step 300 to 500 lies half again over
  that of earlier runs. At a mark if new singers gain less than 0.2 dB
  twice in a row, or if more instruments are taken for a singer than two
  equal runs differ by. `mark read` tells both. Write the bars down before
  the run.
- **Clean rests do not prove a clean voice.** Where an editor or a gate shut
  the rests, the noise still lies under the singing, and every check of the
  rests passes.

## Diagnostics

The [diagnostics](diagnostics/readme.md) let young networks judge the
labels, check prepared signals, build validation folds by singer and
summarize training logs.

## Mobile ONNX export

Use the `export` dependency group and a song U-Net checkpoint. The phone
implementation does not support RoFormer, streams or upper blocks.

```sh
musetric-stem-training --data corpus export runs/base/weights-0010000.pt phone
```

The exporter checks the phone implementation against the original network
on three deterministic noise windows by default. To use your own calibration
audio, repeat `--calibration FILE SECOND` with stereo 44100 Hz files and
start times in seconds. Each file must contain a complete window.
Use representative inputs before evaluating a release on devices.

The new output directory contains `song.onnx` and `window.onnx` with
their external weights. The six raw fp32 reference arrays include the
first input's spectrum, tokens and masks. Treat them as derived data
from the first recording. The exporter checks known GPU limitations
and rejects relative RMS errors above 0.00001 in fp32 or at least
0.01 in fp16. Device testing remains a separate step.
