# Stem diagnostics

Use these programs and functions for review. They leave labels, permissions
and training plans unchanged. Use finite floating-point audio at 44100 Hz.
Confirm suspicions by listening and inspecting the source tracks.

## Look at the labels before a long run

Three programs read the [lists of the project](../lists.md) and take the
judges from `label_looks.settings.json`. They write beside the runs and
change no label.

```sh
python -m musetric_toolkit.stem_training.diagnostics.withheld parts --parts 3 --of-each 1
python -m musetric_toolkit.stem_training.diagnostics.label_looks songs
python -m musetric_toolkit.stem_training.diagnostics.label_looks list --strangers
```

1. `withheld` draws the songs of networks that each miss other singers.
   With `--laid` some songs get a foreign voice into their band, so that
   the number of found mistakes can be known. Train a short run on each part.
2. `label_looks songs` keeps what the judges say of every song. `voices`,
   `solos` and `rooms` do the same with voices, solos and effects laid by
   us, and `share` tells how many of those were found.
3. `label_looks list` names the places where the judges and the labels
   disagree. `--strangers` lets a judge speak only of songs it has not
   learned. `laid` reads the mistakes of `withheld --laid`.
4. `places_to_hear` names the places of a listening page that are worth an
   ear, and quiet stretches for controls.

## Check a cleaned voice

Use synchronized PyTorch tensors shaped `(channels, samples)`.
The `clean` and `removed` layers should sum to the original voice stem.
Use an independent estimate of the voice from the original mix for
`estimate`. The methods work on excerpts. Times start at the first sample
of the excerpt.

```python
from musetric_toolkit.stem_training.diagnostics import between_words, cut_audit

levels = between_words.gaps(clean)
steady_hiss = None if levels is None else between_words.stands(levels)
measurements = cut_audit.measured(estimate, clean, removed)
suspect_intervals = cut_audit.places_in(measurements)
```

- `gaps` compares the quietest 80 ms in three-second windows with activity
  near both ends. It returns no result with fewer than ten usable windows.
  A stable high-frequency floor can indicate hiss that a gate hides during
  long rests. A negative result does not establish that the voice is clean.
- `places_in` finds octave bands where the estimate supports sound missing
  from the cleaned layer. It requires a local rise in the removed signal
  and a projection onto that signal. A loud steady floor alone does not
  qualify. Use short excerpts with context to limit spectral memory.
- `file_quality.held_at_the_peak` counts near-peak runs of at least three
  samples per channel and returns the largest count. Its NumPy input is
  shaped `(samples, channels)`. A high count warrants a clipping check.
  `sung_heights` takes mono samples and reports the duration and 5th, 50th
  and 95th pitch percentiles of sustained notes in Hz.
- `pauses.pauses(voice, band)` takes aligned mono NumPy arrays and returns
  a rest mask and a vocal reference level. Use `pauses.amid(mask)` to
  exclude transitions. Pass the result and the level to
  `pauses.told_of(estimated_voice, band, mask, level)` to measure residual
  power and its component correlated with the accompaniment in dB.
- `leading_line.followed` takes a NumPy array shaped `(channels, samples)`.
  Use `leading_line.runs(result, over_db, least_s)` to find dominant pitched
  stretches. Multiply the half-open frame indices by `FRAME_S` for seconds.

## Check labels against model estimates

Use the same stereo reference for each model, with five roles in
`song_unet.STEMS` order. Each tensor has shape `(5, 2, samples)`.
Choose models independently of the data under review. Pass only their
predictions to the panel. Optionally add a separate comparison model to
`looks` and name it with `comparison=` to report whether an error fades.

```python
from musetric_toolkit.stem_training.diagnostics import label_audit

looks = {
    name: label_audit.products(reference, stems)
    for name, stems in predictions.items()
}
rows = label_audit.places_of(song, looks, list(looks))
queue = label_audit.in_turns(rows)
```

The `song` manifest supplies the ID, available roles and whether the lead
is dry. The panel scores complete half-second intervals and checks for
false vocals, missing vocals, swapped lead and secondary voices, and
effects on a dry lead. A model consensus can reflect a shared model bias.

- For a false vocal, use `taken_sounds.told_of(row, voice, band, tracks, labels)`
  on matching NumPy excerpts shaped `(channels, samples)`. The two dictionaries
  map track IDs to signals and optional display labels. The output ranks
  candidates by correlation and scores a joint fit of up to three tracks.
  Use `lag_of` and `moved` to align matching recordings before slicing.
- For a pitch control, `clash.a_semitone_off(voices, band)` takes two
  stereo PyTorch tensors. It returns a band shifted by one semitone in the
  less compatible direction, the shift and its pitch-class similarity.
  Compare separation results with and without this change.

## Check the evaluation split and training log

- `validation.drawn(songs, parts=5, of_each=1, seed=1)` returns lists of
  held-out song IDs. Use only eligible songs and canonical singer IDs.
  The sampler keeps each singer together, balancing songs, active
  duration, harmony and backing. A larger `of_each` deliberately repeats
  each singer across that many folds. Use `traits_of` and `one_sided`
  from `musetric_toolkit.stem_training.spread` to inspect contributor,
  style and instrument coverage separately.
  Check for shared contributors and duplicate recordings before use.
- `curve.by_thousands` averages loss rows in 1000-step blocks with as
  many rows as the fullest observed block. `by_kept_point` reports the
  mean and count by validation group at each checkpoint.
  `same_examples(run, other)` compares the common prefix of two
  `examples.jsonl` files, up to 200 rows by default.

Run the synthetic tests from the project root.

```sh
python -m unittest discover -s musetric_toolkit/stem_training/diagnostics -t .
```
