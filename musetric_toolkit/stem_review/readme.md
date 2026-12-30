# Isolated stem review

Run `musetric-stem-review catalog DATASET` on a local Multitracks snapshot.
Each line identifies a vocal stem, the selected noise trial and the ranges
counted in one experiment. Check holds, author rights and evaluation splits
before using any interval.

For a selection from `noise_replays`, run
`python -m musetric_toolkit.multitracks.main_cli trial DATASET TRIAL OUTPUT --require-exact`.
For a selection from `raw_rebuild`, run
`python -m musetric_toolkit.multitracks.main_cli raw DATASET TRACK ARCHIVE OUTPUT`.
Add `--apply-edits` for the edited stage. This checks the input PCM
and both resulting layers. An estimated headphone signal can differ
from the archived monitor.

## Listening comparisons

Run `musetric-stem-review reference CHECKPOINT STEM OUTPUT.wav --device cuda`
in an environment with the optional Inworld Voice Isolator package,
its local v1.5 weights, PyTorch and SoXR. The reference uses the foreground
policy on each channel at 48 kHz. Measure the level over 50 ms blocks
within 20 dB of the loudest block and bring it to -25 dB before inference.
The original gain, sample rate, length and channel order are restored.
Use a new output path. Keep these renders separate from learning targets.

`measure.compare` accepts aligned arrays shaped as frames by channels.
It measures power across channels and uses the stronger channel for
spectra and periodicity in each quarter second. Check the input,
the removed part and the remainder together at the same gain.

`desk.py` serves a local listening pack of FLAC files with an
`about.json` description in its `text` field. Use distinct directories
for the pack, the reviewer's reports and the call log. Give the reviewer
only audio and metadata cleared for that session.

`mixing.mix_stem` adds an independent recorded noise excerpt to an
approved segment. It verifies source digests and scales the pair.
Reserve evaluation material before choosing sources and preserve
the recipe alongside the split.
