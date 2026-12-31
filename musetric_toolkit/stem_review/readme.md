# Isolated stem review

Run `musetric-stem-review catalog DATASET` on a local Multitracks snapshot.
Each line identifies a vocal stem, the selected noise trial and the ranges
counted in one experiment. Check holds, author rights and evaluation splits
before using any interval.

For a selection from `noise_replays`, run
`python -m musetric_toolkit.multitracks.main_cli trial DATASET TRIAL OUTPUT --require-exact`.
For a selection from `raw_rebuild`, run
`python -m musetric_toolkit.multitracks.main_cli raw DATASET TRACK OUTPUT`.
It reads the raw takes from the snapshot. For a snapshot without them put
the author's ZIP before OUTPUT, and the takes come from there.
Add `--apply-edits` for the edited stage. The receipt compares the input
PCM and both resulting layers with the archive, and with `--require-exact`
a difference stops the command. An estimated headphone signal can differ
from the archived monitor. Use the matching monitor and explicit
`--apply-rounding` only where the record supplies a verified correction
for CPU computation differences. This step precedes any manual edits.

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

## Verify a comparison

Run `musetric-stem-review compare INPUT OURS REFERENCE OUTPUT` on a
common timeline. Add `--bleed LAYER` to select a headphone example.
The new directory contains a report and the quarter-second measurements.
The suggested passages can include singing, breaths and other sounds.
Level differences alone cannot identify a mistake.

Run `musetric-stem-review sustained STEM OUTPUT` to listen for possible
changes between partials in held notes. Compare `candidate.flac` with
the original and listen to `extra.flac` separately. Keep the original
until someone has checked the result.

For a recorded trial, check the file against the development dataset
manifest. Use `musetric-stem-review replay RECORD STEP INPUT OUTPUT`
with the JSON record, its step key and the input at that stage.
Use `--band INSTRUMENTAL` for leakage. Use the pinned CPU environment
and set the numerical libraries to one thread. An incomplete reference
prevents replay. An unsupported delay produces only a receipt.

Each PCM digest covers interleaved signed 24-bit sample values stored
as little-endian 32-bit integers, with no left shift. The command checks
the input and the two results. A different numerical backend can change
a sample. Check the inputs and environment if verification fails.

For a private review run
`python -m musetric_toolkit.stem_review.workbench FOLDER`.
Supply a trusted `index.html` and `queue.json` in that folder.
Each queue entry has an ID, a summary, display data, optional images
and layers with local filenames and SHA-256 digests. The server listens
on the loopback interface and appends decisions to `votes.jsonl`.
Keep the queue, paths, reviewer comments and reference audio private.

Run `musetric-stem-review changes INPUT CANDIDATE` to locate changes
without a reference model. Each region spans consecutive quarter seconds
with the same flag. Both the input and difference must exceed -95 dBFS.
A level drop of at least 3 dB takes priority. It is marked quiet below
-60 dBFS input. Otherwise a difference within 12 dB of the input
marks a strong estimate. Levels refer to the block with the loudest
difference in the region. These flags locate passages for listening.
They do not identify a sound or establish that a removal was safe.

## Quiet passages with energy above 18 kHz

`quiet.quiet_cut` accepts a 44100 Hz array of signed PCM24 values stored
in int32, shaped as samples by channels. It selects runs of at least
three seconds of steady low-level energy dominated by frequencies above
18 kHz. Short frames check each channel individually. An audible-band
transient or a change in level can interrupt the run.

The preview leaves half a second untouched at each end of a run and
fades the reduction over 200 ms. Listen to the returned candidate and
the removed part around both boundaries. A stable spectrum can belong
to an instrument or a vocal effect. Keep these trials separate from
approved targets. The replay command checks the recorded boundaries
and PCM digests.

## Review a restored breath or note

A `restore` comparison takes the input before noise reduction and the
previously cleaned version as `--prior FILE`. Supply the same input stage
for both versions. The command checks both hashes and returns a selected
time and frequency range from the original difference to the voice.
It uses the same fades and frequency edges as the raw repair tool.
The output pair must still sum to the input at every sample. Check both
ends of the change for a sudden return of background sound. These are
listening candidates and do not change a training decision.
