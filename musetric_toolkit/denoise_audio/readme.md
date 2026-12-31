# Noise and headphone sound in a recording

Takes the room, the hum and what leaked from the headphones out of one
recorded voice or instrument, without a trained network. Every cut gives
layers that add up to the recording to the last bit, so nothing is lost
and what was taken can be heard. How to tell a good cut from a bad one is
in [checking.md](checking.md).

## The noise cut

The noise is the room. The cut learns it from the rests of the recording,
between the phrases, and takes nowhere more than those rests hold. The
rests near a place count most, and the noise glides from one rest to the
next. Hums and whines that stand still, or drift with all their
multiples, are followed under the sound. Where no rest tells the noise,
nothing is taken.

```sh
musetric-denoise voice.wav cut
musetric-denoise voice.wav cut-by-hand --parameters byhand.json
musetric-denoise band.wav cut-hum --method fixed_lines --parameters hum.json
```

The new directory holds `estimate.wav` (what was taken), `remainder.wav`
(the cleaned recording) and `receipt.json`. Add `--device cuda` to compute
on the card. The card and the processor may differ by one 24-bit step in
a few samples.

A profile names one exact version of the method. The default is the
newest one. Published recipes name theirs, and a named profile keeps
giving the same samples.

## A list of recordings

```sh
musetric-denoise-list voices.jsonl cuts --root recordings
```

Each line of the list is one recording:

```json
{"id": "song/lead", "path": "song/lead.flac", "noise_settings": {"named_hz": [1009.0]}}
```

- `noise_settings` holds the settings below and may be `{}`. A row
  without the key is not cut. Its path can serve `borrowed_rests`.
- `method` may be `steady` (the default), `fixed_lines`, `hum50` (a
  mains hum of 50 Hz with its multiples) or `floor` (an earlier, simpler
  noise cut).
- The directory `cuts/song/lead` appears when the recording is done, with
  `as-it-was.flac`, `cleaned.flac`, `taken.flac` and `cut.json`. The last
  one records the settings, the profile, the hashes of the sound and of
  the code, and what the cut found.
- Every file is FLAC of 24 bits, so a recording saved in floating point
  has to be brought to 24 bits first.
- The same command goes on where it ended. It refuses to pass over a
  finished directory made with other settings.
- A file named `stop` in `cuts` ends the run before the next recording.

The rows of a Multitracks dataset have this form, so a published cut is
repeated as it is:

```sh
musetric-denoise-list DATASET/metadata/processing.jsonl replay --root DATASET \
  --files DATASET/metadata/files.jsonl --only t0351
```

## Settings by hand

Start without any. Times are seconds of the whole recording. After a look
at the cut, add what the recording needs.

| Setting | Form | When |
| --- | --- | --- |
| `vocal` | `false` | an instrument or a band, which has no breaths or lips |
| `borders_s` | `[41.2]` | the file is laid together from takes in different rooms: where they meet |
| `rests_s` | `[[3.0, 3.6]]` | a bare rest was missed, at least 0.12 s long |
| `rests_s` | `[[3.0, 3.6, 50.0, -10.0]]` | the part around second 50 has no rest and borrows this one, 10 dB softer |
| `borrowed_rests` | `{"track": "song/double", "seconds": [[33.7, 34.4]], "gain_db": -15.7}` | the recording has no rest at all, but another one from the same microphone and room has |
| `lines_alone_s` | `[15.0]` | in the part around this moment take only hums and whines |
| `named_hz` | `[1009.0]` | a whistle stands here and was left |
| `stays_hz` | `[[20, 90]]` | this range belongs to the sound and stays |
| `untouched_s` | `[[11.6, 13.0]]` | nothing is taken here |
| `given_s` | `[[3.0, 4.0]]` or `[[15.0, 16.0, 500, 4000]]` | everything here goes to the noise, or only this range of Hz. It fades over 15 ms, so end it 40 ms before a word |
| `mute_frames` | `[[0, 4410]]` | these samples are silenced before the cut and go to the noise |

In a list, `track` names the lending recording. For a single file give it
with `--donor` and leave `track` out.

`fixed_lines` takes only hums that never move, such as those of the mains
or of a device, and needs no rests. This is the cut for a band that never
stops playing.

| Setting | Form | Meaning |
| --- | --- | --- |
| `fit_hz` | `[119.98, 1000.0]` | pitches of the hum, within 1 Hz. Every multiple of their common ground pitch is asked too |
| `highest_hz` | `8000` | ask no multiple over this pitch, 16000 by default. With 0 only `fit_hz` is asked |
| `refused_hz` | `[440.0]` | a multiple that must stay, such as one that a note covers |

Every pitch gets a written answer. A pitch the cut is not sure of stays.

## The sound of the headphones

Take the noise first, then what the singer's headphones let through. The
filter knows what was playing. It learns in the rests alone how that
sound reaches the microphone, follows its delay as the head moves, and
takes it from under the singing too. A range that does not prove itself
on rests kept aside is left alone.

```sh
python -m musetric_toolkit.stem_sources.sources.take_headphones \
  --songs songs.json --root recordings --map map.jsonl \
  --voices song.lead --noise cuts --out headphones
```

- `songs.json` names the stems of each song:
  `[{"song": "song", "stems": {"lead": {"file": "song/lead.flac"}, "instrumental": {"file": "song/band.flac"}}}]`.
  The file must hold the very band the singer heard.
- `map.jsonl` is the map of the pauses, a line for each:
  `{"song": "song", "track": "lead", "in": [12.4, 15.1]}`. In a dataset
  every interval in `metadata/events.jsonl` with the attribute
  `vocal_rest` gives such a line, from its `recording`, `track`,
  `start_s` and `end_s`. For a new recording the command below finds the
  pauses. Every pair under `pauses` in its `pauses.jsonl` is one `in`.
- `cuts` is the output of `musetric-denoise-list` with the ids
  `song/lead`. Without `--noise` the filter works on the recording as it
  is.

```sh
MUSETRIC_STEM_AUDIO=recordings \
  python -m musetric_toolkit.stem_sources.eyes.pauses songs.json --out pauses
```

`song.lead.cleaned.flac` is the voice without both,
`taken-headphones.flac` what the filter took. "none" in the written
answer means it found no known sound, and nothing was taken.

It cannot help where the rests were muted, where the voice was tuned
afterwards, or where another version of the song was in the headphones.
Refuse a band that holds the singer's own voice.

`musetric-denoise voice.wav out --method leakage --reference band.wav`
is another method for the same sound. It needs no map and only takes
files at 44100 Hz. The samples of both methods repeat exactly only with
the same number of threads.

## What it cannot do

- A recording without an honest rest has no known noise. Notes that ring
  through the pauses and rests under two seconds in all are not enough.
- A gate or an editor may have shut the rests. The cut then learns too
  little and the noise stays under the singing.
- In drums the quiet moments hold the drums themselves.
- A whine stays where it lies right under a tone of the voice.
- Noise that beats or swells is only taken down to its lower level.
