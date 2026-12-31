# Checking a cut

Numbers point to places. The word is given after a look at them, and a
listen. A cut that passes one check may fail another, so go through all.

## 1. The noise alone

Look at the spectrogram of `taken.flac` before any number, whole and then
from near. It should look like an empty room. A sung line, a held tone, a
breath or a note of the band in it means the cut took sound. Low tones
need a long window to be seen.

```sh
python -m musetric_toolkit.stem_sources.eyes.near taken.json song.lead \
  song.lead@33.0-36.0 --root . --out pictures
```

`taken.json` lists the files to draw in the form of `songs.json`.

## 2. What the cut itself says

In `cut.json`, under `told`:

- `floor_known_s` is how many seconds had a known noise. 0 means that at
  most hums were taken.
- `floor_not_known_s` lists places where nothing was taken. They prove
  nothing about the cut.
- `moved` is filled when a whine drifts. Check the start and the end of
  the song.
- For hums, `why_not` tells why a pitch stayed: "nothing there", "not
  sure", "doubtful", "heard in too few parts", "lost in parts", "sinks
  alone" (it follows a note, so it belongs to the music) or "fails the
  laid hum" (refused by hand). `louder_after_s` are places to listen to,
  not faults. `fades_s` is where the hum goes with the song.

One more question can be put to the recording itself: does a tone that
somebody held stand in the rests and pass for noise.

```python
import soundfile as sf

from musetric_toolkit.denoise_audio.held_tones import asked

audio, rate = sf.read("voice.wav", always_2d=True)
print(asked(audio, rate))
```

`stops` is true when a held tone was found or the noise is in doubt
somewhere. Look at those rests before the cut is used.

## 3. The worst places

```sh
python -m musetric_toolkit.stem_sources.clean.judge_cut \
  cuts/song/lead/as-it-was.flac cuts/song/lead/cleaned.flac --out judged.json
```

This names the three worst places of each kind of fault. Look at each
one. With `--older` it also compares an earlier cut of the recording.

## 4. Were the rests shut

```sh
python -m musetric_toolkit.stem_sources.clean.shut_rests cuts/song/lead
```

Below the lowest sung tone stands only the room. The answer tells how far
it lies over the noise taken, in the quietest tenth of the singing.

- 0 to 3 dB is a good cut.
- 8 dB and more is a bad sign. Over 10 dB the rests were surely shut, and
  noise is left under the singing.
- It is blind to hiss over 1 kHz, to basses, to several voices and to
  recordings that are silent in the lows.

For hiss, compare the valleys between the formants from 1 to 10 kHz
during loud singing with the noise taken. Up to 6 dB the rests were open.
More proves nothing, since breath fills the valleys too.

## 5. From near

- Steps: the noise jumps by 8 dB or more within a second, above 150 Hz,
  where the recording does not.
- Ends of words cut off, breaths thinner than in the recording.
- A line of the hum left alone between two words.
- A sound that stands alone in a rest is a click of the lips or a drum in
  the headphones. Draw the band above it to tell them apart.
- One file may hold two recordings. Judge each by itself.

## The word

- Hold back seconds, not whole recordings, with half a second on both
  sides. A recording waits when over a quarter of its singing is held, or
  when one fault runs through all of it.
- The noise layer gets a word of its own. To teach anything it needs at
  least 5 s of rests in which neither the band nor a beat was found.
- After `fixed_lines` say that the hum was cut, not that the recording is
  clean. To prove a hum cut, lay a hum of known level into a passage of
  the band without one: at least 10 dB must go, and nine of ten windows
  must hold no more than before it was laid in.
- A new cut needs a new word.
