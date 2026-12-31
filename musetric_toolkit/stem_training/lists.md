# The lists of a training project

What the programs of [stem training](readme.md) read, what each file
holds and which command needs it. Data stay out of this package.
The lists belong to a dataset or to a local project.

A project made by `musetric-multitracks project` from the public dataset
has the lists marked D, in these same forms. The others are made by the
program named beside them or written by hand.

## Where they lie

| Setting | What it names |
| --- | --- |
| `MUSETRIC_STEM_PROJECT` | the project, with `tools/` and `rounds/` in it |
| `MUSETRIC_STEM_DATA` | the folder of the training lists, `tools/train` of the project if left out. `--data` sets it for one command |
| `MUSETRIC_STEM_AUDIO` | the folder from which the lists name their audio, and where `decoded/` keeps what was read |
| `MUSETRIC_STEM_WORKSPACE` | the folder from which the lists name what lies outside the audio: every noise and room, whose path begins with `assets/`, and the folders of the rounds. The audio folder if left out |

A song has its id in every list, such as `a01`. A voice is a song and a
role, `a01.dry_lead`. Every `file` stands beside its `sha256`, seconds are
counted from the start of the file, and `half` is `learning` or `testing`.

## Songs and people

Every training needs the first four, and `verify` checks them. A noise
lesson needs the next three too.

| File | What it holds |
| --- | --- |
| `songs.json` D | `[{"song", "singer", "heard": {"voices": [person], "band": [person]}, "stems": {role: {"file", "sha256", "sounds"}}}]`. `"dry": true` marks a lead without an effect. `rooms` lists true effect stems |
| `authors.json` D | `[{"author", "also": [name], "state", "pages": [address]}]`. The state is `forbids`, `held`, `no site found`, `critical but free` or `read and nothing found`. The first two are never learned from. It may also lie in `tools/fetch` |
| `second_guard.json` D | `[{"sha256", ...}]`, recordings nobody learns from. `second_guard.py` also reads `group`, `kind`, `name`, `file`, `at`, `where`, `music` and `place` of each piece |
| `outlook.json` D | `{"recordings": [{"song" or "single", "singer", "only", ...}]}`. A recording with `only` stays out of every training |
| `held_seconds.json` D | `[{"voice", "from", "to", "reason"}]`, seconds of a voice that are not learned |
| `never_noise.json` D | `[{"song", "track", "file", "pieces": [[from, to]], "why"}]`, sounds of a singer that must not be taught as noise |
| `never_clean.json` D | `[{"files": pattern, "known_as": pattern, "why"}]`, recordings that never count as clean |
| `licensed_recordings.json` | `[{"sha256", "person", "licence", "page"}]`, noises and test takes whose makers have no entry in `authors.json` and stand by an open licence. `licensed.py` writes it, and `musetric-multitracks outside` for the noises that it adds |

## The noise lesson

`clean_sides.py` makes the list of clean recordings, `train-loudness`
learns from it and `check_loudness.py` reads the result.

| File | What it holds |
| --- | --- |
| the clean list | `[{"kind", "song", "track", "file", "sha256", "person", "half", "why", "own_noise_db", ...}]`, written by `clean_sides.py` |
| the list of noises | `[{"noise", "person", "half", "kind", "file", "sha256", "from", "to", "top_hz"}]`, written by `clean_sides.py --noises` |
| `noise_sides.json` D | who stands on which side: `sides` is `{person: half}`, the other keys name the recordings that stay out, stand low in the lesson or are only listened to |
| `accepted_cuts.json` D | `{"versions": [{"commit", ...}]}`, the versions of the cut whose result may teach. `page` and `answered` name the answer that accepted it, or `not heard by the owner` says why two looks were enough |
| `owners_words.json` | `{"words": [{"sound", "page", "question", "answer"}]}`, what was said of one recording. `sound` is its sha256. The answer has to stand in `answers.json` of that page |
| `clean_bands.json` D | `[{"song", "person", "why", "tracks": [...], "out": [...]}]`, bands laid together from clean tracks |
| `synthesised_tracks.json` D | `[{"kind", "song", "track", "half", "file", "why"}]`, instruments that no microphone recorded |
| `../rounds/steady_noises.json` D | `{"pieces": [...], "left_out": [...]}`, also written by `stem_sources.rounds.steady_noises` |
| `../eyes/clean_marks.json` D | recordings read as clean or noisy in a spectrogram |

## The large run

A run reads a list below only when its recipe or its options ask for it.

| File | Needed for | Form or maker |
| --- | --- | --- |
| `recorded_rooms.json` | every reverb: songs that are changed, and `--effects` | `[{"half", "place", "file", "sha256", "channels", "rt_s", "author", "licence", "page"}]`, by `recorded_rooms.py`, or from the dataset by `musetric-multitracks outside` |
| `recorded_noises.json` | single noises laid over a song | `[{"sort", "half", "kind", "file", "sha256", "place": [from, to], "author", "licence"}]`, by `recorded_noises.py`, or in the same way |
| `noisy_voices.json` | `noise` without `--clean-words` | `{song: {role: [reason]}}`, by `noisy_voices.py` |
| `guest_bands.json` D | `guests` | `{group: [{"name", "file", "sha256", "heard"}]}` |
| `moved_copies.json`, `laid_solos.json` | `moved_band`, `laid` | by `moved_copies.py` |
| `tuned_voices.json` | `tuned` | by `tuned_voices.py` |
| `other_notes.json` | `raised`, `louder` | by `other_notes.py` |
| `intervals.json` | `intervals` | by `make_intervals.py` |
| `unsung.json` | `unsung` | `[{"place", "file", "sha256", "start", "end"}]`, places of strange bands in which nobody sings, written by hand |
| `next_songs.json` | `next_songs.py`, which makes the list of songs of the next network | `[{"song", "why", ...}]`, one change of a song a row: `wet`, `cut`, `leave_out`, `move` with `to` and `places`, or a whole `new` song |
| `bands_that_stay.json` D | `moved_places.py` | `{song: reason}`, bands that are never moved |
| `tops.json` D | `clean_songs.py`, which makes the list and the words of a run on clean stems | `[{"song", "stem", "of", "top_hz", "answer"}]` |
| `moved_places.json`, `second_leads.json` D | given to `--moved-places` and `--second-places` | `[{"song", "band" or "lead": sha256, "places": [[from, to]]}]`, by the programs of the same name |
| `leads_for_effects.json` | given to `--effects-over` | `[{"song", "why", "fall_db"}]`, by the program of the same name |
| `single_tracks.json` | given to `--single-tracks` | by the program of the same name |

## Looks at labels and checks

| File | Needed for |
| --- | --- |
| `check_songs.json` D | `check.py`, `curve_points.py`: `[{"song", "singer", "truth", "tracks", "asked", "why", "sha256"}]`, songs nobody learned |
| `kinds.json` | the makers of moved copies, `outlook.py`, `solo_probe.py`, `label_looks`: `instruments`, `songs`, `solos` and `voices` with their kinds |
| `earlier_answers.json`, `asked_places.json` | `label_looks`, optional: what was answered by ear before, and places already explained |
| `left_out.json` | `withheld`: `{"kinds": {name: [song]}, "share_a_twin": [[name, name]]}` |
| `held_sounds.json`, `other_violins.json` | `held_sounds.py`, `second_guard.py`: sounds a young network takes for a voice |
| `noise_trials.json`, `effect_songs.json`, `room_hits.json` | `noise_trial.py`, `effect_apart.py`, `recorded_room.py`: the songs and the recorded hits they measure |
| `voice_left.json`, `own_effects.json`, `calm_rests.json` | the modules of the same name, `more_noise.py` for the last |
| `bleed.json`, `noise-in-voices.json` in `queue/` of the audio folder | `data_audit.py` reads both, `mover.py` the first, `next_songs.py --noise`, `still_lines_rule.py` and `still_lines_trial.py` the second. Written by `bleed` and `noise_in_voices` of `stem_sources.rounds` |

## Settings of one project

What a program knows of one collection stands in
`<program>.settings.json` beside the lists. A program that needs a key
stops when it is missing and says which.

| File | Keys |
| --- | --- |
| `held_seconds` D | `over the quarter`: `{voice: "stays" or "goes"}`. A voice of which more than a quarter is held is refused until this says what becomes of it. From the dataset come the answers that it has |
| `second_guard` | `named, and yet free to learn`: `{record: [name]}`, makers named by a guarded record who may be learned from. Without the file nobody is excepted |
| `check` | `learned` and `placed`: songs that are checked beside those nobody learned |
| `check_loudness` D | `long held`: recordings with long notes. `of the opera`: how the names of one group begin, for a row of its own. From the dataset both come empty: the group has no row, and long notes are looked for in the recordings named after an instrument alone |
| `moved_copies` | `accounts of others`: names in a file that say a guest played it. `single_tracks.py` reads it too |
| `leads_for_effects` | `tail seen`: `{song: reason}`, leads that are not dry though no measure tells |
| `noisy_voices` | `taken back`: `{song: {role: reason}}`, measures that a closer look found wrong |
| `label_looks` | `young`, `late`: weights of the networks that look. `singers`: songs whose clean leads are laid into bands of others |
| `curve_points`, `data_audit`, `held_sounds`, `solo_probe`, `played`, `apart` | the songs, pages and folders each of them asks about |
