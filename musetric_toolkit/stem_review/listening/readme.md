# Annotation rounds

Run `musetric-annotate` in Lab. Keep plans, inputs, generated rounds and answers
outside the code repository. Start with the most useful decisions for
[one review batch](https://github.com/musetric/headquarters/blob/main/practices/working-with-the-owner.md).
Use a fresh folder after reviewing the previous answers and revisiting the candidates.

```sh
musetric-annotate init quality PLAN.json INPUT.flac CANDIDATE.flac
musetric-annotate validate PLAN.json
musetric-annotate build PLAN.json ROUND
musetric-annotate serve ROUND --product APP --port 8765
musetric-annotate export ROUND ANSWERS.jsonl
```

Pass the app checkout with its installed dependencies once to compile the
spectrogram worker, or use `--painter WORKER.js`. Reopen with `serve ROUND`.
To register a built round in the listening library give its entry
`page` set to `builder`, the absolute folder in `data`, a free `port` and a
`label`. The default worker is `ROUND/painter.js`. Use `--all` on build only
for an explicit full review.

## Compose a plan

- Run `init` with `noise`, `roles`, `quality`, `compare` or `cards`.
  Omit the input files to get an editable example. Each form is an array
  of fields. List form names in each item's `forms`, then add any item
  `fields`. The same host can mix all tasks.
- Give items, tracks and fields stable IDs using letters, digits, hyphens
  and underscores. Start with a letter or digit. Use `group` for queue
  headings, `notes` for details and `previous` for earlier observations.
  Add `context` or `images` with `path` and `caption` for visual review.
- Map track IDs to paths relative to the plan or to objects with `path`,
  `name` and optional `sha256`. Use aligned mono or stereo audio.
  `start_frame` is inclusive and `end_frame` exclusive in each input.
  For a pre-cut file, `origin_frame` places its frame zero on the source timeline.
- Set `mode` to `switch` for alternatives, `mix` for independent solos or
  `difference` for an input followed by candidates. The last candidate
  opens first. The removed layer is input minus candidate. Optional
  `boost_db` raises it in solo. A difference can include useful sound.
- Give each field an `id`, `label` and `kind`. Supply `options` for `choice`,
  `multi` and `events`, `min` and `max` for `rating` and `number`, and optional
  `lines` and `placeholder` for `text`. Add `help`, `tab`, `optional`
  or jump times in `at` in absolute seconds. Set `track` to a track ID or
  `*` for each track (each candidate in difference mode).
- Two jump times also offer a loop. Drag its handles or use the arrow
  keys. Use `Add loop range` for an interval and `Add point` for a single
  frame position. Mark repeated sounds separately. A point has no end.
  `No events` records an explicit empty list. Missing answers are null.

Use `+ Comment` for the item or `+` beside a question. Each accepts multiple
comments. They start without markers and never count as required answers.
In a comment, add labels separated by commas. Use `+ Time` for the current
point or active loop, `+ Mix` for what you hear or `+ Both` for a pair.
Repeat for each occurrence. Select a marker to return to it on pause.
A time restores the spectrogram view. A mix restores the layers, version
and listening levels. Use `×` to remove either part and `Undo` to recover it.

Exported `comments` link to a question by ID or to the item with a null
question. Each marker has a nullable `time` and `mix`. Time positions and
view bounds are absolute frames at the window rate, with exclusive ends.
Resolve mix keys against `parts`. Older single notes remain in the answer's
`comment` field until edited in the list.

Answers and edits stay in `answers.json` and `answers.log.jsonl`.
Export reads the saved revision, including partial items, source digests,
layer IDs and absolute frame positions. A review decision alone does not
admit a track to training.
