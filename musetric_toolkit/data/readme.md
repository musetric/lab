# Musetric Data

Check the files listed in a local dataset without downloading anything.
From the lab root, point the command at a dataset checkout. An isolated
environment leaves the model environment untouched.

```bash
uv run --isolated --locked --package musetric-data musetric-data status <folder>
uv run --isolated --locked --package musetric-data musetric-data verify <folder>
```

The dataset root contains a UTF-8 `checksums.sha256`. Each line gives the
SHA-256 of the actual file, two spaces and a relative path with forward
slashes. Omit the manifest itself. Only listed files are inspected.

- `status` reports files present on disk without hashing them. A Git LFS
  pointer with the expected object ID counts as a pointer.
- `verify` reads each available file and checks its SHA-256. A pointer
  alone cannot verify the content.

Standard output is JSON with counts by state and issues by path. Exit code
1 means a missing file, a mismatch or a pointer during verification.
Exit code 2 means the manifest or a file could not be read or parsed.

## Multitracks

Use the same package for a local catalog or an export folder.

```bash
uv run --isolated --locked --package musetric-data musetric-data noise-marks <folder>
uv run --isolated --locked --package musetric-data musetric-data select <folder> --role lead
uv run --isolated --locked --package musetric-data musetric-data select <folder> --role lead --role instrumental --require-all
uv run --isolated --locked --package musetric-data musetric-data check-multitracks <folder>
```

`noise-marks` reads only the manifest and the four catalog tables. It
verifies the table hashes and references, then returns the noise annotations
in `marks`, with the corresponding audio paths, sample rates and roles.
The audio can be absent. The command does not verify the audio bytes.

`select` checks the same metadata and returns the matching tracks grouped
by recording. Repeat `--recording ID` to restrict the list. Repeat `--role`
to include multiple roles. With `--require-all` each recording must have
every requested role. All matches are retained when a recording has more
than one track of a given role. These filters describe file availability.
Apply training and publication restrictions separately.

`check-multitracks` expects a separate export folder containing only
the manifest and the files it lists. Keep repository files, the dataset
card and review notes outside this folder. The command checks the table
relationships, the allowed audio paths, all file hashes and the sample
rate and length in each FLAC header. It reports counts by role and
annotation kind. Both commands exit with code 2 on invalid input.
They cannot determine what a recording contains or who can distribute it.

Each table is a UTF-8 JSON Lines file under `metadata/`. IDs are unique
within a table. Use lowercase letters and digits, with hyphens or
underscores allowed after the first character.

| Table | Fields |
| --- | --- |
| `sources.jsonl` | `id`, `url`, `license`, `title`, `credit` |
| `recordings.jsonl` | `id`, `title`, `sample_rate`, `samples` per channel |
| `tracks.jsonl` | `id`, `recording`, `sources` (list of source IDs), `role`, `path`, `sha256` |
| `annotations.jsonl` | `id`, `track`, `sha256`, `kind`, `label`, `method`, `scope`, `start_sample`, `end_sample` |

Each track uses `audio/<role>/<recording>/<id>.flac`. The roles are
`lead`, `double_harmony`, `backing`, `instrumental`, `fx` and `voices`.
Use `voices` for a combined vocal track without an isolated lead. An annotation
refers to one track and its exact file hash. For `scope=interval`, count
sample frames from zero and exclude the end. For `scope=track`, set both
bounds to null. A track observation gives no precise event boundaries.

Noise is annotated with `kind=noise`. Keep effects, bleed and breathing
separate. Missing annotations leave the sound unassessed. Test selection
requires a separate check for overlap with training data. Keep extracted
noise and subtraction residuals in local working storage. Never export
them as audio, including under the effects role. Extraction tools belong
in Lab and model weights have their own release.
