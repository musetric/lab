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

- `songs.json` is an array of objects with `song`, `singer`, `heard` and
  `stems`. Each ID is a string. In `heard`, list the contributors as
  `voices` and `band`.
- Each entry of `stems` has a relative `file` and its lowercase `sha256`.
  Use synchronized mono or stereo audio at 44100 Hz, up to seven minutes.
  Optional `sounds` gives active seconds for sampling by vocal role.
- The roles are `dry_lead`, `fx`, `double_harmony`, `backing` and
  `instrumental`. Use `voices` when only the aggregate vocals are known.
- `authors.json` lists contributors by `author`, optional aliases in
  `also` and review `state`. The registry rejects unknown contributors
  and prevents training on material marked `held` or `forbids`.
- `second_guard.json` lists reserved file digests as objects with
  `sha256`. The `recordings` array in `outlook.json` identifies test
  recordings with an `only` field. Verify the rights and test split
  before preparing the manifests.
- Set `MUSETRIC_STEM_AUDIO` when audio lives outside the manifest
  directory. Run verification before training, including on a changed
  corpus. It checks song stems, credits and test reservations. Augmentation
  recipes can require additional manifests.
- For `train-loudness`, register the contributors named in `person` and
  `people` for both clean and noise inputs. Aliases of a test contributor
  cannot enter the learning split. An alternate song list keeps the
  original credits and reservations for each matching song ID.
- Keep the run plan, inputs and decoded cache together. Reusing a run
  directory resumes its saved plan. Create a file named `STOP` there to
  stop after the current step.
