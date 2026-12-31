# Musetric Lab

The lab of [Musetric](https://github.com/musetric/musetric) develops dataset
tools, reference implementations in torch, model training and ONNX export.
Defects and ideas go to [musetric/musetric](https://github.com/musetric/musetric/issues);
the lab has no issues of its own.

## Dataset tools

The [data package](musetric_toolkit/data/readme.md) checks a local dataset
without installing the model stack. Both packages share the workspace lock.

## A separation network of our own

[musetric/musetric#2485](https://github.com/musetric/musetric/issues/2485) says
why Musetric wants a network of its own, which stems it splits a song into and
where the work stands. The tools:

| Step | Tools |
| --- | --- |
| Make every cleaned voice again from the public [dataset](https://huggingface.co/datasets/musetric/multitracks-dev), and turn the dataset into a training project | [multitracks](musetric_toolkit/multitracks/readme.md) |
| Take out noise, hum and the sound of headphones | [denoise_audio](musetric_toolkit/denoise_audio/readme.md) |
| Find, read and compare source recordings | [stem_sources](musetric_toolkit/stem_sources/readme.md) |
| Let a person listen and mark | [stem_review](musetric_toolkit/stem_review/readme.md) |
| Train the noise network and the large one from random weights, and test them | [stem_training](musetric_toolkit/stem_training/readme.md) |

## Model installation

- An NVIDIA GPU on Linux or Windows on x86_64; torch is the CUDA 13.2 build of
  the PyTorch index.
- `onnxruntime-gpu` is a CUDA 13.0 build and needs CUDA 13 and cuDNN 9
  ([requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements)).
- The `export` group holds the ONNX export tools; Whisper's converter has its
  own environment in [scripts/onnx/whisper](scripts/onnx/whisper/readme.md).
- The commands are installed from this clone, editable, so that the scripts of
  Musetric that call them, such as `measure:parity`, run the clone's code:

```bash
uv tool install --editable "."
```

## Development

`scripts/check.py` runs every check CI runs. Besides uv it needs
editorconfig-checker on `PATH` and `npm ci` on the Node of `.node-version`:

```bash
npm ci
uv run --only-group check python scripts/check.py
```

## Commands

A command's `--help` lists its flags; every command takes `--models-path`, the
directory of the downloaded models, and `--log-level`.

`musetric-separate` splits audio into lead, backing vocals and instrumental:

```bash
musetric-separate --source-path song.wav --lead-path lead.flac \
  --backing-path backing.flac --instrumental-path instrumental.flac --sample-rate 48000
```

Each call loads the model, and decodes and writes the stems on the CPU while the
GPU waits, so a batch of tracks runs as a few calls at once, as many as the GPU
memory holds.

`musetric-transcribe` writes the lyrics of the lead vocal as the app does, with
Whisper in torch (`--backing-path` adds the backing vocals at half level),
`musetric-rhythm` the
BPM, beats and downbeats of Beat This!, `musetric-key` the key of S-KEY and
`musetric-chords` the timed chords of ChordMini, each as JSON:

```bash
musetric-transcribe --audio-path lead.flac --result-path transcription.json
musetric-rhythm --audio-path instrumental.flac --result-path rhythm.json
musetric-key --audio-path instrumental.flac --result-path key.json
musetric-chords --audio-path instrumental.flac --result-path chords.json
```

`musetric-pitch` writes the reference pitch track of Musetric's pitch bench,
`time_s,f0_hz,confidence,trusted` per frame, from RMVPE, CREPE, SwiftF0 and
FCPE combined. Two benches measure rather than process: `musetric-pitch-zoo`
checks that reference ([pitch_zoo](musetric_toolkit/pitch_zoo/readme.md)) and
`musetric-rhythm-bench` the beats the metronome would click ([rhythm_bench](musetric_toolkit/rhythm_bench/readme.md)).

```bash
musetric-pitch --audio-path lead.flac --result-path f0.csv
```

`musetric-parity` writes the reference side of a case of Musetric's
`measure:parity`, the step with the original model in torch, our ONNX export
on the CPU and the author's inference: every stage boundary a raw little-endian
`<boundary>.<source>.bin`, listed with dtype and shape in `manifest.json`:

```bash
musetric-parity --step vocals --audio-path song.wav --onnx model.onnx --case-path case
```

`--step lines` runs the whole transcription on the lead and on `--backing-path`,
and writes the voice it heard and the words and line breaks it wrote.

## License

The lab is [MIT licensed](https://github.com/musetric/musetric/blob/main/license.md).
Third-party notices are listed in [thirdPartyNotices.md](thirdPartyNotices.md).
