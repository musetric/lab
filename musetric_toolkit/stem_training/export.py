from __future__ import annotations

import argparse
import copy
import json
import math
import tempfile
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
import torch

from musetric_toolkit.stem_training.examples import LONGEST
from musetric_toolkit.stem_training.manifest import say
from musetric_toolkit.stem_training.phone_form import (
    SongForm,
    WindowForm,
    calming,
    loudest_cells,
)
from musetric_toolkit.stem_training.separate import load_model
from musetric_toolkit.stem_training.song_unet import (
    RATE,
    SAMPLES_PER_TOKEN,
    STEMS,
    SongUNet,
)

if TYPE_CHECKING:
    import onnx

SAME = 1e-5
CLOSE = 0.01
HALF_MOST = 65504
ROW_LIMIT = 65535
BINDING_LIMIT = 120 * 2**20
ROW_KERNELS = {
    "ReduceMean",
    "ReduceSum",
    "ReduceMax",
    "Softmax",
    "LayerNormalization",
    "RMSNormalization",
    "LpNormalization",
}
MATRIX_RANK = 3
STEREO = 2
WINDOW_NAMES = ("stft_repr", "song_tokens", "start")
type Features = dict[str, torch.Tensor]
type Window = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def a_window(network: SongUNet, mixture: torch.Tensor, second: float) -> Features:
    if (
        mixture.shape[:-1] != (STEREO,)
        or mixture.shape[1] > LONGEST
        or not math.isfinite(second)
        or second < 0
    ):
        raise ValueError("Expected stereo audio up to seven minutes and a valid start")
    start, config = round(second * RATE), network.config
    if start + config.window > mixture.shape[1]:
        raise ValueError("Calibration audio does not contain a full window")
    size = mixture.square().mean().sqrt()
    if not torch.isfinite(size) or size <= 0:
        raise ValueError("Expected finite calibration audio with a nonzero RMS")
    mixture = mixture / size
    spectrum = torch.stft(
        mixture[:, start : start + config.window],
        config.fft,
        config.hop,
        window=network.taper,
        return_complex=True,
    )
    rows = torch.view_as_real(spectrum / network.taper.square().sum().sqrt())
    rows = (
        rows.reshape(1, 2, -1, config.frames, 2)
        .transpose(1, 2)
        .reshape(1, config.fft + 2, config.frames, 2)
    )
    return {
        "song_bands": network.song_levels(mixture)[None],
        "stft_repr": rows,
        "start": torch.tensor([start / SAMPLES_PER_TOKEN]),
    }


def calibration(network: SongUNet, places: list[tuple[str, str]]) -> list[Features]:
    windows = []
    for file, second in places:
        with sf.SoundFile(file) as stream:
            if (
                stream.samplerate != RATE
                or stream.channels != STEREO
                or len(stream) > LONGEST
            ):
                raise ValueError(
                    "Use stereo 44100 Hz calibration audio up to seven minutes"
                )
            wave = torch.from_numpy(stream.read(dtype="float32").T)
        windows.append(a_window(network, wave, float(second)))
    if not windows:
        generator = torch.Generator().manual_seed(0)
        for second in (0, 1, 2):
            length = network.config.window + second * RATE
            noise = torch.randn(2, length, generator=generator)
            windows.append(a_window(network, noise, second))
    return windows


def off(found: torch.Tensor, wanted: torch.Tensor) -> float:
    size = wanted.square().mean().sqrt()
    if not torch.isfinite(size) or size <= 0:
        raise ValueError("Cannot compare an empty or nonfinite reference")
    ratio = float((found - wanted).square().mean().sqrt() / size)
    if not math.isfinite(ratio):
        raise ValueError("Nonfinite phone output")
    return ratio


def stems_db(
    found: torch.Tensor, wanted: torch.Tensor, rows: torch.Tensor
) -> dict[str, float | None]:
    result = {}
    first, target, mixture = (
        torch.view_as_complex(x.contiguous()) for x in (found[0], wanted[0], rows[0])
    )
    errors = ((first - target) * mixture).abs().square().sum((1, 2))
    for i, name in enumerate(STEMS[:-1]):
        ratio = float(
            10 * torch.log10((target[i] * mixture).abs().square().sum() / errors[i])
        )
        result[name] = round(ratio, 1) if math.isfinite(ratio) else None
    return result


def written(form: torch.nn.Module, inputs: Features, output: str, path: Path) -> None:
    torch.onnx.export(
        form.eval(),
        tuple(inputs.values()),
        str(path),
        input_names=list(inputs),
        output_names=[output],
        opset_version=20,
        dynamo=True,
        external_data=True,
        verbose=False,
    )


def shapes_of(graph: onnx.GraphProto) -> dict[str, tuple[list[int], int]]:
    values = [*graph.input, *graph.value_info, *graph.output]
    known = {
        v.name: (
            [d.dim_value for d in v.type.tensor_type.shape.dim],
            v.type.tensor_type.elem_type,
        )
        for v in values
    }
    return known | {t.name: (list(t.dims), t.data_type) for t in graph.initializer}


def swaps_on_one_plane(extents: list[int], order: list[int]) -> bool:
    kept = [axis for axis in order if extents[axis] > 1]
    ranks = {axis: at for at, axis in enumerate(sorted(kept))}
    return [ranks[axis] for axis in kept] in ([1, 0], [1, 2, 0], [2, 0, 1])


def layout_traps(
    node: onnx.NodeProto,
    shapes: dict[str, tuple[list[int], int]],
    made_by: dict[str, onnx.NodeProto],
    read_by: dict[str, list[onnx.NodeProto]],
) -> list[str]:
    extents = shapes.get(node.input[0], ([], 0))[0] if node.input else []
    order = next((list(a.ints) for a in node.attribute if a.name == "perm"), [])
    found = []
    if node.op_type in ("Conv", "ConvTranspose"):
        if shapes[node.input[1]][0][2:] == [1, 1]:
            found.append(f"{node.name}: a 1x1 convolution on the shared kernel")
        before = made_by.get(node.input[0])
        while before is not None and before.op_type in ("Pad", "Gelu"):
            before = made_by.get(before.input[0])
        if extents[:1] == [1] and (before is None or before.op_type != "Transpose"):
            found.append(f"{node.name}: single batch convolution without transpose")
    if order and extents and swaps_on_one_plane(extents, order):
        partners = {n.op_type for n in read_by.get(node.output[0], [])} | {
            made_by[node.input[0]].op_type if node.input[0] in made_by else ""
        }
        if not partners & {"Conv", "ConvTranspose"}:
            found.append(
                f"{node.name}: transpose {order} of {extents} uses shared kernel"
            )
    return found


def traps(path: Path) -> list[str]:
    import onnx  # noqa: PLC0415

    graph = onnx.shape_inference.infer_shapes(
        onnx.load(str(path), load_external_data=False)
    ).graph
    shapes, found = shapes_of(graph), []
    made_by = {name: node for node in graph.node for name in node.output}
    read_by: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            read_by.setdefault(name, []).append(node)
    constants = {t.name for t in graph.initializer}
    for node in graph.node:
        extents, kind = shapes.get(node.input[0], ([], 0)) if node.input else ([], 0)
        found.extend(layout_traps(node, shapes, made_by, read_by))
        if node.op_type in ROW_KERNELS and extents:
            rows = int(np.prod(extents[:-1]))
            if rows > ROW_LIMIT:
                found.append(f"{node.name}: {node.op_type} over {rows} rows")
            if node.op_type.startswith("Reduce") and kind == onnx.TensorProto.FLOAT16:
                found.append(
                    f"{node.name}: {node.op_type} in fp16 overflows past {HALF_MOST}"
                )
        if (
            node.op_type == "MatMul"
            and len(extents) > MATRIX_RANK
            and node.input[1] not in constants
        ):
            found.append(
                f"{node.name}: a product of two tensors in {len(extents)} dimensions"
            )
        for name in node.output:
            size, of = shapes.get(name, ([], 0))
            bytes_of = (
                int(np.prod(size)) * (2 if of == onnx.TensorProto.FLOAT16 else 4)
                if size
                else 0
            )
            if bytes_of > BINDING_LIMIT:
                found.append(f"{node.name}: writes {bytes_of / 2**20:.0f} MiB at once")
    return found


def inputs_of(network: SongUNet, given: Features) -> Window:
    return given["stft_repr"], network.song(given["song_bands"]), given["start"]


def references(
    folder: Path, given: Features, inputs: Window, masks: torch.Tensor
) -> None:
    for name, value in (
        ("song.song_bands", given["song_bands"]),
        ("song.song_tokens", inputs[1]),
        ("window.stft_repr", inputs[0]),
        ("window.song_tokens", inputs[1]),
        ("window.start", inputs[2]),
        ("window.masks", masks),
    ):
        value.contiguous().numpy().astype(np.float32).tofile(folder / f"{name}.f32")


@torch.no_grad()
def graphs(network: SongUNet, windows: list[Features], folder: Path) -> None:
    given = windows[0]
    inputs, *others = [inputs_of(network, place) for place in windows]
    masks = network.network(*inputs)[0]
    levels = [loudest_cells(network, *window) for window in (inputs, *others)]
    loudest = [max(sizes) for sizes in zip(*levels, strict=True)]
    by = calming(loudest)
    song, window = SongForm(network), WindowForm(network, by)
    same = {
        "tokens": off(song(given["song_bands"]), inputs[1]),
        "masks": off(window(*inputs), masks),
    }
    half_song, half_window = SongForm(copy.deepcopy(network).half()), window.half()
    found = half_window(*inputs)
    close = {
        "tokens": off(half_song(given["song_bands"]), inputs[1]),
        "masks": off(found, masks),
    }
    close.update(
        {
            f"masks of window {index}": off(
                half_window(*other), network.network(*other)[0]
            )
            for index, other in enumerate(others, start=2)
        }
    )
    report = {
        "loudest cells by level, down and up": [round(size, 1) for size in loudest],
        "divided by": by,
        "the phone form in fp32, off by": same,
        "in fp16, off by": close,
        "stems in fp16, dB": stems_db(found, masks, given["stft_repr"]),
    }
    say(json.dumps(report, allow_nan=False))
    if max(same.values()) > SAME or max(close.values()) >= CLOSE:
        raise ValueError("Phone form differs from the reference network")
    written(
        half_song,
        {"song_bands": given["song_bands"]},
        "song_tokens",
        folder / "song.onnx",
    )
    written(
        half_window,
        dict(zip(WINDOW_NAMES, inputs, strict=True)),
        "masks",
        folder / "window.onnx",
    )
    found_traps = [
        f"{name}: {trap}"
        for name in ("song", "window")
        for trap in traps(folder / f"{name}.onnx")
    ]
    if found_traps:
        raise ValueError("Known mobile GPU limitations:\n" + "\n".join(found_traps))
    references(folder, given, inputs, masks)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export a song U-Net to two fp16 ONNX graphs and six fp32 "
            "reference arrays. The first window supplies the reference data. "
            "Install the export dependency group."
        )
    )
    parser.add_argument("weights", type=Path)
    parser.add_argument("folder", type=Path, help="New output directory")
    parser.add_argument(
        "--calibration",
        nargs=2,
        action="append",
        default=[],
        metavar=("WAV", "SECOND"),
        help=(
            "Stereo 44100 Hz input and start in seconds, repeat for additional checks. "
            "Defaults to three deterministic synthetic noise windows."
        ),
    )
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if find_spec("onnx") is None or find_spec("onnxscript") is None:
        parser.error("Install the export dependency group for ONNX conversion")
    if args.threads < 1 or args.folder.exists():
        parser.error("Use a positive thread count and a new output directory")
    torch.set_num_threads(args.threads)
    network = load_model(args.weights, torch.device("cpu")).float()
    if not isinstance(network, SongUNet):
        parser.error("The mobile exporter supports only the song U-Net")
    args.folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.folder.parent) as scratch:
        folder = Path(scratch) / "graphs"
        folder.mkdir()
        graphs(network, calibration(network, args.calibration), folder)
        folder.rename(args.folder)
    say("Exported both graphs after checking mobile GPU limitations")


if __name__ == "__main__":
    main()
