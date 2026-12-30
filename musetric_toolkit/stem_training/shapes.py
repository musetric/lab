from __future__ import annotations

from musetric_toolkit.stem_training.song_roformer import (
    SongRoformer,
    SongRoformerConfig,
)
from musetric_toolkit.stem_training.song_unet import (
    SongNetwork,
    SongUNet,
    SongUNetConfig,
)

SHAPES = {
    "unet": (SongUNet, SongUNetConfig),
    "roformer": (SongRoformer, SongRoformerConfig),
}


def built(fields: dict) -> SongNetwork:
    fields = dict(fields)
    network, config = SHAPES[fields.pop("kind", "unet")]
    return network(config(**fields))


def kind_of(network: SongNetwork) -> str:
    return next((kind for kind, (shape, _) in SHAPES.items() if type(network) is shape))
