from __future__ import annotations

import json

from musetric_toolkit.stem_training.manifest import CATALOG

KINDS = CATALOG / "kinds.json"


def kinds(measured: bool = False) -> dict:
    table = json.loads(KINDS.read_text(encoding="utf-8"))
    return (
        table
        if measured
        else {
            name: [item for item in items if "out" not in item]
            for name, items in table.items()
        }
    )
