from __future__ import annotations

import os

from musetric_toolkit.stem_sources.clean.beside import BELOW_NORMAL_CLASS, give_way

ASKED_COMMIT_GB = 12.0


def beside_others() -> None:
    if os.name == "nt":
        give_way(BELOW_NORMAL_CLASS, ASKED_COMMIT_GB)
