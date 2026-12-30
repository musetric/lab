import sys
from typing import TextIO


def emit(
    *values: object,
    sep: str = " ",
    end: str = "\n",
    file: TextIO | None = None,
    flush: bool = False,
) -> None:
    out = file if file is not None else sys.stdout
    out.write(sep.join(map(str, values)) + end)
    if flush:
        out.flush()
