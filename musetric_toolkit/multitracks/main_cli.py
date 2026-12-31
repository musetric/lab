import argparse
import sys

from musetric_toolkit.multitracks import (
    leakage,
    noise,
    processed,
    project,
    project_cuts,
    project_outside,
    project_pauses,
    raw,
    render,
    stems,
    trial,
)


def main_cli() -> None:
    commands = {
        "listening": render.main,
        "stem": stems.main,
        "noise": noise.main_cli,
        "leakage": leakage.main_cli,
        "trial": trial.main_cli,
        "raw": raw.main_cli,
        "processed": processed.main_cli,
        "project": project.main_cli,
        "cuts": project_cuts.main_cli,
        "pauses": project_pauses.main_cli,
        "outside": project_outside.main_cli,
    }
    parser = argparse.ArgumentParser(description="Replay Musetric Multitracks.")
    parser.add_argument("command", choices=commands)
    args = parser.parse_args(sys.argv[1:2])
    commands[args.command](sys.argv[2:])


if __name__ == "__main__":
    main_cli()
