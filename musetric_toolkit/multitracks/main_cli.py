import argparse
import sys

from musetric_toolkit.multitracks import noise, render, stems


def main_cli() -> None:
    commands = {"listening": render.main, "stem": stems.main, "noise": noise.main_cli}
    parser = argparse.ArgumentParser(description="Replay Musetric Multitracks.")
    parser.add_argument("command", choices=commands)
    args = parser.parse_args(sys.argv[1:2])
    commands[args.command](sys.argv[2:])


if __name__ == "__main__":
    main_cli()
