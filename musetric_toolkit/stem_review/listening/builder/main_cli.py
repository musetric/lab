import argparse
import contextlib
import shutil
import subprocess
from pathlib import Path

from musetric_toolkit.stem_review.listening.builder.results import RoundBook, export
from musetric_toolkit.stem_review.listening.builder.rounds import build, prepare, verify
from musetric_toolkit.stem_review.listening.builder.templates import TEMPLATES, example
from musetric_toolkit.stem_review.listening.main_cli import (
    ListeningServer,
    Site,
    report,
    stop_on_break,
)


def serve(args: argparse.Namespace) -> None:
    folder = args.folder.resolve()
    meta = verify(folder)
    worker = args.painter or folder / "painter.js"
    if args.product:
        script = Path(__file__).resolve().parents[1] / "build_painter.mjs"
        node = shutil.which("node")
        if not node:
            raise ValueError("Node is required to build the painter")
        subprocess.run(  # noqa: S603
            [node, str(script), str(args.product.resolve()), "--out", str(worker)],
            check=True,
        )
    if any(item["parts"] for item in meta["items"]) and (
        not worker.is_file() or worker.suffix != ".js"
    ):
        raise ValueError(
            "Supply --product with the app checkout or --painter with a worker"
        )
    site = Site("builder", worker.resolve(), {}, args.read_only)
    book = RoundBook(folder, meta)
    with ListeningServer(args.port, folder / "meta.json", folder, book, site) as server:
        server.verbose = args.log_level == "debug"
        stop_on_break()
        report(f"{meta['title']} at {server.url} (revision {book.revision})")
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()


def main_cli() -> None:
    parser = argparse.ArgumentParser(
        description="Compose local annotation hosts from reusable forms."
    )
    parser.add_argument(
        "--log-level", choices=("debug", "info", "warn", "error"), default="info"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser(
        "init",
        help="Write a starter plan with local files or placeholder paths.",
    )
    start.add_argument("template", choices=TEMPLATES)
    start.add_argument("plan", type=Path)
    start.add_argument("inputs", type=Path, nargs="*")
    commands.add_parser(
        "validate", help="Check a plan and its media without writing a round."
    ).add_argument("plan", type=Path)
    compile_round = commands.add_parser(
        "build", help="Prepare a new round in a new folder."
    )
    compile_round.add_argument("plan", type=Path)
    compile_round.add_argument("folder", type=Path)
    compile_round.add_argument(
        "--all", action="store_true", help="Allow an explicitly requested full review."
    )
    run = commands.add_parser(
        "serve", help="Open a prepared round on the loopback interface."
    )
    run.add_argument("folder", type=Path)
    run.add_argument("--port", type=int, default=8765)
    run.add_argument("--read-only", action="store_true")
    group = run.add_mutually_exclusive_group()
    group.add_argument(
        "--product", type=Path, help="Build a painter from this local app checkout."
    )
    group.add_argument(
        "--painter", type=Path, help="Use this compiled painter instead."
    )
    dump = commands.add_parser(
        "export", help="Write one JSON line per item, including unanswered items."
    )
    dump.add_argument("folder", type=Path)
    dump.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "init":
            example(args.template, args.plan, args.inputs)
        elif args.command in ("build", "validate"):
            meta = (
                build(args.plan, args.folder, full=args.all)
                if args.command == "build"
                else prepare(args.plan)
            )
            total = sum(len(item["questions"]) for item in meta["items"])
            report(f"{len(meta['items'])} items, {total} fields")
        elif args.command == "serve":
            serve(args)
        else:
            export(args.folder, args.output)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        RuntimeError,
        subprocess.CalledProcessError,
        OverflowError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main_cli()
