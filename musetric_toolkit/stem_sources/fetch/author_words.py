# ruff: noqa: PLR2004
from __future__ import annotations

import argparse
import html
import json
import re
import urllib.error
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from musetric_toolkit.stem_sources.fetch import gate
from musetric_toolkit.stem_sources.output import emit

ABOUT = re.compile(
    (
        "(?:^|[/_-])(?:legal|terms|licen[cs]\\w*|copyright|impri"
        "nt|impressum|about\\w*|faq|polic\\w+|usage|contact|ai|cr"
        "eative-?commons|press|bio)(?:[/_.-]|$)"
    ),
    re.I,
)
OTHER_KINDS = re.compile(
    (
        "\\.(?:css|js|png|jpe?g|gif|svg|ico|xml|json|pdf|mp3|fla"
        "c|wav|ogg|m4a|zip|exe|dmg)(?:$|\\?)|wp-json|/feed"
    ),
    re.I,
)
WORDS = re.compile(
    "(?<![A-Za-z])(?:(?:A\\.?I\\.?|KI|LLMs?)(?![A-Za-z])|(?i:"
    "artificial intelligence|k(?:\u00fc|ue)nstliche "
    "intelligenz|machine[- "
    "]learning|(?:to|be|been|for|not|or) "
    "train(?:ed|ing)?|training (?:data|set|an?y? |of "
    ")|generative|scrap(?:e[rd]?|ing)(?![a-z])|chat "
    "?gpt|openai|suno|data[- ]mining))"
)
LICENCES = re.compile("creativecommons\\.org/(?:licenses|publicdomain)/[a-z-]+/[\\d.]+")


def plain(page: str) -> str:
    text = html.unescape(
        re.sub("<[^>]+>", " ", re.sub("(?s)<(script|style).*?</\\1>", " ", page))
    )
    return " ".join(word for word in text.split() if len(word) <= 200)


def words_of(text: str) -> list[str]:
    said, end = ([], 0)
    for found in WORDS.finditer(text):
        if found.start() >= end:
            end = found.end() + 200
            said.append(text[max(0, found.start() - 150) : end])
    return said


def pages_to_read(at: str, page: str, most: int) -> list[str]:

    def home(url: str) -> str:
        return urlsplit(url).netloc.lower().removeprefix("www.")

    links = {
        urljoin(at, html.unescape(link)).split("#")[0]
        for link in re.findall("href=[\\\"']([^\\\"']+)", page)
    }
    return [
        link
        for link in sorted(links, key=lambda link: (len(link), link))
        if home(link) == home(at)
        and link != at
        and ABOUT.search(urlsplit(link).path)
        and (not OTHER_KINDS.search(link))
    ][:most]


def read(url: str, folder: Path) -> tuple[str, str]:
    with gate.ask(url, timeout=40) as answer:
        at, body = (answer.geturl(), answer.read(2000000))
    parts = urlsplit(at)
    folder = folder / (parts.hostname or "none")
    folder.mkdir(parents=True, exist_ok=True)
    name = re.sub("[^A-Za-z0-9._-]+", "_", parts.path.strip("/") or "home")[:100]
    (folder / f"{name}.{date.today().isoformat()}.html").write_bytes(body)
    return (at, body.decode("utf-8", "replace"))


def look(site: str, folder: Path, most: int) -> dict:
    found = {"site": site, "read_on": date.today().isoformat(), "pages": []}
    ahead = [site]
    while ahead:
        url = ahead.pop(0)
        try:
            at, page = read(url, folder)
        except gate.Closed as refusal:
            found["pages"].append({"page": url, "closed": str(refusal)})
            continue
        except (urllib.error.URLError, OSError) as error:
            found["pages"].append({"page": url, "failed": str(error)[:200]})
            continue
        text = plain(page)
        found["pages"].append(
            {
                "page": at,
                "letters": len(text),
                "licences": sorted(set(LICENCES.findall(page))),
                "words": words_of(text),
            }
        )
        if url == site:
            ahead += pages_to_read(at, page, most)
    return found


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Read what authors say on their own sites about "
            "training, AI and data mining, before anything of "
            "theirs is learned from. Each site is asked through the "
            "gate, so its host needs a line in sites.json, and its "
            "robots.txt decides first. The program reads the given "
            "page and the pages it links to on the same host that "
            "look like terms, a licence, an imprint or a page about "
            "the author, keeps a copy of each, and writes down "
            "every place with a word on the subject. It decides "
            "nothing: the places are to be read, and none found "
            "means nothing found on these pages."
        )
    )
    parser.add_argument("site", nargs="+", help="the page to begin with")
    parser.add_argument(
        "--copies",
        type=Path,
        required=True,
        help=(
            "the folder for the copies of the pages, and for "
            "sites.jsonl with what was found"
        ),
    )
    parser.add_argument(
        "--most",
        type=int,
        default=6,
        help="how many further pages of a site are read at most",
    )
    arguments = parser.parse_args()
    arguments.copies.mkdir(parents=True, exist_ok=True)
    for site in arguments.site:
        found = look(site, arguments.copies, arguments.most)
        with (arguments.copies / "sites.jsonl").open(
            "a", encoding="utf-8", newline="\n"
        ) as out:
            out.write(json.dumps(found, ensure_ascii=False) + "\n")
        emit(site, flush=True)
        for page in found["pages"]:
            emit(
                "  ",
                page["page"],
                page.get("closed")
                or page.get("failed")
                or f"{page['letters']} letters, {', '.join(page['licences']) or 'no licence named'}",  # noqa: E501
                flush=True,
            )
            for said in page.get("words", []):
                emit("      ...", said, flush=True)


if __name__ == "__main__":
    main()
