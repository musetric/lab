from __future__ import annotations

from urllib.parse import quote

from musetric_toolkit.stem_sources.fetch import records


def fetchable(file: dict) -> bool:
    return "size" in file and (file["source"] == "original" or file["format"] == "Flac")


def files_of(item: dict) -> dict[str, records.Published]:
    identifier = item["metadata"]["identifier"]
    return {
        file["name"]: records.Published(
            int(file["size"]),
            file["md5"],
            f"https://archive.org/download/{identifier}/{quote(file['name'])}",
        )
        for file in item["files"]
        if fetchable(file)
    }


if __name__ == "__main__":
    records.run(
        records.Site("Internet Archive", "https://archive.org/metadata/", files_of),
        (
            "Download the files of the Internet Archive items "
            "listed in a round's sources.json, as the metadata of "
            "each item publishes them: originals, and the FLAC "
            "copies the archive makes of them."
        ),
    )
