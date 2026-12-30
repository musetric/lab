from __future__ import annotations

from musetric_toolkit.stem_sources.fetch import records


def files_of(listing: dict) -> dict[str, records.Published]:
    published = {}
    for file in listing["entries"]:
        algorithm, _, digest = file["checksum"].partition(":")
        if algorithm != "md5":
            raise SystemExit(
                f"{file['links']['self']} has a {algorithm} checksum, not md5"
            )
        published[file["key"]] = records.Published(
            file["size"], digest, file["links"]["content"]
        )
    return published


if __name__ == "__main__":
    records.run(
        records.Site("Zenodo", "https://zenodo.org/api/", files_of, "/files"),
        (
            "Download the files of the Zenodo records listed in a "
            "round's sources.json, as the list of files of each "
            "record publishes them, the only part of Zenodo's API "
            "that its robots.txt leaves open to programs."
        ),
    )
