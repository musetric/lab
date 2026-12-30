from __future__ import annotations

import site
from urllib.parse import quote


def files_of(sources: dict) -> list[dict]:
    return [
        {
            "key": file["file_name"],
            "url": f"https://ccmixter.org/content/{upload['user']}/{quote(file['file_name'])}",
            "path": file["path"],
            "size": file.get("served", file)["size"],
            "sha1": file["sha1_base32"],
            "sha256": file["sha256"],
        }
        for upload in sources["uploads"]
        for file in upload["files"]
    ]


if __name__ == "__main__":
    site.run(
        files_of,
        (
            "Download the ccMixter files of a round's sources.json, "
            "the files of its uploads, each from its own address "
            "under /content/. The site's robots.txt closes its API, "
            "its search and its tags to programs, so nothing is "
            "looked up there: the size and the SHA-1 are those that "
            "ccMixter published when sources.json was written. A "
            "file with the field served is one that the site gives "
            "longer than it publishes; its size as served counts."
        ),
    )
