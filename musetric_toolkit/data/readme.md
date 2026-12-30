# Musetric Data

Check the files listed in a local dataset without downloading anything.
From the lab root, point the command at a dataset checkout. An isolated
environment leaves the model environment untouched.

```bash
uv run --isolated --locked --package musetric-data musetric-data status <folder>
uv run --isolated --locked --package musetric-data musetric-data verify <folder>
```

The dataset root contains a UTF-8 `checksums.sha256`. Each line gives the
SHA-256 of the actual file, two spaces and a relative path with forward
slashes. Omit the manifest itself. Only listed files are inspected.

- `status` reports files present on disk without hashing them. A Git LFS
  pointer with the expected object ID counts as a pointer.
- `verify` reads each available file and checks its SHA-256. A pointer
  alone cannot verify the content.

Standard output is JSON with counts by state and issues by path. Exit code
1 means a missing file, a mismatch or a pointer during verification.
Exit code 2 means the manifest or a file could not be read or parsed.
