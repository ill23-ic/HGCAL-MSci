"""Durable result files shared by training and evaluation."""

import csv
import gzip
import hashlib
import json
import os
from contextlib import contextmanager


@contextmanager
def atomic_path(path):
    temporary = path.with_name(path.name + ".tmp")
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value, *, compressed=False):
    with atomic_path(path) as temporary:
        if compressed:
            with temporary.open("wb") as raw:
                with gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as stream:
                    stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False).encode())
        else:
            temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_manifest(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with atomic_path(path) as temporary:
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
