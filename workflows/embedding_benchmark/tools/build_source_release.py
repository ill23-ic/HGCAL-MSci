"""Freeze a small source-only release; never connects to HPC or submits jobs."""

import argparse
import hashlib
import shutil
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from io_utils import sha256, write_json
from shared_package import package_root, package_sources

# Keep the same structured layout in a checkout and a source-only release.
# Explicit suffixes exclude caches, datasets, checkpoints and generated outputs.
FILES = [
    "run.py",
    "README.md",
    "AGENTS.md",
    "requirements-cx3.txt",
    "HISTORICAL_SHA256SUMS",
]
for directory, suffixes in {
    "src": {".py"},
    "tests": {".py"},
    "tools": {".py"},
    "configs": {".json"},
    "scripts": {".sh", ".pbs"},
    "docs": {".md", ".csv"},
}.items():
    FILES.extend(
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / directory).rglob("*"))
        if path.is_file() and not path.is_symlink() and path.suffix in suffixes
    )
FILES = sorted(FILES)


def build(output):
    sources = {name: ROOT / name for name in FILES}
    sources.update(package_sources(package_root()))
    output.mkdir(parents=True, exist_ok=False)
    code = output / "code"
    code.mkdir()
    hashes = {name: sha256(path) for name, path in sources.items()}
    identity = hashlib.sha256(
        "".join(f"{name}:{hashes[name]}\n" for name in sorted(hashes)).encode()
    ).hexdigest()[:12]
    release = f"next-experiments-{datetime.now(timezone.utc):%Y%m%d}-{identity}"
    for name, path in sources.items():
        (code / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, code / name)
        assert sha256(code / name) == hashes[name]
    (code / "SHA256SUMS").write_text(
        "".join(f"{hashes[name]}  {name}\n" for name in sorted(hashes))
    )
    archive = output / f"{release}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(code.rglob("*")):
            if path.is_file():
                tar.add(path, arcname=str(path.relative_to(code)), recursive=False)
    digest = sha256(archive)
    (output / "ARCHIVE_SHA256SUMS").write_text(f"{digest}  {archive.name}\n")
    base = "/rds/general/user/ill23/home/HGCAL/experiment_code"
    remote = f"{base}/{release}"
    helper = output / "upload_next_experiments.sh"
    helper.write_text(f"""#!/bin/bash
# Upload a verified source-only release into a NEW directory; no jobs are run.
set -euo pipefail
cd -- "$(dirname -- "${{BASH_SOURCE[0]}}")"
if (( $# != 1 )); then
    echo 'Usage: bash upload_next_experiments.sh ill23@YOUR_WORKING_LOGIN_HOST' >&2
    exit 2
fi
destination="$1"
[[ "$destination" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_.@-]*$ ]] || {{ echo 'Invalid SSH destination' >&2; exit 2; }}
shasum -a 256 -c ARCHIVE_SHA256SUMS
ssh "$destination" "mkdir -p '{base}' && mkdir '{remote}'"
scp '{archive.name}' "$destination:{remote}/package.tar.gz"
ssh "$destination" "cd '{remote}' && echo '{digest}  package.tar.gz' | sha256sum -c - && tar -xzf package.tar.gz && sha256sum -c SHA256SUMS"
printf '\\nUploaded verified code to:\\n{remote}\\nRead docs/COMPLETE_RUNS.md and docs/RUN_IMPLEMENTATION_AUDIT.md first.\\n'
""")
    helper.chmod(0o755)
    shutil.copy2(code / "docs/COMPLETE_RUNS.md", output / "README.md")
    write_json(
        output / "release.json",
        {
            "release": release,
            "remote_directory": remote,
            "archive": archive.name,
            "archive_sha256": digest,
            "sources": hashes,
            "scope": "source-only snapshot; no upload, submission or HPC verification performed",
        },
    )
    print(f"{archive}\n{helper}\nRemote directory: {remote}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output.resolve())
