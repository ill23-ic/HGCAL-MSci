#!/bin/bash
# Run on your Mac from anywhere. Copies the closeby_layer_clusters data and the
# PyPI CLUEstering 2.14.0 source archive to CX3 over one SSH login (one password
# prompt). Verifies every copied file by SHA-256. Submits no jobs.
set -euo pipefail

if (( $# != 1 )); then
    echo 'Usage: bash upload_inputs_from_mac.sh USER@login.cx3.hpc.imperial.ac.uk' >&2
    exit 2
fi

destination="$1"
local_data="${HGCAL_LOCAL_DATA:-$HOME/code/hgcal/CLUEEEE/closeby_layer_clusters}"
remote_data="HGCAL/CLUEEEE/closeby_layer_clusters"
remote_clue="HGCAL/builds/cluestering-2.14.0"
clue_archive="cluestering-2.14.0.tar.gz"

[[ -d "$local_data" ]] || { echo "Missing local data: $local_data" >&2; exit 1; }
count=$(find "$local_data" -name '*.jsonl.gz' | wc -l | tr -d ' ')
[[ "$count" == 100 ]] || { echo "Expected 100 .jsonl.gz files, found $count" >&2; exit 1; }

workdir="$(mktemp -d)"
control="$workdir/control"
ssh_options=(-o ControlMaster=auto -o "ControlPath=$control" -o ControlPersist=20m)
trap 'ssh -o "ControlPath=$control" -O exit "$destination" 2>/dev/null || true; rm -rf "$workdir"' EXIT

echo "Downloading $clue_archive from PyPI and checking its published SHA-256"
python3 - "$workdir" "$clue_archive" <<'PY'
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

directory, name = Path(sys.argv[1]), sys.argv[2]
release = json.load(urllib.request.urlopen("https://pypi.org/pypi/CLUEstering/2.14.0/json"))
(sdist,) = [f for f in release["urls"] if f["packagetype"] == "sdist"]
payload = urllib.request.urlopen(sdist["url"]).read()
digest = hashlib.sha256(payload).hexdigest()
if digest != sdist["digests"]["sha256"]:
    raise SystemExit(f"CLUEstering archive digest mismatch: {digest}")
(directory / name).write_bytes(payload)
(directory / "CLUE_SHA256SUMS").write_text(f"{digest}  {name}\n")
print("CLUEstering source", digest)
PY

(cd "$local_data" && find . -name '*.jsonl.gz' -print0 | sort -z | xargs -0 shasum -a 256) \
    > "$workdir/DATA_SHA256SUMS"

echo "Connecting to $destination (one password prompt)"
ssh "${ssh_options[@]}" "$destination" "mkdir -p '$remote_data' '$remote_clue'"
rsync -a --progress -e "ssh ${ssh_options[*]}" \
    --include='*/' --include='*.jsonl.gz' --exclude='*' \
    "$local_data/" "$destination:$remote_data/"
rsync -a -e "ssh ${ssh_options[*]}" "$workdir/DATA_SHA256SUMS" "$destination:$remote_data/"
rsync -a -e "ssh ${ssh_options[*]}" "$workdir/$clue_archive" "$workdir/CLUE_SHA256SUMS" \
    "$destination:$remote_clue/"
ssh "${ssh_options[@]}" "$destination" \
    "cd '$remote_data' && sha256sum --quiet -c DATA_SHA256SUMS && echo 'Data verified: 100 files' && cd ~/'$remote_clue' && sha256sum -c CLUE_SHA256SUMS"

printf '\nUploaded to ~/%s and ~/%s on CX3. No jobs were submitted.\n' "$remote_data" "$remote_clue"
