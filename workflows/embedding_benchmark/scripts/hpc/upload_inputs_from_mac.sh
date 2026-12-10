#!/bin/bash
# Run on your Mac from anywhere. Copies the closeby_layer_clusters data and the
# PyPI CLUEstering 2.14.0 source archive into your hgcal_shared checkout on CX3
# (git-ignored CLUEEEE/ and local/) over one SSH login (one password prompt).
# Verifies every copied file by SHA-256. Submits no jobs.
set -euo pipefail

if (( $# != 1 )); then
    echo 'Usage: bash upload_inputs_from_mac.sh USER@login.cx3.hpc.imperial.ac.uk' >&2
    exit 2
fi

destination="$1"
local_data="${HGCAL_LOCAL_DATA:-$HOME/code/hgcal/CLUEEEE/closeby_layer_clusters}"
remote_repository="${HGCAL_REMOTE_REPOSITORY:-hgcal_shared}"
remote_data="$remote_repository/CLUEEEE/closeby_layer_clusters"
remote_clue="$remote_repository/local/builds/cluestering-2.14.0"
clue_archive="cluestering-2.14.0.tar.gz"

[[ -d "$local_data" ]] || { echo "Missing local data: $local_data" >&2; exit 1; }
count=$(find "$local_data" -name '*.jsonl.gz' | wc -l | tr -d ' ')
[[ "$count" == 100 ]] || { echo "Expected 100 .jsonl.gz files, found $count" >&2; exit 1; }

workdir="$(mktemp -d)"
control="$workdir/control"
ssh_options=(-o ControlMaster=auto -o "ControlPath=$control" -o ControlPersist=20m)
trap 'ssh -o "ControlPath=$control" -O exit "$destination" 2>/dev/null || true; rm -rf "$workdir"' EXIT

echo "Downloading $clue_archive from PyPI and checking its published SHA-256"
curl -fsSL https://pypi.org/pypi/CLUEstering/2.14.0/json -o "$workdir/release.json"
read -r clue_url clue_sha256 < <(python3 - "$workdir/release.json" <<'PY'
import json
import sys

release = json.load(open(sys.argv[1]))
(sdist,) = [f for f in release["urls"] if f["packagetype"] == "sdist"]
print(sdist["url"], sdist["digests"]["sha256"])
PY
)
curl -fsSL "$clue_url" -o "$workdir/$clue_archive"
echo "$clue_sha256  $clue_archive" > "$workdir/CLUE_SHA256SUMS"
(cd "$workdir" && shasum -a 256 -c CLUE_SHA256SUMS)

(cd "$local_data" && find . -name '*.jsonl.gz' -print0 | sort -z | xargs -0 shasum -a 256) \
    > "$workdir/DATA_SHA256SUMS"

echo "Connecting to $destination (one password prompt)"
ssh "${ssh_options[@]}" "$destination" \
    "test -d '$remote_repository/.git' || { echo 'No git checkout at ~/$remote_repository on CX3' >&2; exit 1; }; mkdir -p '$remote_data' '$remote_clue'"
rsync -a --progress -e "ssh ${ssh_options[*]}" \
    --include='*/' --include='*.jsonl.gz' --exclude='*' \
    "$local_data/" "$destination:$remote_data/"
rsync -a -e "ssh ${ssh_options[*]}" "$workdir/DATA_SHA256SUMS" "$destination:$remote_data/"
rsync -a -e "ssh ${ssh_options[*]}" "$workdir/$clue_archive" "$workdir/CLUE_SHA256SUMS" \
    "$destination:$remote_clue/"
ssh "${ssh_options[@]}" "$destination" \
    "cd '$remote_data' && sha256sum --quiet -c DATA_SHA256SUMS && echo 'Data verified: 100 files' && cd ~/'$remote_clue' && sha256sum -c CLUE_SHA256SUMS"

printf '\nUploaded to ~/%s and ~/%s on CX3. No jobs were submitted.\n' "$remote_data" "$remote_clue"
printf 'These are git-ignored: `git clean -x` in the checkout would delete them.\n'
