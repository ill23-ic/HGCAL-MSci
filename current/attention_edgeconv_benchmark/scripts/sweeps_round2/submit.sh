#!/bin/bash
set -euo pipefail
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/../sweeps/submit.sh" --round2 "$@"
