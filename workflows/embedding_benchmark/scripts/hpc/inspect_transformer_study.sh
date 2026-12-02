#!/bin/bash
# Login-node preflight only: no dataset payloads, training or PBS submissions.
set -eo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$script_dir/../../run.py" ]]; then
    cd -- "$script_dir/../.."
    pbs_directory=scripts/hpc
else
    # Isolated launcher tests use a temporary directory with a mocked qsub.
    cd -- "$script_dir"
    pbs_directory=.
fi
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
source ./scripts/hpc/setup_cx3.sh
load_benchmark_environment check
set -u
source_run="${HGCAL_STUDY_SOURCE:-$PWD/results/3048859.pbs-8/full-20261121T235345Z-840060f5}"
printf 'STUDY_WORKDIR=%s\n' "$PWD"
printf 'QSUB=%s\n' "$(command -v qsub || true)"
"$benchmark_python" -u run.py study inspect --source-run "$source_run"
