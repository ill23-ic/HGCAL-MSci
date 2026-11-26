#!/bin/bash
# Login-node preflight only: no dataset payloads, training or PBS submissions.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
source ./setup_cx3.sh
load_benchmark_environment check
set -u
source_run="${HGCAL_STUDY_SOURCE:-$PWD/results/3048859.pbs-8/full-20261121T235345Z-840060f5}"
printf 'STUDY_WORKDIR=%s\n' "$PWD"
printf 'QSUB=%s\n' "$(command -v qsub || true)"
"$benchmark_python" -u transformer_study.py inspect --source-run "$source_run"
