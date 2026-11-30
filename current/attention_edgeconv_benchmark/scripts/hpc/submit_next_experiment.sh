#!/bin/bash
# Dry run by default. One explicit job per invocation; no automatic sweep.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$script_dir/../../run.py" ]]; then
    cd -- "$script_dir/../.."
    pbs_directory=scripts/hpc
else
    # Isolated launcher tests use a temporary directory with a mocked qsub.
    cd -- "$script_dir"
    pbs_directory=.
fi
if (( $# < 1 || $# > 2 )); then
    echo 'Usage: bash submit_next_experiment.sh ABSOLUTE_JOB.json [--submit]' >&2; exit 2
fi
[[ -f "$1" && "$1" == /* && "$1" != *','* ]] || { echo 'Use an existing absolute JSON path without commas' >&2; exit 2; }
export HGCAL_JOB_FILE="$1"
if (( $# == 1 )); then
    cat "$HGCAL_JOB_FILE"
    printf 'DRY RUN: qsub -v HGCAL_JOB_FILE,HGCAL_PYTHON %s/run_next_experiment.pbs\n' "$pbs_directory"
    exit 0
fi
[[ "$2" == --submit ]] || { echo 'Expected --submit' >&2; exit 2; }
export HGCAL_PYTHON="${HGCAL_PYTHON:-/rds/general/user/ill23/home/HGCAL/HGCAL-MSci/local/venv/bin/python}"
variables=HGCAL_JOB_FILE,HGCAL_PYTHON
if [[ -n "${HGCAL_MODULE:-}" ]]; then export HGCAL_MODULE; variables+=,HGCAL_MODULE; fi
# Reserve before qsub so repeat clicks cannot submit the same spec twice.
mkdir "${HGCAL_JOB_FILE}.submitted" || { echo 'Already reserved; inspect its submission record' >&2; exit 1; }
qsub="${HGCAL_QSUB:-/opt/pbs/bin/qsub}"
if job_id=$("$qsub" -v "$variables" "$pbs_directory/run_next_experiment.pbs"); then
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$job_id" "$HGCAL_JOB_FILE" > "${HGCAL_JOB_FILE}.submitted/receipt.tsv"
    printf 'Submitted %s\n' "$job_id"
else
    echo 'Submission failed; reservation retained. Inspect before retrying.' >&2; exit 1
fi
