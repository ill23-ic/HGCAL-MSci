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
resources=(-l walltime=08:00:00)
if [[ -n "${HGCAL_WALLTIME:-}" ]]; then
    [[ "$HGCAL_WALLTIME" =~ ^[0-9]{2,3}:[0-5][0-9]:[0-5][0-9]$ ]] || { echo 'Invalid HGCAL_WALLTIME' >&2; exit 2; }
    resources=(-l "walltime=$HGCAL_WALLTIME")
fi
if [[ -n "${HGCAL_GPU_TYPE:-}" ]]; then
    [[ "$HGCAL_GPU_TYPE" =~ ^(L40S|A100|RTX6000)$ ]] || { echo 'Invalid GPU type' >&2; exit 2; }
    resources+=(-l "select=1:ncpus=4:mem=32gb:ngpus=1:gpu_type=$HGCAL_GPU_TYPE")
fi
if [[ -n "${HGCAL_DEPENDENCY:-}" ]]; then
    [[ "$HGCAL_DEPENDENCY" =~ ^afterok:[0-9]+\.[A-Za-z0-9_.-]+(,afterany:[0-9]+\.[A-Za-z0-9_.-]+)?$ ]] || { echo 'Invalid dependency' >&2; exit 2; }
    resources+=(-W "depend=$HGCAL_DEPENDENCY")
fi
# Reserve before qsub so repeat clicks cannot submit the same spec twice.
mkdir "${HGCAL_JOB_FILE}.submitted" || { echo 'Already reserved; inspect its submission record' >&2; exit 1; }
if command -v sha256sum >/dev/null; then sha256sum "$HGCAL_JOB_FILE" > "${HGCAL_JOB_FILE}.submitted/spec.sha256"; fi
qsub="${HGCAL_QSUB:-/opt/pbs/bin/qsub}"
if job_id=$("$qsub" "${resources[@]}" -v "$variables" "$pbs_directory/run_next_experiment.pbs"); then
    printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$job_id" "$HGCAL_JOB_FILE" > "${HGCAL_JOB_FILE}.submitted/receipt.tsv"
    printf 'Submitted %s\n' "$job_id"
else
    echo 'Submission failed; reservation retained. Inspect before retrying.' >&2; exit 1
fi
