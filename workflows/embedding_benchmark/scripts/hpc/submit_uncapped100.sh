#!/bin/bash
# Submit one job: memory/runtime pilot followed by a fresh 100-epoch paired run.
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
dry_run=false
export HGCAL_UNCAPPED_PILOT_ONLY=0
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=true ;;
        --pilot-only) export HGCAL_UNCAPPED_PILOT_ONLY=1 ;;
        *) echo "Usage: bash submit_uncapped100.sh [--dry-run] [--pilot-only]" >&2; exit 2 ;;
    esac
    shift
done
export HGCAL_MODULE="${HGCAL_MODULE:-PyTorch/2.1.2-foss-2023a-CUDA-12.1.1}"
pbs_vars=HGCAL_MODULE,HGCAL_UNCAPPED_PILOT_ONLY
for variable in HGCAL_PYTHON HGCAL_DATA_DIR; do
    if [[ -n "${!variable:-}" ]]; then
        export "$variable"
        pbs_vars+=",$variable"
    fi
done
name=hgu100
default_walltime=24:00:00
if [[ "$HGCAL_UNCAPPED_PILOT_ONLY" == 1 ]]; then
    name=hgu100pilot
    default_walltime=00:30:00
fi
walltime="${HGCAL_UNCAPPED_WALLTIME:-$default_walltime}"
qsub="${HGCAL_QSUB:-/opt/pbs/bin/qsub}"
if "$dry_run"; then
    printf 'Job: %s | walltime: %s | pilot-only: %s\n' "$name" "$walltime" "$HGCAL_UNCAPPED_PILOT_ONLY"
    printf 'Pilot: uncapped train/val, microbatches 8/4/2/1, effective batch 8, FP32, 20%% device-memory headroom\n'
    if [[ "$HGCAL_UNCAPPED_PILOT_ONLY" == 0 ]]; then
        printf 'Training: 100 epochs, cap 0, blocks 3, D=3, k=24, temperature 0.1, dropout 0.1, LR 0.0003, seed 42\n'
    fi
    printf 'PBS: %s -N %s -l walltime=%s -v %s %s/run_uncapped100.pbs\n' "$qsub" "$name" "$walltime" "$pbs_vars" "$pbs_directory"
    exit 0
fi
command -v "$qsub" >/dev/null || { echo "Cannot find qsub at $qsub" >&2; exit 1; }
mkdir -p results
submission_dir="$(mktemp -d "$PWD/results/uncapped100-XXXXXX")"
printf 'job_name\tpbs_job_id\tpilot_only\twalltime\n' > "$submission_dir/jobs.tsv"
if job_id=$("$qsub" -N "$name" -l "walltime=$walltime" -v "$pbs_vars" "$pbs_directory/run_uncapped100.pbs"); then
    printf '%s\t%s\t%s\t%s\n' "$name" "$job_id" "$HGCAL_UNCAPPED_PILOT_ONLY" "$walltime" >> "$submission_dir/jobs.tsv"
    printf '%s\nReceipt: %s/jobs.tsv\n' "$job_id" "$submission_dir"
else
    printf '%s\tFAILED\t%s\t%s\n' "$name" "$HGCAL_UNCAPPED_PILOT_ONLY" "$walltime" >> "$submission_dir/jobs.tsv"
    echo "Submission failed; receipt: $submission_dir/jobs.tsv" >&2
    exit 1
fi
