#!/bin/bash
set -euo pipefail

round=1
if [[ "${1:-}" == --round2 ]]; then
    round=2
    shift
fi
dry_run=false
if [[ "${1:-}" == --dry-run ]]; then
    dry_run=true
    shift
fi
group="${1:-all}"
if [[ $# -gt 1 ]]; then
    group=""
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
groups=(cap temperature embedding blocks neighbors)
sweep_directory=scripts/sweeps
submission_prefix=sweep60
baseline_name=hg60base
common_args="--epochs 60 --batch-size 8 --seed 42"
default_walltime=02:00:00
if [[ "$round" == 2 ]]; then
    groups=(geometry cap blocks embedding dropout)
    sweep_directory=scripts/sweeps_round2
    submission_prefix=round2
    baseline_name=hg2base
    common_args+=" --lc-cap 1028 --temperature 0.1 --embedding-dim 3 --layers 3 --dropout 0.1 --edgeconv-k 24"
    default_walltime=04:00:00
fi
if [[ "$group" != all && " ${groups[*]} " != *" $group "* ]]; then
    printf 'Choose all or one of: %s\n' "${groups[*]}" >&2
    exit 2
fi
export HGCAL_MODE=full
export HGCAL_MODULE="${HGCAL_MODULE:-PyTorch/2.1.2-foss-2023a-CUDA-12.1.1}"
pbs_vars="HGCAL_MODE,HGCAL_ARGS,HGCAL_MODULE"
for variable in HGCAL_PYTHON HGCAL_DATA_DIR; do
    if [[ -n "${!variable:-}" ]]; then
        export "$variable"
        pbs_vars+=",$variable"
    fi
done
qsub="${HGCAL_QSUB:-/opt/pbs/bin/qsub}"
walltime="${HGCAL_SWEEP_WALLTIME:-$default_walltime}"
failed=0
if ! "$dry_run"; then
    command -v "$qsub" >/dev/null || { echo "Cannot find qsub at $qsub" >&2; exit 1; }
    mkdir -p results
    submission_dir="$(mktemp -d "$PWD/results/$submission_prefix-XXXXXX")"
    jobs="$submission_dir/jobs.tsv"
    printf 'sweep\tjob_name\tpbs_job_id\tbenchmark_args\n' > "$jobs"
    printf 'Job IDs will be written to %s\n' "$jobs"
fi

sweep_job() {
    local name="$1"
    shift
    local args="$common_args"
    if (( $# )); then
        args+=" $*"
    fi
    if "$dry_run"; then
        printf '%-12s %-11s %s\n' "$sweep" "$name" "$args"
        return
    fi
    local job_id
    if job_id=$(HGCAL_ARGS="$args" "$qsub" -N "$name" -l "walltime=$walltime" -v "$pbs_vars" scripts/hpc/run_cx3.pbs); then
        printf '%s\t%s\t%s\t%s\n' "$sweep" "$name" "$job_id" "$args" >> "$jobs"
        printf '%-11s %s\n' "$name" "$job_id"
    else
        printf '%s\t%s\tFAILED\t%s\n' "$sweep" "$name" "$args" >> "$jobs"
        printf 'Submission failed for %s\n' "$name" >&2
        failed=1
    fi
}

sweep=baseline
sweep_job "$baseline_name"
for sweep in "${groups[@]}"; do
    if [[ "$group" == all || "$group" == "$sweep" ]]; then
        source "$sweep_directory/$sweep.sh"
    fi
done
exit "$failed"
