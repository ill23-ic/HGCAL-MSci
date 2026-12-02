#!/bin/bash
# Submit explicitly staged jobs; the extension is never submitted automatically.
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
if (( $# < 2 || $# > 3 )); then
    echo 'Usage: bash submit_transformer_study.sh control|screen|extend COHORT_DIR [--dry-run]' >&2
    exit 2
fi
stage="$1"
cohort="$2"
dry_run=false
if (( $# == 3 )); then
    [[ "$3" == --dry-run ]] || { echo 'Expected --dry-run' >&2; exit 2; }
    dry_run=true
fi
[[ "$cohort" == /* ]] || cohort="$PWD/$cohort"
export HGCAL_STUDY_ROOT="$cohort"
export HGCAL_STUDY_SOURCE="${HGCAL_STUDY_SOURCE:-$PWD/results/3048859.pbs-8/full-20261121T235345Z-840060f5}"
export HGCAL_MODULE="${HGCAL_MODULE:-PyTorch/2.1.2-foss-2023a-CUDA-12.1.1}"
case "$stage" in
    control) actions=(control) ;;
    screen) actions=(audit hold1e4 hold3e5) ;;
    extend) actions=(extend150) ;;
    *) echo 'Stage must be control, screen or extend' >&2; exit 2 ;;
esac
if [[ "$dry_run" == false ]]; then
    if [[ "$stage" != control ]]; then
        python3 - "$cohort/control/PASS.json" "$PWD" "$HGCAL_STUDY_SOURCE" <<'PY'
import hashlib,json,pathlib,sys
receipt=pathlib.Path(sys.argv[1]); root=pathlib.Path(sys.argv[2])
control=json.loads(receipt.read_text())
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert control['run']=='control' and control['replay_passed'], 'Control replay did not pass'
assert control['plan_sha256']==digest(root/'configs/transformer_study_plan.json'), 'Study plan changed since control'
assert control['runner_sha256']==digest(root/'src/transformer_study.py'), 'Runner changed since control'
assert control['source_run']==str(pathlib.Path(sys.argv[3]).resolve()), 'Source run changed'
PY
    fi
    if [[ "$stage" == extend ]]; then
        [[ -f "${HGCAL_STUDY_PARENT:-}" ]] || { echo 'Set HGCAL_STUDY_PARENT to the chosen epoch_090.pt' >&2; exit 2; }
    fi
fi
variables=HGCAL_STUDY_ACTION,HGCAL_STUDY_ROOT,HGCAL_STUDY_SOURCE,HGCAL_MODULE
for variable in HGCAL_PYTHON HGCAL_DATA_DIR HGCAL_STUDY_PARENT; do
    if [[ -n "${!variable:-}" ]]; then
        export "$variable"
        variables+=",$variable"
    fi
done
qsub="${HGCAL_QSUB:-/opt/pbs/bin/qsub}"
for action in "${actions[@]}"; do
    export HGCAL_STUDY_ACTION="$action"
    case "$action" in
        control) walltime=00:30:00 ;;
        audit) walltime=01:00:00 ;;
        extend150) walltime=03:00:00 ;;
        *) walltime=02:00:00 ;;
    esac
    if [[ "$dry_run" == true ]]; then
        printf 'DRY RUN: %s | cohort=%s | walltime=%s | source=%s\n' "$action" "$cohort" "$walltime" "$HGCAL_STUDY_SOURCE"
        continue
    fi
    command -v "$qsub" >/dev/null || { echo "Cannot find qsub: $qsub" >&2; exit 1; }
    mkdir -p "$cohort"
    [[ ! -e "$cohort/$action" ]] || { echo "Output already exists: $cohort/$action" >&2; exit 1; }
    # A durable per-action reservation prevents accidental duplicate submissions.
    mkdir "$cohort/.submitted-$action" || { echo "Action already reserved: $action; inspect jobs.tsv" >&2; exit 1; }
    if job_id=$("$qsub" -N "hgts_$action" -l "walltime=$walltime" -v "$variables" "$pbs_directory/run_transformer_study.pbs"); then
        printf '%s\t%s\t%s\n' "$action" "$job_id" "$walltime" >> "$cohort/jobs.tsv"
        printf '%s: %s | cohort=%s\n' "$action" "$job_id" "$cohort"
    else
        printf '%s\tFAILED\t%s\n' "$action" "$walltime" >> "$cohort/jobs.tsv"
        echo "Submission failed: $action. Choose a new cohort or inspect its reservation before retrying." >&2
        exit 1
    fi
done
