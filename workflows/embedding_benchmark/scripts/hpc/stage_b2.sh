#!/bin/bash
set -eo pipefail
cd -- "$(dirname -- "$0")/../.."
export B2_CODE="$PWD"
base="$HOME/HGCAL/attention_edgeconv_benchmark/results"
export B2_HISTORY="${B2_HISTORY:-$base/clue-p1-20261201}"
export B2_ARCHIVE="${B2_ARCHIVE:-$base/four-family-20261128a/pure-and-controls}"
export B2_FROZEN_RELEASE="${B2_FROZEN_RELEASE:-$HOME/HGCAL/experiment_code/clue-p1-20261201-022225bf429b}"
export B2_MODE="${1:-audit}"
usage='Usage: stage_b2.sh audit|pilot|sweep|final
B2_ROOT must be set to a NEW absolute results directory for this run.'
# Argument and environment checks run before any archive or release checks so
# they fail fast and can be exercised from a plain checkout.
[[ "$#" -le 1 ]] || { echo "$usage" >&2; exit 2; }
case "$B2_MODE" in
    audit|pilot|sweep|final) ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
: "${B2_ROOT:?Set B2_ROOT to a NEW absolute results directory for this Stage B2 run}"
B2_ROOT="${B2_ROOT%/}"
[[ "$B2_ROOT" == /* ]] || { echo "B2_ROOT must be an absolute path: $B2_ROOT" >&2; exit 2; }
if [[ "$B2_ROOT" == "$base/clue-p1-b2-20261206-r1" ]]; then
    echo "B2_ROOT=$B2_ROOT is the completed historical Stage B2 root; choose a NEW directory" >&2
    exit 2
fi
if [[ "$B2_MODE" == audit ]]; then
    if [[ -e "$B2_ROOT" ]]; then
        echo "B2_ROOT=$B2_ROOT already exists; audit requires a NEW results directory" >&2
        exit 1
    fi
else
    [[ -s "$B2_ROOT/audit/SUMMARY.json" ]] || { echo 'Run audit first' >&2; exit 1; }
fi
sha256sum -c SHA256SUMS --quiet
plan="$PWD/configs/stage_b2.json"

if [[ "$B2_MODE" == audit ]]; then
    (
        cd "$B2_FROZEN_RELEASE"
        cmp SHA256SUMS "$B2_CODE/HISTORICAL_SHA256SUMS"
        sha256sum -c SHA256SUMS --quiet
    )
    # audit_clue_p1.py creates "$B2_ROOT/audit" itself (parents=True) only after
    # every input check passes, so a failed audit leaves no B2_ROOT behind.
    python3 src/audit_clue_p1.py "$B2_HISTORY" "$B2_ROOT/audit"
    cat "$B2_ROOT/audit/selected_scores.csv"
    printf '\nAudit: %s/audit\n' "$B2_ROOT"
    exit 0
fi

case "$B2_MODE" in
    pilot)
        wall=03:00:00
        mem=8gb
        ;;
    sweep|final)
        source scripts/hpc/stage_b2_environment.sh
        if [[ "$B2_MODE" == sweep ]]; then
            estimate=$("$benchmark_python" src/clue_p1_b2_gate.py pilot "$B2_ROOT" "$plan" "$B2_ARCHIVE" --history "$B2_HISTORY")
            read -r wall mem <<< "$estimate"
        else
            "$benchmark_python" src/clue_p1_b2_gate.py sweep "$B2_ROOT" "$plan" "$B2_ARCHIVE" --history "$B2_HISTORY"
            wall=04:00:00
            mem=12gb
        fi
        ;;
    *) echo 'Usage: stage_b2.sh audit|pilot|sweep|final' >&2; exit 2 ;;
esac

# A directory lock prevents accidental duplicate live submissions. Preserve a
# failed receipt or partial attempt and follow the documented recovery steps.
receipt="$B2_ROOT/submit-$B2_MODE"
if [[ -e "$B2_ROOT/$B2_MODE" ]] || ! mkdir "$receipt"; then
    echo "Existing output or submission receipt for $B2_MODE" >&2
    exit 1
fi
resource="select=1:ncpus=8:mem=$mem,walltime=$wall"
array_args=()
if [[ "$B2_MODE" != final ]]; then
    array_args=(-J '0-11%4')
fi
printf 'mode=%s\nresource=%s\nrelease=%s\n' "$B2_MODE" "$resource" "$B2_CODE" > "$receipt/request"
qsub -N "clue_b2_$B2_MODE" -l "$resource" "${array_args[@]}" \
    -v B2_CODE,B2_ROOT,B2_HISTORY,B2_ARCHIVE,B2_MODE \
    -o "$receipt/" scripts/hpc/run_b2.pbs > "$receipt/job_id"
cat "$receipt/job_id"
