#!/bin/bash
# CLUE P1 submission helper. Dry-run prints the qsub line(s); --submit executes.
#   bash submit_clue_p1.sh [--submit] stageA
#   bash submit_clue_p1.sh [--submit] merge-a <stageA-array-jobid>
#   bash submit_clue_p1.sh [--submit] stageB [merge-a-jobid]
#   bash submit_clue_p1.sh [--submit] final [stageB-array-jobid]
# PBS array dependency ids include [], e.g. depend=afterok:12345[].pbs-8.
# Env: CODE_DIR (released benchmark dir, required), P1_ROOT, RUN_DIR,
# MAX_RUN_DIR, STAGE_B_PLAN, HGCAL_CLUE_BUILD, HGCAL_PYTHON, QSTAT, QSUB.
set -euo pipefail

submit=0
positional=()
while (($#)); do
    case "$1" in
        --submit) submit=1 ;;
        *) positional+=("$1") ;;
    esac
    shift
done
cmd="${positional[0]:-}"
case "$cmd" in
    stageA|merge-a|stageB|final) ;;
    *) printf 'Usage: bash %s [--submit] stageA|merge-a|stageB|final [dep-jobid]\n' "$0" >&2
       exit 2 ;;
esac

CODE_DIR="${CODE_DIR:?Set CODE_DIR to the released benchmark directory}"
P1_ROOT="${P1_ROOT:-$HOME/HGCAL/attention_edgeconv_benchmark/results/clue-p1-20261201}"
RUN_DIR="${RUN_DIR:-$HOME/HGCAL/attention_edgeconv_benchmark/results/four-family-20261128a/pure-and-controls}"
MAX_RUN_DIR="${MAX_RUN_DIR:-$HOME/HGCAL/attention_edgeconv_benchmark/results/four-family-20261128a/max-recipe}"
STAGE_B_PLAN="${STAGE_B_PLAN:-$P1_ROOT/stageA_merge/stage_b_plan.json}"
BUILD="${HGCAL_CLUE_BUILD:-$HOME/HGCAL/builds/cluestering-2.14.0/build-48448.pbs-8-cpuonly-20261128T030852Z}"
HGCAL_PYTHON="${HGCAL_PYTHON:-$HOME/HGCAL/HGCAL-MSci/local/venv/bin/python}"
QSTAT="${QSTAT:-/opt/pbs/bin/qstat}"
QSUB="${QSUB:-/opt/pbs/bin/qsub}"
PBS_SCRIPT="$CODE_DIR/scripts/hpc/run_clue_p1_tune.pbs"

[[ -d "$CODE_DIR" ]] || { echo "Missing CODE_DIR: $CODE_DIR" >&2; exit 1; }
[[ -f "$PBS_SCRIPT" ]] || { echo "Missing PBS script: $PBS_SCRIPT" >&2; exit 1; }
[[ -f "$BUILD/BUILD_PASS.json" && -d "$BUILD/site" ]] \
    || { echo "Missing verified CLUE build: $BUILD" >&2; exit 1; }
[[ -x "$HGCAL_PYTHON" ]] || { echo "Missing interpreter: $HGCAL_PYTHON" >&2; exit 1; }
"$QSTAT" -u ill23

# Archived run identities (from the recorded RUN.json artifact hashes).
[[ -d "$RUN_DIR" ]] || { echo "Missing RUN_DIR: $RUN_DIR" >&2; exit 1; }
(cd "$RUN_DIR" && sha256sum -c - <<'CHECKSUMS'
e36b806d21fbb6c98765bccecc875a42ada7caf8d38cc8ae5a7937709deca1a2  RUN.json
bfa7a8e3554d45ef24fe7f7b5570c5e9a462aa89b2d7098e06f2755933a0b29b  manifest.json.gz
679da09da2a8a5aac32107fe8c1a49b738da5acabd40959b19790f4dd81eacda  FROZEN_CLUE.json
d7c4db3be5d3a2111934af0f0a691762b1c1cb460db18d05b2d240631f4bbec1  transformer_clue/EXPORT.json
6c8e8235fc30addc4216c42332bc2c906ba9ec4701ca7fbcb4d5da2df8c1f430  edgeconv_clue/EXPORT.json
CHECKSUMS
)
[[ -d "$MAX_RUN_DIR" ]] || { echo "Missing MAX_RUN_DIR: $MAX_RUN_DIR" >&2; exit 1; }
(cd "$MAX_RUN_DIR" && sha256sum -c - <<'CHECKSUMS'
e0aca675bf075f41bfc43cd0bddeff411afb5be88ee977cff5947346b2099bba  RUN.json
bfa7a8e3554d45ef24fe7f7b5570c5e9a462aa89b2d7098e06f2755933a0b29b  manifest.json.gz
ef0dc5fed3bc833ab07c2d616338c2e0ef62dcb2666ec01298664b5c8f5aeaf9  FROZEN_CLUE.json
2e8e152f5d4f9eaca18e5216279c3c7515ddbbb2d888c20139066da1d68ca73b  max_geo_recipe/EXPORT.json
CHECKSUMS
)

vars="CODE_DIR=$CODE_DIR,P1_ROOT=$P1_ROOT,RUN_DIR=$RUN_DIR,MAX_RUN_DIR=$MAX_RUN_DIR,HGCAL_CLUE_SITE=$BUILD/site,HGCAL_PYTHON=$HGCAL_PYTHON"
dep="${positional[1]:-}"
case "$cmd" in
    stageA)
        line="$QSUB -J 0-7 -v STAGE=A,$vars '$PBS_SCRIPT'"
        ;;
    merge-a)
        [[ -n "$dep" ]] || { echo "merge-a needs the stageA array job id" >&2; exit 2; }
        line="$QSUB -W depend=afterok:$dep -v STAGE=merge-a,$vars '$PBS_SCRIPT'"
        ;;
    stageB)
        [[ -f "$STAGE_B_PLAN" ]] \
            || { echo "Missing stage_b_plan.json: $STAGE_B_PLAN (run merge-a first)" >&2; exit 1; }
        line="$QSUB -J 0-5 ${dep:+-W depend=afterok:$dep} -v STAGE=B,STAGE_B_PLAN=$STAGE_B_PLAN,$vars '$PBS_SCRIPT'"
        ;;
    final)
        line="$QSUB ${dep:+-W depend=afterok:$dep} -v STAGE=final,$vars '$PBS_SCRIPT'"
        ;;
esac
printf '%s\n' "$line"
if ((submit)); then
    eval "$line"
else
    echo 'Dry run: re-run with --submit to execute.'
fi
