#!/bin/bash
# CLUE P2 submission helper. Dry-run prints the qsub line; --submit executes.
#   bash submit_clue_p2.sh [--submit] pilot
#   bash submit_clue_p2.sh [--submit] A0 <pilot-jobid>     # lane 1 head
#   bash submit_clue_p2.sh [--submit] A1 <pilot-jobid>     # lane 2 head
#   bash submit_clue_p2.sh [--submit] A2 <A0-jobid>        # lane 1
#   bash submit_clue_p2.sh [--submit] A3 <A1-jobid>        # lane 2
#   bash submit_clue_p2.sh [--submit] A4 <A2-jobid>
#   bash submit_clue_p2.sh [--submit] A5 <A3-jobid>
# Lanes: A0 -> A2 -> A4 and A1 -> A3 -> A5 (max 2 concurrent). Lane heads use
# depend=afterok:<pilot>; followers depend=afterany:<previous in lane>.
# Env: CODE_DIR (released benchmark dir, required), P2_ROOT, REF, DATA,
# FOREST_BACKEND, HGCAL_CLUE_BUILD, HGCAL_PYTHON, QSTAT, QSUB.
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
arm="${positional[0]:-}"
case "$arm" in
    pilot|A0|A1|A2|A3|A4|A5) ;;
    *) printf 'Usage: bash %s [--submit] pilot|A0|A1|A2|A3|A4|A5 [dep-jobid]\n' "$0" >&2
       exit 2 ;;
esac
dep="${positional[1]:-}"
if [[ "$arm" == "pilot" ]]; then
    [[ -z "$dep" ]] || { echo "pilot takes no dependency job id" >&2; exit 2; }
else
    [[ -n "$dep" ]] || { echo "$arm needs a dependency job id" >&2; exit 2; }
fi

CODE_DIR="${CODE_DIR:?Set CODE_DIR to the released benchmark directory}"
P2_ROOT="${P2_ROOT:-$HOME/HGCAL/attention_edgeconv_benchmark/results/clue-p2-20261201}"
REF="${REF:-$HOME/HGCAL/attention_edgeconv_benchmark/results/3048859.pbs-8/full-20261121T235345Z-840060f5}"
DATA="${DATA:-$HOME/HGCAL/CLUEEEE/closeby_layer_clusters}"
FOREST_BACKEND="${FOREST_BACKEND:-torch}"
BUILD="${HGCAL_CLUE_BUILD:-$HOME/HGCAL/builds/cluestering-2.14.0/build-48448.pbs-8-cpuonly-20261128T030852Z}"
HGCAL_PYTHON="${HGCAL_PYTHON:-$HOME/HGCAL/HGCAL-MSci/local/venv/bin/python}"
QSTAT="${QSTAT:-/opt/pbs/bin/qstat}"
QSUB="${QSUB:-/opt/pbs/bin/qsub}"
PBS_SCRIPT="$CODE_DIR/scripts/hpc/run_clue_p2_arm.pbs"
RESOURCES="select=1:ncpus=4:mem=32gb:ngpus=1:gpu_type=L40S"

[[ -d "$CODE_DIR" ]] || { echo "Missing CODE_DIR: $CODE_DIR" >&2; exit 1; }
[[ -f "$PBS_SCRIPT" ]] || { echo "Missing PBS script: $PBS_SCRIPT" >&2; exit 1; }
[[ -f "$BUILD/BUILD_PASS.json" && -d "$BUILD/site" ]] \
    || { echo "Missing verified CLUE build: $BUILD" >&2; exit 1; }
[[ -x "$HGCAL_PYTHON" ]] || { echo "Missing interpreter: $HGCAL_PYTHON" >&2; exit 1; }
"$QSTAT" -u ill23

# Archived reference-run identity (recorded artifact hashes).
[[ -d "$REF" ]] || { echo "Missing REF: $REF" >&2; exit 1; }
(cd "$REF" && sha256sum -c - <<'CHECKSUMS'
bfa7a8e3554d45ef24fe7f7b5570c5e9a462aa89b2d7098e06f2755933a0b29b  manifest.json.gz
0d8039662a2e233cdeccd52b338844140f05e5b1a9723c61633a18401cdc39d2  config.json
CHECKSUMS
)
[[ -f "$REF/transformer/best.pt" ]] \
    || { echo "Missing base checkpoint: $REF/transformer/best.pt" >&2; exit 1; }
[[ -f "$REF/evaluation/summary.json" ]] \
    || { echo "Missing evaluation summary: $REF/evaluation/summary.json" >&2; exit 1; }
[[ -d "$DATA" ]] || { echo "Missing DATA directory: $DATA" >&2; exit 1; }
mkdir -p "$P2_ROOT"

vars="CODE_DIR=$CODE_DIR,P2_ROOT=$P2_ROOT,REF=$REF,DATA=$DATA,FOREST_BACKEND=$FOREST_BACKEND,HGCAL_CLUE_SITE=$BUILD/site,HGCAL_PYTHON=$HGCAL_PYTHON"
if [[ "$arm" == "pilot" ]]; then
    line="$QSUB -l $RESOURCES -l walltime=01:00:00 -v ARM=pilot,$vars '$PBS_SCRIPT'"
else
    case "$arm" in
        A0) dep_kind=afterok; walltime=12:00:00 ;;     # SupCon control: 9.97 h upper bound on RTX 6000
        A1) dep_kind=afterok; walltime=06:00:00 ;;     # lane head, 3.96 h upper bound
        *) dep_kind=afterany; walltime=12:00:00 ;;     # CLUE-term followers
    esac
    line="$QSUB -l $RESOURCES -l walltime=$walltime -W depend=$dep_kind:$dep -v ARM=$arm,$vars '$PBS_SCRIPT'"
fi
printf '%s\n' "$line"
if ((submit)); then
    eval "$line"
fi
