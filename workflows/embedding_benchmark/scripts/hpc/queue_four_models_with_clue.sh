#!/bin/bash
# Queue native/runtime/GPU checks followed by matched scientific runs.
set -eo pipefail
CODE="${HGCAL_FOUR_CODE:-$HOME/HGCAL/experiment_code/next-experiments-20261127-1828e864e6da}"
cd "$CODE"
[[ $# == 1 && "$1" == --submit ]] || { echo 'Usage: bash queue_four_models.sh --submit'; exit 2; }
export HGCAL_PYTHON="${HGCAL_PYTHON:-$HOME/HGCAL/HGCAL-MSci/local/venv/bin/python}"
[[ -x "$HGCAL_PYTHON" ]] || { echo 'Missing existing HPC interpreter'; exit 1; }
sha256sum --quiet -c SHA256SUMS
if [[ ! -f src/clue_comparison_runs.py && ! -f src/four_model_runs.py ]]; then
    echo 'Missing four-model benchmark module in selected release' >&2
    exit 1
fi
export HGCAL_CLUE_SITE="${HGCAL_CLUE_SITE:?Source the verified CLUE READY.env first}"
[[ -f "${HGCAL_CLUE_SITE%/site}/BUILD_PASS.json" ]] || { echo "Missing CLUE build verification"; exit 1; }
export CALO="${HGCAL_CALOEMBED:-$HOME/HGCAL/CaloEmbed}"
[[ "$(git -C "$CALO" rev-parse HEAD)" == e4eeb293a71e35a403884183c32b0d2e194581d4 ]] || { echo 'Missing/wrong CaloEmbed checkout: set HGCAL_CALOEMBED to the verified existing checkout'; exit 1; }
[[ -z "$(git -C "$CALO" status --porcelain --untracked-files=no)" ]] || { echo 'Tracked upstream files modified; preserve and investigate'; exit 1; }
export REF="$HOME/HGCAL/attention_edgeconv_benchmark/results/3048859.pbs-8/full-20261121T235345Z-840060f5"
export DATA="$HOME/HGCAL/CLUEEEE/closeby_layer_clusters"
for file in config.json manifest.json.gz transformer/best.pt edgeconv/best.pt; do
    [[ -f "$REF/$file" ]] || { echo "Missing reference: $REF/$file"; exit 1; }
done
[[ -d "$DATA" ]] || { echo 'Missing data directory'; exit 1; }
# An explicit root makes accidental repeat submission fail before qsub.
export FOUR_OUT="${HGCAL_FOUR_OUT:-$HOME/HGCAL/attention_edgeconv_benchmark/results/four-family-20261127a}"
[[ "$FOUR_OUT" == /* && "$FOUR_OUT" != *','* ]] || { echo 'Use an absolute output path without commas'; exit 1; }
mkdir "$FOUR_OUT"
cat > "$FOUR_OUT/worker.pbs" <<'PBS'
#!/bin/bash
#PBS -S /bin/bash
#PBS -j oe
set -eo pipefail
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
cd "${PBS_O_WORKDIR:?}"
exec > >(tee "$FOUR_OUT/${FOUR_STAGE:?}-${PBS_JOBID:?}.log") 2>&1
source scripts/hpc/setup_cx3.sh
load_benchmark_environment check
module load Boost/1.82.0-GCC-12.3.0
export PYTHONPATH="$HGCAL_CLUE_SITE${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
sha256sum --quiet -c SHA256SUMS
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
common=(--source-run "$REF" --data-dir "$DATA" --device cuda)
case "$FOUR_STAGE" in
 pilot)
    # Test the real native API and two separated clouds BEFORE reading detector data.
    "$benchmark_python" -u - <<'PY'
import sys
from importlib import import_module
from pathlib import Path
sys.path.insert(0,'src')
import numpy as np
module = 'clue_comparison_runs' if Path('src/clue_comparison_runs.py').is_file() else 'four_model_runs'
native_clue = import_module(module).native_clue
x=np.array([[0,0,0],[.05,0,0],[.1,0,0],[5,0,0],[5.05,0,0],[5.1,0,0]],dtype=np.float32)
for metric in ('euclidean','weighted_chebyshev'):
    p=dict(dc=.2,rhoc=.5,do=1.4,dm=.6,metric=metric)
    if metric=='weighted_chebyshev': p['metric_params']=[1.,1.,.1043]
    y=native_clue(x,np.ones(6,dtype=np.float32),p)
    assert (y>=0).all() and (y[:3]==y[0]).all() and (y[3:]==y[3]).all() and y[0]!=y[3],(metric,y)
    print('Native CLUE smoke passed:',metric,y,flush=True)
PY
    for variant in matched recipe; do
        "$benchmark_python" -u run.py max-geo-clue "${common[@]}" \
          --caloembed "$CALO" --variant "$variant" --pilot-only --output "$FOUR_OUT/pilot-$variant"
    done
    ;;
 pure)
    "$benchmark_python" -u run.py pure-clue "${common[@]}" --common-controls --output "$FOUR_OUT/pure-and-controls"
    ;;
 matched|recipe)
    "$benchmark_python" -u run.py max-geo-clue "${common[@]}" \
      --caloembed "$CALO" --variant "$FOUR_STAGE" --output "$FOUR_OUT/max-$FOUR_STAGE"
    ;;
 *) exit 2;;
esac
PBS
variables=HGCAL_PYTHON,CALO,REF,DATA,FOUR_OUT,FOUR_STAGE,HGCAL_CLUE_SITE
if [[ -n "${HGCAL_MODULE:-}" ]]; then export HGCAL_MODULE; variables+=,HGCAL_MODULE; fi
qsub="${HGCAL_QSUB:-/opt/pbs/bin/qsub}"
submit_job() {
    export FOUR_STAGE="$1"
    local wall="$2"; shift 2
    local job
    job=$("$qsub" -N "hgf_$FOUR_STAGE" -l select=1:ncpus=4:mem=32gb:ngpus=1:gpu_type=L40S \
       -l "walltime=$wall" "$@" -v "$variables" "$FOUR_OUT/worker.pbs")
    [[ "$job" =~ ^[0-9]+\.[A-Za-z0-9_.-]+$ ]] || { echo "Unexpected PBS response: $job" >&2; return 1; }
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$FOUR_STAGE" "$job" "$wall" >> "$FOUR_OUT/SUBMISSIONS.tsv"
    printf '%s\n' "$job"
}
printf 'Logs/receipts/output: %s\n' "$FOUR_OUT"
pilot=$(submit_job pilot 00:50:00)
printf 'Pilot: %s\n' "$pilot"
pure=$(submit_job pure 08:00:00 -W "depend=afterok:$pilot")
printf 'Pure CLUE + saved-weight controls: %s\n' "$pure"
matched=$(submit_job matched 12:00:00 -W "depend=afterok:$pilot")
printf 'Matched Max: %s\n' "$matched"
recipe=$(submit_job recipe 24:00:00 -W "depend=afterok:$pilot,afterany:$matched")
printf 'Recipe Max: %s\n' "$recipe"
printf 'If a submission fails, inspect SUBMISSIONS.tsv and qstat before retrying. No automatic retries.\n'
"${HGCAL_QSTAT:-/opt/pbs/bin/qstat}" -u "$USER"
