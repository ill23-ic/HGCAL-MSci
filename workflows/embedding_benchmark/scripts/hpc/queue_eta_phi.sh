#!/bin/bash
# Check inputs on a CX3 login node, then queue the eta-phi experiment:
#   reference  benchmark Transformer/EdgeConv pair on the registered cohort
#              (skipped when HGCAL_REFERENCE_RUN names an existing run)
#   controls   saved reference weights through the common CLUE readout
#   pilot      one update of the first variant on the largest training events
#   variants   100-epoch runs, one per name in HGCAL_ETA_PHI_VARIANTS:
#                bias       eta/phi inputs + eta/phi pairwise bias
#                no-bias    eta/phi inputs, no bias
#                euclidean  benchmark inputs + bias from the 3D distance between LCs
# HGCAL_ETA_PHI_STAGES (default "controls pilot") chooses the extra jobs; drop
# controls when a finished pure-and-controls run already exists for the reference.
# Usage, from the benchmark root:  bash scripts/hpc/queue_eta_phi.sh --check | --submit
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."

mode="${1:-}"
[[ $# == 1 && ( "$mode" == --check || "$mode" == --submit ) ]] || {
    echo 'Usage: bash scripts/hpc/queue_eta_phi.sh --check | --submit' >&2
    exit 2
}

# Defaults stay inside this checkout, in directories git ignores.
repository="$(cd ../.. && pwd)"
export HGCAL_PYTHON="${HGCAL_PYTHON:-$repository/.venv/bin/python}"
export DATA="${HGCAL_DATA_DIR:-$repository/CLUEEEE/closeby_layer_clusters}"
export ETA_OUT="${HGCAL_ETA_PHI_OUT:-$PWD/results/eta-phi-$(date -u +%Y%m%d)}"
export REF="${HGCAL_REFERENCE_RUN:-}"
export HGCAL_CLUE_SITE="${HGCAL_CLUE_SITE:-}"
# Shared libraries a natively built CLUEstering links against (Boost atomic).
export HGCAL_RUNTIME_MODULES="${HGCAL_RUNTIME_MODULES:-Boost/1.82.0-GCC-12.3.0}"
variants="${HGCAL_ETA_PHI_VARIANTS:-bias no-bias}"
stages="${HGCAL_ETA_PHI_STAGES:-controls pilot}"
clue_build_root="${HGCAL_CLUE_BUILD_ROOT:-$repository/local/builds/cluestering-2.14.0}"
gpu="select=1:ncpus=4:mem=32gb:ngpus=1:gpu_type=${HGCAL_GPU_TYPE:-L40S}"
qsub="${HGCAL_QSUB:-/opt/pbs/bin/qsub}"

fail() { echo "FAILED: $*" >&2; exit 1; }

for variant in $variants; do
    [[ "$variant" =~ ^(bias|no-bias|euclidean)$ ]] || fail "Unknown variant $variant"
done
for stage in $stages; do
    [[ "$stage" =~ ^(controls|pilot)$ ]] || fail "Unknown stage $stage"
done
[[ -n "$variants$stages" ]] || fail "Nothing to run"
read -r first_variant _ <<< "$variants"
export ETA_PILOT_VARIANT="${first_variant:-bias}"

[[ -x "$HGCAL_PYTHON" ]] || fail "No interpreter at $HGCAL_PYTHON; run uv sync --frozen at the repository root or set HGCAL_PYTHON"
[[ "$ETA_OUT" == /* && "$ETA_OUT" != *,* ]] || fail "HGCAL_ETA_PHI_OUT must be an absolute path without commas"
[[ ! -e "$ETA_OUT" ]] || fail "$ETA_OUT already exists; choose a new HGCAL_ETA_PHI_OUT"
[[ -d "$DATA" ]] || fail "Missing data directory $DATA (run upload_inputs_from_mac.sh on your Mac)"

if [[ -z "$HGCAL_CLUE_SITE" ]]; then
    shopt -s nullglob
    passes=("$clue_build_root"/build-*/BUILD_PASS.json)
    shopt -u nullglob
    if (( ${#passes[@]} )); then
        HGCAL_CLUE_SITE="$(dirname -- "${passes[${#passes[@]} - 1]}")/site"
    fi
fi

if [[ -n "$REF" ]]; then
    for file in config.json manifest.json.gz transformer/best.pt edgeconv/best.pt evaluation/summary.json; do
        [[ -f "$REF/$file" ]] || fail "Missing reference file $REF/$file"
    done
fi

echo "Interpreter: $HGCAL_PYTHON"
echo "Data:        $DATA"
echo "CLUE site:   ${HGCAL_CLUE_SITE:-(none; CLUEstering must be importable)}"
echo "Reference:   ${REF:-(train a new reference in $ETA_OUT/reference)}"
echo "Output:      $ETA_OUT"
echo "Jobs:        $([[ -z "$REF" ]] && printf "reference ")$stages | variants: $variants"
echo "Modules:     PyTorch module from setup_cx3.sh + $HGCAL_RUNTIME_MODULES"

# Check inside the same module environment the jobs use, not the login shell's.
benchmark_python="$HGCAL_PYTHON"
if type module &>/dev/null; then
    module purge
    set +u
    source scripts/hpc/setup_cx3.sh
    load_benchmark_environment check
    for runtime_module in $HGCAL_RUNTIME_MODULES; do module load "$runtime_module"; done
    set -u
else
    echo "WARNING: no module command; checking the bare interpreter only" >&2
fi

PYTHONPATH="${HGCAL_CLUE_SITE}${HGCAL_CLUE_SITE:+${PYTHONPATH:+:}}${PYTHONPATH:-}" \
    "$benchmark_python" - "$DATA" <<'PY'
import json
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, "src")
import numpy
import scipy
import torch

versions = dict(torch=str(torch.__version__).split("+")[0], numpy=numpy.__version__, scipy=scipy.__version__)
expected = dict(torch="2.1.2", numpy="1.25.1", scipy="1.11.1")
if versions != expected:
    raise SystemExit(f"FAILED: runtime {versions}, need {expected}")
if torch.version.cuda is None:
    raise SystemExit("FAILED: torch is not a CUDA build")
try:
    import CLUEstering
except ImportError:
    raise SystemExit(
        "FAILED: CLUEstering is not importable. Install the wheel with\n"
        f"  uv pip install --python {sys.executable} CLUEstering==2.14.0   (needs glibc >= 2.34)\n"
        "or build it: qsub -v HGCAL_BUILD_PYTHON=python3 scripts/hpc/build_cluestering_cpu.pbs"
    ) from None
if version("CLUEstering") != "2.14.0" or "cpu serial" not in CLUEstering.backends:
    raise SystemExit("FAILED: need CLUEstering 2.14.0 with the cpu serial backend")
for module in ("matplotlib", "seaborn"):
    __import__(module)
print("Runtime OK:", versions, "| CLUEstering 2.14.0")

from data import scan_dataset
from io_utils import sha256, write_json

plan = json.loads(Path("configs/transformer_study_plan.json").read_text())
_, manifest = scan_dataset(Path(sys.argv[1]), 0, 42, {"train": None, "val": None, "test": None})
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "manifest.json.gz"
    write_json(path, manifest, compressed=True)
    digest = sha256(path)
if digest != plan["manifest_sha256"]:
    raise SystemExit(f"FAILED: data manifest {digest} differs from registered {plan['manifest_sha256']}")
print("Data OK: regenerated manifest matches the registered cohort", digest)
PY

if [[ "$mode" == --check ]]; then
    echo 'All checks passed. Rerun with --submit to queue the jobs.'
    exit 0
fi

mkdir -p "$ETA_OUT"
cat > "$ETA_OUT/worker.pbs" <<'PBS'
#!/bin/bash
#PBS -S /bin/bash
#PBS -j oe
set -eo pipefail
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
cd "${PBS_O_WORKDIR:?}"
exec > >(tee "$ETA_OUT/${ETA_STAGE:?}-${PBS_JOBID:?}.log") 2>&1
source scripts/hpc/setup_cx3.sh
load_benchmark_environment check
for runtime_module in ${HGCAL_RUNTIME_MODULES:-}; do module load "$runtime_module"; done
if [[ -n "${HGCAL_CLUE_SITE:-}" ]]; then export PYTHONPATH="$HGCAL_CLUE_SITE${PYTHONPATH:+:$PYTHONPATH}"; fi
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

reference_run() {
    if [[ -n "${REF:-}" ]]; then echo "$REF"; return; fi
    shopt -s nullglob
    local passes=("$ETA_OUT"/reference/full-*/PASS.json)
    (( ${#passes[@]} == 1 )) || { echo "Expected one completed reference run in $ETA_OUT/reference" >&2; return 1; }
    dirname -- "${passes[0]}"
}

if [[ "$ETA_STAGE" == reference ]]; then
    exec "$benchmark_python" -u run.py train-pair run --data-dir "$DATA" --device cuda --cpu-threads 4 \
        --mode full --output-root "$ETA_OUT/reference" --lc-cap 0 --epochs 100 --dropout 0 \
        --batch-size 8 --microbatch-size 8
fi
variant_flags() {
    case "$1" in
        bias) variant=(--inputs eta-phi --bias eta-phi) ;;
        no-bias) variant=(--inputs eta-phi --bias none) ;;
        euclidean) variant=(--inputs benchmark --bias euclidean) ;;
        *) echo "Unknown variant $1" >&2; exit 2 ;;
    esac
}

common=(--source-run "$(reference_run)" --data-dir "$DATA" --device cuda)
case "$ETA_STAGE" in
    controls) exec "$benchmark_python" -u run.py pure-clue "${common[@]}" --common-controls --output "$ETA_OUT/pure-and-controls" ;;
    pilot)
        variant_flags "$ETA_PILOT_VARIANT"
        exec "$benchmark_python" -u run.py eta-phi-clue "${common[@]}" "${variant[@]}" --pilot-only --output "$ETA_OUT/pilot"
        ;;
    *)
        variant_flags "$ETA_STAGE"
        exec "$benchmark_python" -u run.py eta-phi-clue "${common[@]}" "${variant[@]}" --output "$ETA_OUT/$ETA_STAGE"
        ;;
esac
PBS

variables=HGCAL_PYTHON,HGCAL_CLUE_SITE,HGCAL_RUNTIME_MODULES,DATA,ETA_OUT,REF,ETA_STAGE,ETA_PILOT_VARIANT
submit() {
    local stage="$1" wall="$2"
    shift 2
    export ETA_STAGE="$stage"
    local job
    job=$("$qsub" -N "eta_$stage" -l "$gpu" -l "walltime=$wall" "$@" -v "$variables" "$ETA_OUT/worker.pbs")
    printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$stage" "$job" "$wall" >> "$ETA_OUT/SUBMISSIONS.tsv"
    echo "$job"
}

after=()
if [[ -z "$REF" ]]; then
    reference=$(submit reference 24:00:00)
    echo "Reference pair: $reference"
    after=(-W "depend=afterok:$reference")
fi
if [[ " $stages " == *" controls "* ]]; then
    echo "Reference CLUE controls: $(submit controls 08:00:00 ${after[@]+"${after[@]}"})"
fi
if [[ " $stages " == *" pilot "* ]]; then
    pilot=$(submit pilot 00:30:00 ${after[@]+"${after[@]}"})
    echo "Pilot ($ETA_PILOT_VARIANT): $pilot"
    after=(-W "depend=afterok:$pilot")
fi
for variant in $variants; do
    echo "Variant $variant: $(submit "$variant" 12:00:00 ${after[@]+"${after[@]}"})"
done
echo "Receipts and logs: $ETA_OUT. No automatic retries."
"${HGCAL_QSTAT:-/opt/pbs/bin/qstat}" -u "$USER"
