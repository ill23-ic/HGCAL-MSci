#!/bin/bash
# Metadata/import/checksum preflight only. No installation, GPU work or submission.
set -eo pipefail
if (( $# < 1 || $# > 2 )); then
    echo 'Usage: bash scripts/hpc/prepare_uncapped_sweep.sh NEW_ABSOLUTE_OUTPUT_ROOT [MICROBATCH=8]' >&2
    exit 2
fi
study_output="$1"
[[ "$study_output" == /* ]] || { echo 'Use an absolute output root' >&2; exit 2; }
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
export HGCAL_PYTHON="${HGCAL_PYTHON:-/rds/general/user/ill23/home/HGCAL/HGCAL-MSci/local/venv/bin/python}"
source scripts/hpc/setup_cx3.sh
load_benchmark_environment check
set -u
sha256sum --quiet -c SHA256SUMS
"$benchmark_python" run.py tonight plan \
    --source-run "${HGCAL_REFERENCE_RUN:-/rds/general/user/ill23/home/HGCAL/attention_edgeconv_benchmark/results/3048859.pbs-8/full-20261121T235345Z-840060f5}" \
    --data-dir "${HGCAL_DATA_DIR:-/rds/general/user/ill23/home/HGCAL/CLUEEEE/closeby_layer_clusters}" \
    --output-root "$study_output" --microbatch-size "${2:-8}"
"$benchmark_python" run.py tonight submit --plan "$study_output/PLAN.json" --preset recommended
printf '\nPrepared only. See docs/UNCAPPED_TRANSFORMER_SWEEP.md for the submission choices.\n'
