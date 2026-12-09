# Source from the new release directory on CX3.
if ! type module >/dev/null 2>&1; then
    source /etc/profile
fi
export HGCAL_MODULE=PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
unset HGCAL_PYTHON
source scripts/hpc/setup_cx3.sh
load_benchmark_environment check
module load Boost/1.82.0-GCC-12.3.0
export HGCAL_CLUE_SITE="$HOME/HGCAL/builds/cluestering-2.14.0/build-48448.pbs-8-cpuonly-20261128T030852Z/site"
[[ -s "${HGCAL_CLUE_SITE%/site}/BUILD_PASS.json" ]] || { echo "Missing native BUILD_PASS.json" >&2; return 1; }
export PYTHONPATH="$HGCAL_CLUE_SITE${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$benchmark_python" - <<'PY'
import importlib.metadata
import sys
import numpy
import scipy
import torch

actual = (sys.version.split()[0], numpy.__version__, scipy.__version__,
          torch.__version__.split('+')[0], torch.version.cuda,
          importlib.metadata.version('CLUEstering'))
expected = ('3.11.3', '1.25.1', '1.11.1', '2.1.2', '12.1', '2.14.0')
if actual != expected:
    raise SystemExit(f'Environment mismatch: {actual} vs {expected}')
print('Verified environment', actual)
PY
