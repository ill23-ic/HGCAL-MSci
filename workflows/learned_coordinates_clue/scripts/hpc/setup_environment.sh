#!/bin/bash
# Run after interactive SSH login, from HGCAL-MSci. Does not submit a job.
set -euo pipefail
[[ "$(uname -s)" == Linux ]] || { echo 'Run this on RCS Linux, not the Mac.' >&2; exit 2; }
module load "${HGCAL_MODULE:-PyTorch/2.1.2-foss-2023a-CUDA-12.1.1}"
export PYTHONNOUSERSITE=1
VENV_DIR="$PWD/local/pilot-venv"
[[ ! -e "$VENV_DIR" ]] || { echo "Environment already exists: $VENV_DIR; inspect it before reusing." >&2; exit 2; }
mkdir -p local
python -m venv --system-site-packages "$VENV_DIR"
# No compiler invocation on the login node. Linux wheels need glibc >= 2.34.
"$VENV_DIR/bin/python" -m pip install --only-binary=:all: -r workflows/learned_coordinates_clue/requirements.txt
export MPLCONFIGDIR="$PWD/local/pilot-mpl-cache"
"$VENV_DIR/bin/python" - <<'PY'
import importlib.metadata as m
import numpy as np
import torch
import CLUEstering
assert int(np.__version__.split('.')[0]) < 2, 'The documented PyTorch module needs NumPy 1.x'
assert m.version('CLUEstering') == '2.14.0'
assert 'cpu serial' in CLUEstering.backends
assert np.isfinite(torch.ones(2).numpy()).all()
print({k: m.version(k) for k in ('torch', 'numpy', 'CLUEstering')})
print('CPU imports and NumPy bridge passed. GPU execution is checked in the allocated smoke job.')
PY
"$VENV_DIR/bin/python" -m pip freeze > local/pilot-packages.txt
