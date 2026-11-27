#!/bin/bash
# Run through SSH on Imperial RCS, not directly on the Mac.
set -euo pipefail

if [[ "$(uname -s)" != Linux || "$(id -un)" != ill23 ||
      "$HOME" != /rds/general/user/ill23/home ]]; then
    echo "Refusing setup: this is not ill23's Imperial RCS home on Linux." >&2
    echo "Run from the Mac using SSH as shown in README.md section 2." >&2
    exit 2
fi
if ! type module >/dev/null 2>&1; then
    echo "RCS modules are unavailable; launch this script with bash -l." >&2
    exit 2
fi

module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1
export PYTHONNOUSERSITE=1
project="$HOME/HGCAL/HGCAL-MSci"
venv="$project/local/venv"
# This is the module interpreter confirmed by the user's SSH output.
base_python=/sw-eb/software/Python/3.11.3-GCCcore-12.3.0/bin/python3
if [[ ! -x "$base_python" || -L "$venv" ]]; then
    echo "Expected RCS Python is missing, or the venv path is a symlink. Stopping." >&2
    exit 2
fi
mkdir -p "$project/local"
if [[ ! -e "$venv" ]]; then
    "$base_python" -m venv --prompt hgcal --system-site-packages "$venv"
fi
if [[ ! -x "$venv/bin/python" ]]; then
    echo "Existing HGCAL venv is incomplete; not overwriting it: $venv" >&2
    exit 2
fi
"$venv/bin/python" - "$venv" <<'PY'
from pathlib import Path
import sys
assert Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve(), sys.prefix
assert sys.prefix != sys.base_prefix, 'Expected a virtual environment'
print('Installing only into:', sys.prefix, flush=True)
PY

# Torch stays in the read-only RCS module. Binary wheels avoid compiling on login.
"$venv/bin/python" -m pip install --only-binary=:all: 'numpy<2' matplotlib scikit-learn
"$venv/bin/python" -m pip list --format=json > "$project/local/packages.json"
"$venv/bin/python" - <<'PY'
import sys
import torch
import numpy as np
import matplotlib
import sklearn
assert torch.__version__.startswith('2.1.2'), torch.__version__
assert torch.version.cuda is not None, 'CUDA-enabled PyTorch is required'
assert int(np.__version__.split('.')[0]) < 2, np.__version__
# Tiny CPU interoperability check, not training or a GPU test.
torch.from_numpy(np.ones(1, dtype=np.float32)).numpy()
print('Environment:', sys.prefix)
print('Python:', sys.version.split()[0])
print('PyTorch:', torch.__version__, 'CUDA build:', torch.version.cuda)
print('NumPy:', np.__version__)
print('matplotlib:', matplotlib.__version__, 'scikit-learn:', sklearn.__version__)
print('HGCAL environment setup passed. No jobs submitted; UROP environments unchanged.')
PY
