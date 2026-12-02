#!/bin/bash
# Run from the benchmark directory. PBS sources this file using its "check" mode.

load_benchmark_environment() {
    local action="${1:-setup}"
    local candidate="${HGCAL_MODULE:-PyTorch/2.1.2-foss-2023a-CUDA-12.1.1}"
    local venv_dir="$PWD/.cx3-venvs/${candidate//[^a-zA-Z0-9._-]/_}"
    local venv_site

    module load tools/prod || return
    module load "$candidate" || return
    export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
    if [[ -n "${HGCAL_PYTHON:-}" ]]; then
        benchmark_python="$HGCAL_PYTHON"
        if [[ "$benchmark_python" != /* || ! -x "$benchmark_python" ]]; then
            echo "HGCAL_PYTHON must point to an existing interpreter by absolute path: $benchmark_python" >&2
            return 1
        fi
        check_benchmark_environment
        return
    fi
    benchmark_python="$(command -v python3)" || return
    if [[ -e "$venv_dir" ]]; then
        benchmark_python="$venv_dir/bin/python"
        venv_site="$("$benchmark_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" || return
        export PYTHONPATH="$venv_site${PYTHONPATH:+:$PYTHONPATH}"
    fi
    if check_benchmark_environment; then
        return 0
    fi
    if [[ "$action" != setup ]]; then
        echo "Benchmark imports failed. Run bash setup_cx3.sh with HGCAL_MODULE=$candidate before submitting." >&2
        return 1
    fi
    "$benchmark_python" -c 'import sys; assert sys.version_info >= (3, 11), sys.version' || return
    if [[ ! -d "$venv_dir" ]]; then
        "$benchmark_python" -m venv --system-site-packages "$venv_dir" || return
    fi
    benchmark_python="$venv_dir/bin/python"
    venv_site="$("$benchmark_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" || return
    export PYTHONPATH="$venv_site${PYTHONPATH:+:$PYTHONPATH}"
    "$benchmark_python" -m pip install --only-binary=:all: --ignore-installed -r requirements-cx3.txt || return
    check_benchmark_environment
}

check_benchmark_environment() {
    "$benchmark_python" - <<'PY'
import re
import sys

assert sys.version_info >= (3, 11), sys.version
import numpy as np
import scipy
import torch
from scipy.cluster.hierarchy import linkage
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

version = tuple(map(int, re.match(r"(\d+)\.(\d+)", torch.__version__).groups()))
assert version >= (2, 1), torch.__version__
assert torch.version.cuda is not None, "The loaded module must supply a CUDA build of PyTorch"
points = torch.from_numpy(np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32))
assert points.numpy().shape == (2, 2)
assert linkage(points.numpy(), method="average", metric="cosine").shape == (1, 4)
assert len(linear_sum_assignment(np.eye(2), maximize=True)[0]) == 2
assert list(rankdata([3, 1])) == [2, 1]
print(f"{sys.executable} | Python {sys.version.split()[0]} | torch {torch.__version__} "
      f"(CUDA {torch.version.cuda}) | NumPy {np.__version__} | SciPy {scipy.__version__}")
PY
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -eo pipefail
    if ! type module >/dev/null 2>&1; then
        source /etc/profile
    fi
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
    load_benchmark_environment setup
fi
