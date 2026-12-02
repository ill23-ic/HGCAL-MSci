"""Exact NumPy reference of native CLUEstering 2.14.0 'cpu serial' + native bindings.

Mirrors the 2.14.0 tag semantics (core/detail/ClusteringKernels.hpp,
core/detail/ConvolutionalKernel.hpp, core/DistanceMetrics.hpp):

- Convolutional kernels k(i,j): flat v, gaussian amp*exp(-d^2/(2 std^2)),
  exponential amp*exp(-avg*d); k(i,i) = 1 always. Spec = (name, params) with
  the native wrapper names 'flat', 'gaus', 'exp'; FLAT is the flat 0.5 default.
- rho_i = sum_j [d_ij <= dc] * k(i,j) * w_j (inclusive ball, self included).
- effective distance eff_i = dm (seeding_distance) if rho_i >= rhoc else do.
- Candidate j for i: (rho_j > rho_i) or (rho_j == rho_i and rho_j > 0 and j > i),
  and d_ij <= eff_i. nh_i = argmin d_ij; equal distance prefers larger rho_j,
  then larger index (tag). No candidate -> nh_i = -1.
- seed iff nh_i == -1 and rho_i >= rhoc; nh_i == -1 with rho_i < rhoc is a
  rejected root. Followers inherit the terminal's label; followers of rejected
  roots are rejected (-1). Seed cluster ids are assigned in index order.
- Distances: EuclideanMetric on float32 data, sequential per-dimension float32
  accumulation, then sqrt.

Native rho sums in float32 tile order, which cannot be reproduced exactly; this
reference computes rho in float64 and reports near-tie counts so residual
label mismatches can be attributed to float32/float64 boundary cases.
"""
import os
from pathlib import Path
import re
import sys

import numpy as np

NATIVE_VERSION = '2.14.0'
FLAT_KERNEL = 0.5
NEAR_TIE_REL = 1e-5
KERNEL_ARITY = {'flat': 1, 'gaus': 2, 'exp': 2}
FLAT = ('flat', (FLAT_KERNEL,))


def validate_kernel(kernel):
    """Normalize a (name, params) kernel spec using the native wrapper names."""
    try:
        name, params = kernel
    except (TypeError, ValueError):
        raise ValueError('Kernel must be a (name, params) pair') from None
    if name not in KERNEL_ARITY:
        raise ValueError(f'Unsupported kernel {name!r}; '
                         f'expected one of {sorted(KERNEL_ARITY)}')
    try:
        params = tuple(float(v) for v in params)
    except (TypeError, ValueError):
        raise ValueError('Kernel parameters must be numeric') from None
    if len(params) != KERNEL_ARITY[name]:
        raise ValueError(f'Kernel {name} expects {KERNEL_ARITY[name]} parameter(s)')
    if any(not np.isfinite(v) or v <= 0 for v in params):
        raise ValueError('Kernel parameters must be finite and positive')
    return name, params


def kernel_weights(dist32, name, params):
    """float32 off-diagonal kernel values at float32 distances, as native."""
    d = np.asarray(dist32, dtype=np.float32)
    if name == 'flat':
        return np.full(d.shape, np.float32(params[0]), dtype=np.float32)
    if name == 'gaus':
        std, amp = np.float32(params[0]), np.float32(params[1])
        return np.float32(amp) * np.exp(-d * d / (np.float32(2) * std * std))
    if name == 'exp':
        avg, amp = np.float32(params[0]), np.float32(params[1])
        return np.float32(amp) * np.exp(-avg * d)
    raise ValueError(f'Unsupported kernel {name!r}')


def _inputs(points, weights):
    pts = np.ascontiguousarray(points, dtype=np.float32)
    w = np.asarray(weights, dtype=np.float64)
    if pts.ndim != 2 or w.shape != (len(pts),):
        raise ValueError('Expected points (N,D) and weights (N,)')
    if not np.isfinite(pts).all() or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Points/weights must be finite with nonnegative weights')
    return pts, w


def _check_params(dc, rhoc, do, dm):
    for name, value in (('dc', dc), ('rhoc', rhoc), ('do', do), ('dm', dm)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')


def distance_chunks(pts, chunk):
    """Yield (start, D) float32 distance blocks in native accumulation order."""
    n, ndim = pts.shape
    for start in range(0, n, chunk):
        diff = pts[start:start + chunk, None, :] - pts[None, :, :]
        d2 = np.zeros(diff.shape[:2], dtype=np.float32)
        for k in range(ndim):
            d2 += diff[..., k] * diff[..., k]
        yield start, np.sqrt(d2)


def _empty_result(n):
    return dict(rho=np.zeros(n), delta=np.zeros(n, dtype=np.float32),
                parent=np.full(n, -1), is_seed=np.zeros(n, bool),
                is_rejected_root=np.zeros(n, bool), root=np.full(n, -1),
                labels=np.full(n, -1, dtype=np.int64),
                near_tie=dict(tolerance=0., rho_pairs=0, rhoc=0))


def terminals(parent):
    """Follow each node's parent chain to its root; raise on cycles."""
    n = len(parent)
    fixed = np.where(parent >= 0, parent, np.arange(n))
    root = fixed.copy()
    for _ in range(n.bit_length() + 1):
        nxt = root[root]
        if (nxt == root).all():
            break
        root = nxt
    # A real terminal is a fixed point of the parent map; a converged vector
    # that still moves under one hop marks a cycle.
    if (fixed[root] != root).any():
        raise AssertionError('Parent forest contains a cycle')
    return root


def labels_from_forest(parent, is_seed):
    """Recompute labels from a (possibly modified) forest; seed flags unchanged."""
    root = terminals(parent)
    seed_ids = np.flatnonzero(is_seed)
    cluster_id = np.full(len(parent), -1)
    cluster_id[seed_ids] = np.arange(len(seed_ids))
    return np.where(is_seed[root], cluster_id[root], -1).astype(np.int64)


def reference_clue(points, weights, dc, rhoc, do, dm, *, chunk=512, kernel=FLAT):
    """Mirror of native 2.14.0 semantics. See module docstring for conventions."""
    pts, w = _inputs(points, weights)
    _check_params(dc, rhoc, do, dm)
    kname, kparams = validate_kernel(kernel)
    n = len(pts)
    if n == 0:
        return _empty_result(0)
    dc32, do32, dm32 = np.float32(dc), np.float32(do), np.float32(dm)
    rho = np.zeros(n)
    index = np.arange(n)
    if kname == 'flat':
        for start, dist in distance_chunks(pts, chunk):
            ball = dist <= dc32
            # kernel: 1 * w_i (self always inside the ball) + 0.5 * other weights.
            rho[start:start + dist.shape[0]] = 0.5 * w[start:start + dist.shape[0]] \
                + 0.5 * (ball @ w)
    else:
        for start, dist in distance_chunks(pts, chunk):
            rows = index[start:start + dist.shape[0]]
            values = kernel_weights(dist, kname, kparams)
            values[dist > dc32] = 0.
            values[np.arange(len(rows)), rows] = 0.
            rho[start:start + len(rows)] = w[rows] + values @ w
    eff = np.where(rho >= rhoc, dm32, do32).astype(np.float32)
    tol = NEAR_TIE_REL * float(rho.max())
    near_tie_rhoc = int((np.abs(rho - rhoc) <= tol).sum())
    # Candidates with equal rho defer to higher index; order rows so parents
    # precede children and equal-distance ties resolve by (rho desc, index desc).
    order = np.lexsort((index, rho))[::-1]
    nh = np.full(n, -1)
    delta = np.full(n, np.inf, dtype=np.float32)
    near_tie_pairs = 0
    for start, dist in distance_chunks(pts, chunk):
        rows = slice(start, start + dist.shape[0])
        here = index[rows]
        same_rho = rho[None, :] == rho[rows, None]
        cand = (rho[None, :] > rho[rows, None]) | (
            same_rho & (rho[None, :] > 0) & (index[None, :] > here[:, None]))
        within = dist <= eff[rows, None]
        cand &= within
        near_tie_pairs += int((within & (index[None, :] != here[:, None])
                               & (np.abs(rho[None, :] - rho[rows, None]) <= tol)).sum())
        masked = np.where(cand, dist, np.inf)
        dmin = masked.min(axis=1)
        has = np.isfinite(dmin)
        tie = cand & (dist == dmin[:, None])
        pick = order[tie[:, order].argmax(axis=1)]
        nh[rows] = np.where(has, pick, -1)
        delta[rows] = dmin
    is_seed = (nh < 0) & (rho >= rhoc)
    root = terminals(nh)
    seed_ids = np.flatnonzero(is_seed)
    cluster_id = np.full(n, -1)
    cluster_id[seed_ids] = np.arange(len(seed_ids))
    labels = np.where(is_seed[root], cluster_id[root], -1).astype(np.int64)
    return dict(rho=rho, delta=delta, parent=nh, is_seed=is_seed,
                is_rejected_root=(nh < 0) & ~is_seed, root=root, labels=labels,
                near_tie=dict(tolerance=tol, rho_pairs=near_tie_pairs,
                              rhoc=near_tie_rhoc))


def _labels(value):
    return np.asarray(value['labels'] if isinstance(value, dict) else value)


def partitions_equal(a, b):
    """Exact rejection masks + positive labels equal up to permutation."""
    a, b = _labels(a), _labels(b)
    if a.shape != b.shape:
        raise ValueError('Label arrays must have the same shape')
    mask_equal = bool(((a < 0) == (b < 0)).all())
    both = (a >= 0) & (b >= 0)
    pairs = np.unique(np.column_stack((a[both], b[both])), axis=0)
    bijective = bool(
        (np.unique(pairs[:, 0], return_counts=True)[1] == 1).all()
        and (np.unique(pairs[:, 1], return_counts=True)[1] == 1).all())
    return dict(mask_equal=mask_equal, bijective=bijective,
                equal=bool(mask_equal and bijective))


def native_clue_labels(points, weights, dc, rhoc, do, dm, *, kernel=FLAT):
    """Canonical native call: same as clue_comparison_runs.native_clue (euclidean)."""
    try:
        from importlib.metadata import version
        import CLUEstering
    except ImportError as exc:
        raise ImportError(
            'CLUEstering wrapper unavailable; need 2.14.0 with cpu serial '
            '(or use the direct-serial binding path)') from exc
    if version('CLUEstering') != NATIVE_VERSION:
        raise ValueError('Validated API requires CLUEstering 2.14.0')
    if 'cpu serial' not in CLUEstering.backends:
        raise ValueError('CLUE cpu serial backend unavailable')
    pts, w = _inputs(points, weights)
    _check_params(dc, rhoc, do, dm)
    kname, kparams = validate_kernel(kernel)
    if len(pts) == 0:
        return np.empty(0, dtype=np.int64)
    c = CLUEstering.clusterer(dc, rhoc, do, dm)
    c.choose_kernel(kname, list(kparams))
    c.read_data([*[np.ascontiguousarray(v, dtype=np.float32) for v in pts.T],
                 np.ascontiguousarray(w, dtype=np.float32)])
    c.run_clue(backend='cpu serial')
    labels = np.asarray(c.cluster_ids, dtype=np.int64).copy()
    if labels.shape != (len(pts),):
        raise ValueError('Native CLUE label alignment failure')
    return labels


def _serial_lib_dirs():
    """Candidate directories holding the compiled CLUE backend modules."""
    seen, dirs = set(), []
    bases = [os.environ.get('HGCAL_CLUE_SITE'), *sys.path]
    for base in bases:
        if not base:
            continue
        b = Path(base)
        for cand in (b, b / 'lib', b / 'CLUEstering' / 'lib',
                     b / 'site' / 'CLUEstering' / 'lib'):
            key = str(cand)
            if key not in seen and cand.is_dir():
                seen.add(key)
                dirs.append(cand)
    return dirs


def _direct_serial_modules():
    """Import the compiled serial backend without the heavyweight wrapper.

    The 2.14.0 Python wrapper imports matplotlib/pandas/sklearn at module
    level; the serial mainRun binding itself does not. Version evidence is
    taken from the sibling CLUEstering/__init__.py or dist-info when present.
    """
    import importlib
    errors = []
    for cand in _serial_lib_dirs():
        serial = sorted(cand.glob('CLUE_CPU_Serial*.so'))
        kernels = sorted(cand.glob('CLUE_Convolutional_Kernels*.so'))
        if not (serial and kernels):
            continue
        init = cand.parent / '__init__.py'
        if init.is_file():
            match = re.search(r"__version__\s*=\s*['\"]([^'\"]+)",
                              init.read_text())
            if match and match.group(1) != NATIVE_VERSION:
                errors.append(f'{cand}: version {match.group(1)}')
                continue
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        try:
            kernels_mod = importlib.import_module('CLUE_Convolutional_Kernels')
            serial_mod = importlib.import_module('CLUE_CPU_Serial')
        except ImportError as exc:
            errors.append(f'{cand}: {exc}')
            continue
        return kernels_mod, serial_mod
    raise ImportError('No importable CLUEstering serial backend found '
                      f'({"; ".join(errors) or "no candidates"})')


def _serial_kernel(kernels_mod, kernel):
    """The compiled kernel object matching a (name, params) spec."""
    name, params = validate_kernel(kernel)
    if name == 'flat':
        return kernels_mod.FlatKernel(params[0])
    if name == 'gaus':
        return kernels_mod.GaussianKernel(*params)
    return kernels_mod.ExponentialKernel(*params)


def direct_serial_labels(points, weights, dc, rhoc, do, dm, *, kernel=FLAT):
    """Native serial mainRun with the identical argument list the wrapper builds.

    Equivalent to native_clue_labels (euclidean metric, flat kernel 0.5, wrapped
    coordinates all zero, no batch sampling, device 0) but bypasses the wrapper's
    matplotlib/pandas/sklearn imports. Tests report this path explicitly.
    """
    kernels, serial = _direct_serial_modules()
    pts, w = _inputs(points, weights)
    _check_params(dc, rhoc, do, dm)
    n, ndim = pts.shape
    if n == 0:
        return np.empty(0, dtype=np.int64)
    coords = np.ascontiguousarray(
        np.vstack([pts.T, w.astype(np.float32)]), dtype=np.float32)
    results = np.zeros(n, dtype=np.int32)
    serial.mainRun(float(dc), float(rhoc), float(do), float(dm),
                   [0] * ndim, coords, results, _serial_kernel(kernels, kernel),
                   ndim, None, n, 0, kernels.EuclideanMetric())
    return results.astype(np.int64)


def native_labels(points, weights, dc, rhoc, do, dm, method='auto', kernel=FLAT):
    """Native labels plus the binding path used: (labels, 'wrapper'|'direct-serial').

    'auto' prefers the direct serial binding (identical mainRun call, no heavy
    wrapper imports) and falls back to the canonical wrapper.
    """
    order = {'auto': ('direct', 'wrapper'), 'direct': ('direct',),
             'wrapper': ('wrapper',)}[method]
    errors = []
    for name in order:
        try:
            if name == 'wrapper':
                return native_clue_labels(points, weights, dc, rhoc, do, dm,
                                          kernel=kernel), 'wrapper'
            return direct_serial_labels(points, weights, dc, rhoc, do, dm,
                                        kernel=kernel), 'direct-serial'
        except (ImportError, ValueError) as exc:
            errors.append(f'{name}: {exc}')
    raise ImportError('No usable native CLUEstering binding: ' + '; '.join(errors))
